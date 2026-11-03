"""Run in the PyTorch environment: head gradients, masks and full workflow."""

import csv
import json

import numpy as np
import pytest
import torch

from posture_estimator.config import load_config
from posture_estimator.data import WindowDataset
from posture_estimator.labels import BALANCE_CLASSES, TASK_SCHEMA
from posture_estimator.losses import MultiTaskLoss
from posture_estimator.model import ModelConfig, PoseEstimator, rotation_6d_to_matrix
from posture_estimator.noise import apply_energy_label_noise
from posture_estimator.runtime import load_checkpoint, make_loader, run_epoch
from posture_estimator.test import evaluate
from posture_estimator.train import train
from test_data import save_window


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def small_model():
    return PoseEstimator(ModelConfig(num_segments=3, root_index=1, embedding_size=8,
                                    hidden_size=6, num_layers=1, dropout=0))


def test_forward_always_exposes_three_heads_with_window_level_auxiliaries():
    model = small_model()
    output = model(torch.randn(4, 5, 60))
    assert output["pose"].shape == (4, 5, 3, 3)
    assert output["orientation"].shape == (4, 5, 3, 3, 3)
    assert output["balance_logits"].shape == (4, 3)
    assert output["energy"].shape == (4,)
    assert torch.count_nonzero(output["pose"][:, :, 1]) == 0
    assert torch.all((output["energy"] >= 0) & (output["energy"] <= 100))


def test_rotation_output_stays_proper_with_degenerate_six_dimensional_inputs():
    values = torch.cat((torch.randn(20, 6), torch.tensor([
        [0., 0, 0, 0, 0, 0], [1., 2, 3, 2, 4, 6], [1e-9, 0, 0, 0, 1e-9, 0],
        [1., 2, 3, 2.00001, 4, 6], [1., 2, 3, 2.0001, 4, 6],
    ]))).requires_grad_()
    matrices = rotation_6d_to_matrix(values)
    torch.testing.assert_close(matrices.transpose(-1, -2) @ matrices,
                               torch.eye(3).expand_as(matrices), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(torch.linalg.det(matrices), torch.ones(len(values)), atol=2e-5, rtol=2e-5)
    (matrices * torch.randn_like(matrices)).sum().backward()
    assert torch.isfinite(values.grad).all()


def test_orientation_loss_masks_invalid_targets_and_keeps_pelvis_rotation():
    predicted = torch.eye(3).expand(1, 2, 3, 3, 3).clone()
    predicted[0, 0, 1] = torch.tensor([[0., -1, 0], [1., 0, 0], [0., 0, 1]])
    predicted.requires_grad_()
    valid = torch.zeros(1, 2, 3, dtype=torch.bool)
    valid[0, 0, 1] = True  # Only the Pelvis orientation is labelled.
    target = torch.full_like(predicted, float('nan'))
    target[valid] = torch.eye(3)
    outputs = {'pose': torch.zeros(1, 2, 3, 3, requires_grad=True), 'orientation': predicted,
               'balance_logits': torch.zeros(1, 3), 'energy': torch.zeros(1)}
    criterion = MultiTaskLoss(1, 50, orientation_weight=.02)

    def loss(mask):
        return criterion(outputs, torch.zeros_like(outputs['pose']), torch.tensor([-1]),
                         torch.zeros(1), torch.tensor([False]),
                         orientation_target=target, orientation_valid=mask)

    losses = loss(valid)
    assert losses['orientation'].item() == pytest.approx(4 / 9)
    assert losses['pose'].item() == pytest.approx(.02 * 4 / 9)
    losses['total'].backward()
    assert torch.count_nonzero(predicted.grad[~valid]) == 0
    assert predicted.grad[valid].abs().sum() > 0
    unlabelled = loss(torch.zeros_like(valid))
    assert unlabelled['orientation'].item() == 0
    assert torch.isfinite(unlabelled['total'])


def test_orientation_supervision_trains_gyro_path_and_root_rotation_channels():
    torch.manual_seed(18)
    model = small_model()
    inputs = torch.randn(2, 4, 60, requires_grad=True)
    outputs = model(inputs)
    mask = torch.zeros(2, 4, 3, dtype=torch.bool)
    mask[:, :, 1] = True
    losses = MultiTaskLoss(1, 50)(
        outputs, outputs['pose'].detach(), torch.full((2,), -1, dtype=torch.long),
        torch.zeros(2), torch.zeros(2, dtype=torch.bool),
        orientation_target=torch.eye(3).expand_as(outputs['orientation']), orientation_valid=mask)
    losses['total'].backward()
    rotation_gradient = model.pose_head.weight.grad[model.position_dim:].reshape(3, 6, -1)
    assert rotation_gradient[1].abs().sum() > 0
    assert torch.count_nonzero(rotation_gradient[[0, 2]]) == 0
    assert torch.isfinite(inputs.grad).all()
    assert inputs.grad[:, :, 12:24].abs().sum() > 0


def test_unlabelled_head_has_no_gradient_or_adamw_update_after_previous_training():
    torch.manual_seed(15)
    model = small_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
    criterion = MultiTaskLoss(1, 50)
    inputs, target = torch.randn(2, 4, 60), torch.randn(2, 4, 3, 3)

    def step(balance, energy_mask):
        optimizer.zero_grad(set_to_none=True)
        losses = criterion(model(inputs), target, torch.tensor(balance),
                           torch.tensor([10.0, 80.0]), torch.tensor(energy_mask),
                           orientation_target=torch.eye(3).expand(2, 4, 3, 3, 3),
                           orientation_valid=torch.ones(2, 4, 3, dtype=torch.bool))
        losses["total"].backward()
        assert model.pose_head.weight.grad.abs().sum() > 0
        assert model.backbone.temporal_encoder.weight_ih_l0.grad.abs().sum() > 0
        optimizer.step()

    initial_energy = {key: value.clone() for key, value in model.energy_head.state_dict().items()}
    step([0, 2], [False, False])
    assert model.balance_head.weight.grad.abs().sum() > 0
    assert model.energy_head.weight.grad is None
    for key, value in model.energy_head.state_dict().items():
        assert torch.equal(initial_energy[key], value)

    trained_balance = {key: value.clone() for key, value in model.balance_head.state_dict().items()}
    step([-1, -1], [True, True])
    assert model.balance_head.weight.grad is None
    assert model.energy_head.weight.grad.abs().sum() > 0
    for key, value in model.balance_head.state_dict().items():
        assert torch.equal(trained_balance[key], value)


def test_mixed_loss_uses_labelled_means_and_energy_scale_without_missing_target_leakage():
    logits = torch.tensor([[1.0, 2.0, 0], [8.0, 0, 0], [0, 0, 8.0]], requires_grad=True)
    energy = torch.tensor([40.0, 30.0, 90.0], requires_grad=True)
    pose = torch.zeros(3, 2, 3, 3, requires_grad=True)
    outputs = {"pose": pose, "balance_logits": logits, "energy": energy}
    criterion = MultiTaskLoss(1, 50, balance_weight=0.02, energy_weight=0.5)
    losses = criterion(outputs, torch.zeros_like(pose), torch.tensor([1, -1, -1]),
                       torch.tensor([float("nan"), 10, float("nan")]), torch.tensor([False, True, False]))
    expected_ce = torch.nn.functional.cross_entropy(logits[:1], torch.tensor([1]))
    assert losses["balance"].item() == pytest.approx(expected_ce.item())
    assert losses["energy"].item() == pytest.approx(0.04)
    assert losses["total"].item() == pytest.approx(0.02 * expected_ce.item() + 0.5 * 0.04)
    losses["total"].backward()
    assert torch.count_nonzero(logits.grad[1:]) == 0
    assert energy.grad[0] == energy.grad[2] == 0
    assert energy.grad[1] != 0


def test_runtime_energy_noise_is_train_only_and_metrics_use_clean_labels(tmp_path):
    paths = [save_window(tmp_path / "jump" / str(value) / "rosbag2_test" / "window.npz")
             for value in (0, 50, 100)]
    dataset = WindowDataset(paths)
    loader = make_loader(dataset, batch_size=2, workers=0, shuffle=False, device=torch.device("cpu"))

    class ConstantModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.tensor(50.0))

        def forward(self, inputs):
            return {"pose": inputs.new_zeros((*inputs.shape[:2], 15, 3)) + self.value * 0,
                    "balance_logits": self.value.expand(inputs.shape[0], 3) * 0,
                    "energy": self.value.expand(inputs.shape[0])}

    model = ConstantModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    criterion = MultiTaskLoss(0, 50)
    captured = []
    trained = run_epoch(model, loader, criterion, torch.device("cpu"), optimizer=optimizer,
                        energy_noise_std=10, noise_seed=44, callback=lambda batch, pred: captured.append(batch))
    clean = torch.cat([batch["energy_target"] for batch in captured]).numpy()
    noisy = torch.cat([batch["energy_loss_target"] for batch in captured]).numpy()
    expected = apply_energy_label_noise(clean, np.ones(3, dtype=bool), np.arange(3), seed=44)
    np.testing.assert_array_equal(noisy, expected)
    assert not np.array_equal(clean, noisy)
    assert trained["energy_mae"] == pytest.approx(100 / 3)
    assert trained["energy_label_noise"]["enabled"] is True
    captured.clear()
    evaluated = run_epoch(model, loader, criterion, torch.device("cpu"), energy_noise_std=10,
                          callback=lambda batch, pred: captured.append(batch))
    assert evaluated["energy_label_noise"]["enabled"] is False
    assert evaluated["energy_mae"] == trained["energy_mae"]
    np.testing.assert_array_equal(torch.cat([batch["energy_loss_target"] for batch in captured]).numpy(), clean)


def test_mixed_dataset_train_resume_and_all_head_exports(tmp_path):
    for split in ("train", "validation", "test"):
        for label in (*BALANCE_CLASSES, "0", "100", "unlabelled"):
            # Stored metadata has a different source path: only the live path determines supervision.
            save_window(tmp_path / split / "action" / label / "rosbag2_example" / "window.npz")

    def config(mode, settings):
        path = tmp_path / f"{mode}.json"
        path.write_text(json.dumps(settings))
        return load_config(path, mode)

    settings = {"train_dir": ["train"], "val_dir": ["validation"], "output": "run", "epochs": 1,
                "device": "cpu", "num_workers": 0, "batch_size": 4, "embedding_size": 8,
                "hidden_size": 6, "num_layers": 1, "dropout": 0, "rotation_randomize": False}
    train(config("train", settings))
    checkpoint, model = load_checkpoint(tmp_path / "run/last.pt")
    assert checkpoint["format_version"] == 3
    assert checkpoint["model_config"]["input_dim"] == 60
    assert checkpoint["task_schema"] == TASK_SCHEMA
    assert checkpoint["train_labels"]["balance_windows"] == 3
    assert checkpoint["train_labels"]["energy_windows"] == 2
    epoch = checkpoint["history"][0]
    assert epoch["train"]["energy_label_noise"]["enabled"] is True
    assert epoch["validation"]["energy_label_noise"]["enabled"] is False
    assert epoch["train"]["balance_windows"] == 3
    assert epoch["train"]["energy_windows"] == 2
    assert epoch['train']['orientation_valid_count'] == 6 * 4 * 15
    assert np.isfinite(epoch['validation']['orientation_error_deg'])
    assert np.isfinite(epoch['train']['loss_orientation'])
    initial = model.energy_head.weight.detach().clone()
    train(config("train", {**settings, "resume": "run/last.pt", "epochs": 2}))
    _, model = load_checkpoint(tmp_path / "run/last.pt")
    assert not torch.equal(initial, model.energy_head.weight)

    result = evaluate(config("test", {"checkpoint": "run/last.pt", "test_dir": ["test"], "output": "evaluation",
                                      "device": "cpu", "num_workers": 0, "batch_size": 4,
                                      "save_predictions": True}))
    assert result["balance_windows"] == 3
    assert result["energy_windows"] == 2
    assert result["windows"] == 6
    assert result["energy_label_noise"]["enabled"] is False
    with (tmp_path / "evaluation/head_predictions.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert sum(row["balance_gt"] != "" for row in rows) == 3
    assert sum(row["energy_gt"] != "" for row in rows) == 2
    for row in rows:
        assert row["balance_prediction"] in BALANCE_CLASSES
        assert sum(float(row[f"balance_p_{name}"]) for name in BALANCE_CLASSES) == pytest.approx(1)
        assert 0 <= float(row["energy_prediction"]) <= 100
    exports = list((tmp_path / "evaluation/predictions").glob("*.npz"))
    assert len(exports) == 6
    for path in exports:
        with np.load(path, allow_pickle=False) as stored:
            assert stored["pred_energy"].shape == ()
            assert stored["balance_probabilities"].shape == (3,)
            assert stored["pred_pose"].shape == (4, 15, 3)
            assert stored['pred_orientation'].shape == (4, 15, 3, 3)
            assert stored['target_orientation'].shape == (4, 15, 3, 3)
            assert stored['orientation_valid'].all()
            np.testing.assert_allclose(np.linalg.det(stored['pred_orientation']), 1, atol=2e-5)

    checkpoint["format_version"] = 1
    torch.save(checkpoint, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="pose-only checkpoint"):
        load_checkpoint(tmp_path / "old.pt")
    checkpoint['format_version'] = 2
    torch.save(checkpoint, tmp_path / 'old_multitask.pt')
    with pytest.raises(ValueError, match='new training run'):
        load_checkpoint(tmp_path / 'old_multitask.pt')
    checkpoint["format_version"] = 3
    checkpoint["task_schema"] = {**TASK_SCHEMA, "balance_classes": ["balanced", "left", "right"]}
    torch.save(checkpoint, tmp_path / "wrong_order.pt")
    with pytest.raises(ValueError, match="class order"):
        load_checkpoint(tmp_path / "wrong_order.pt")
