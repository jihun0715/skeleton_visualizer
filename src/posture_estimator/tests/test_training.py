"""Numerical regression and CPU train/checkpoint/test workflow checks."""

import json
import math

import numpy as np
import pytest
import torch

from posture_estimator.losses import PoseLoss
from posture_estimator.metrics import PoseMetrics
from posture_estimator.model import ModelConfig, PoseEstimator
from posture_estimator.noise import NoiseConfig, apply_window_noise
from posture_estimator.data import WindowDataset
from posture_estimator.runtime import load_checkpoint, make_loader, run_epoch
from posture_estimator.transforms import TARGET_TRANSFORM, normalize_pose_yaw
from posture_estimator.imu import input_columns
from posture_estimator.test import main as evaluate_main
from posture_estimator.train import main as train_main
from test_data import save_window, window_payload


def _write_config(path, settings):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_nonzero_root_index_is_exact_zero_and_nonroot_loss_trains_backbone():
    torch.manual_seed(7)
    config = ModelConfig(num_segments=4, root_index=2, embedding_size=8,
                         hidden_size=6, num_layers=2, dropout=0.0)
    model = PoseEstimator(config)
    inputs = torch.randn(2, 5, 24)
    prediction = model(inputs)["pose"]
    assert prediction.shape == (2, 5, 4, 3)
    assert torch.count_nonzero(prediction[:, :, 2]) == 0
    assert model.forward_features(inputs).shape == (2, 5, 12)
    target = torch.full_like(prediction, 0.4)
    target[:, :, 2] = 0
    PoseLoss(root_index=2, sample_rate_hz=50)(prediction, target)["total"].backward()
    for parameter in (
        model.pose_head.weight,
        model.backbone.input_projection[0].weight,
        model.backbone.temporal_encoder.weight_ih_l0,
        model.backbone.temporal_encoder.weight_ih_l0_reverse,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_velocity_loss_uses_seconds_and_excludes_root_from_loss_and_gradient():
    target = torch.zeros(1, 3, 3, 3)
    # GT is moving quickly; matching its velocity must not be discouraged.
    target[0, :, 0, 0] = torch.tensor([0., 2., 4.])
    target[0, :, 2, 0] = torch.tensor([1., 3., 5.])
    prediction = target.clone()
    prediction[0, :, (0, 2), 0] += torch.tensor([0., 0.1, 0.2])[:, None]
    prediction[0, :, 1] = 1000  # Root must not dilute or inflate either loss.
    prediction.requires_grad_()
    loss = PoseLoss(root_index=1, sample_rate_hz=10.0, velocity_weight=0.2)(prediction, target)
    expected_position = (0.1**2 + 0.2**2) / 9
    expected_velocity = 1.0 / 3  # 0.1 m/frame * 10 frames/second, in x only.
    assert loss["position"].item() == pytest.approx(expected_position, rel=1e-5)
    assert loss["velocity"].item() == pytest.approx(expected_velocity, rel=1e-5)
    assert loss["total"].item() == pytest.approx(expected_position + 0.2 * expected_velocity, rel=1e-5)
    loss["total"].backward()
    assert torch.count_nonzero(prediction.grad[:, :, 1]) == 0
    assert prediction.grad[:, :, (0, 2)].abs().sum() > 0


def test_velocity_loss_is_zero_for_correct_moving_trajectory_with_constant_offset():
    target = torch.zeros(1, 4, 2, 3)
    target[0, :, 1, 0] = torch.tensor([0., 1., 4., 9.])
    prediction = target.clone()
    prediction[:, :, 1] += 0.5
    losses = PoseLoss(root_index=0, sample_rate_hz=50, velocity_weight=1.0)(prediction, target)
    assert losses["position"].item() == pytest.approx(0.25)
    assert losses["velocity"].item() == pytest.approx(0.0)


def test_metric_units_root_exclusion_and_batch_weighting():
    metrics = PoseMetrics(["LThigh", "Pelvis", "Trunk"], root_index=1)
    target = torch.zeros(2, 2, 3, 3)
    prediction = target.clone()
    prediction[:, :, 0] = torch.tensor([0.03, 0.04, 0.0])
    prediction[:, :, 1, 0] = 10.0
    prediction[:, :, 2, 0] = 0.1
    metrics.update(prediction[:1], target[:1])
    metrics.update(prediction[1:], target[1:])
    result = metrics.compute()
    assert result["mpjpe_mm"] == pytest.approx(75.0)
    assert result["lower_body_mpjpe_mm"] == pytest.approx(50.0)
    assert result["coordinate_rmse_mm"] == pytest.approx(math.sqrt(0.0125 / 6) * 1000)
    assert result["per_segment_mm"]["Pelvis"] == pytest.approx(10000.0)
    assert result["windows"] == 2
    assert result["window_frames"] == 4


def test_train_resume_evaluate_predictions_and_headless_overlay(tmp_path, capsys):
    # Separate paths are supplied explicitly; no dataset split is performed by the package.
    training = tmp_path / "training" / "bag"
    validation = tmp_path / "validation" / "bag"
    testing = tmp_path / "testing" / "bag"
    segments = ("LThigh", "Pelvis", "Trunk", "RThigh")
    payload = window_payload(segments=segments, frames=6)
    for directory, count in ((training, 2), (validation, 1), (testing, 2)):
        for index in range(count):
            save_window(directory / f"window{index:05d}.npz", payload)
    run = tmp_path / "run"
    # Paths resolve relative to each config file, independent of the process cwd.
    train_config = _write_config(tmp_path / "config" / "train.json", {
        "train_dir": ["../training/bag"],
        "val_dir": ["../validation/bag"],
        "output": "../run",
        "epochs": 1,
        "batch_size": 8,
        "num_workers": 0,
        "device": "cpu",
        "embedding_size": 8,
        "hidden_size": 8,
        "num_layers": 1,
        "dropout": 0.0,
        "learning_rate": 0.01,
        "velocity_weight": 0.001,
        "mocap_noise": True,
        "imu_noise": True,
    })
    train_main(["--config", str(train_config), "--epochs", "2", "--batch-size", "2"])
    checkpoint, model = load_checkpoint(run / "last.pt")
    assert checkpoint["epoch"] == 2
    saved_run = json.loads((run / "config.json").read_text())
    assert saved_run["epochs"] == 2
    assert saved_run["batch_size"] == 2
    assert checkpoint["selection"] == "val_mpjpe_mm"
    assert checkpoint["schema"]["root_index"] == 1
    assert len(checkpoint["history"]) == 2
    assert checkpoint["schema"]["target_transform"] == TARGET_TRANSFORM
    assert checkpoint["train_config"]["rotation_randomize"] is True
    assert checkpoint["history"][0]["train"]["rotation_augmentation"]["rotation_randomize"] is True
    assert checkpoint["history"][0]["validation"]["rotation_augmentation"]["rotation_randomize"] is False
    assert checkpoint["train_config"]["mocap_noise"] is True
    assert checkpoint["history"][0]["train"]["noise_augmentation"]["imu_noise"] is True
    assert checkpoint["history"][0]["validation"]["noise_augmentation"]["mocap_noise"] is False
    assert checkpoint["history"][0]["validation"]["noise_augmentation"]["imu_noise"] is False
    assert (run / "best.pt").is_file()
    with torch.no_grad():
        prediction_before = model(torch.from_numpy(payload["x"][:, input_columns('none')])[None])["pose"]
    assert torch.count_nonzero(prediction_before[:, :, 1]) == 0

    # Resume exercises safe checkpoint loading plus optimizer/RNG/history restoration.
    resume_config = _write_config(tmp_path / "config" / "resume.json", {
        "train_dir": ["../training/bag"],
        "val_dir": ["../validation/bag"],
        "output": "../run",
        "epochs": 1,
        "batch_size": 2,
        "num_workers": 0,
        "device": "cpu",
        "resume": "../run/last.pt",
    })
    train_main(["--config", str(resume_config), "--epochs", "3"])
    resumed, resumed_model = load_checkpoint(run / "last.pt")
    assert resumed["epoch"] == 3
    assert resumed["model_config"] == checkpoint["model_config"]
    assert resumed["train_config"] == checkpoint["train_config"]
    assert [entry["epoch"] for entry in resumed["history"]] == [1, 2, 3]
    assert not torch.equal(resumed_model.pose_head.weight, model.pose_head.weight)

    output = tmp_path / "evaluation"
    image = tmp_path / "overlay.png"
    test_config = _write_config(tmp_path / "config" / "test.json", {
        "checkpoint": "../run/last.pt",
        "test_dir": ["../testing/bag"],
        "output": "../evaluation",
        "batch_size": 4,
        "num_workers": 0,
        "device": "cpu",
        "save_predictions": True,
        "rotation_randomize": True,
        "rotation_max_degrees": 15,
        "seed": 23,
        "mocap_noise": True,
        "imu_noise": True,
        "visualization_output": "../overlay.png",
    })
    evaluate_main(["--config", str(test_config), "--batch-size", "1"])
    results = json.loads((output / "metrics.json").read_text())
    assert results["windows"] == 2
    assert results["window_frames"] == 12
    assert results["epoch"] == 3
    assert math.isfinite(results["mpjpe_mm"])
    assert results["rotation_augmentation"] == {
        "rotation_randomize": True, "rotation_max_degrees": 15, "seed": 23,
    }
    assert results["noise_augmentation"]["mocap_noise"] is True
    assert results["noise_augmentation"]["imu_noise"] is True
    assert results["noise_augmentation"]["seed"] == 23
    assert results["metrics_target"] == "clean GT"
    assert math.isfinite(results["noisy_target_metrics"]["mpjpe_mm"])
    predictions = sorted((output / "predictions").glob("*.npz"))
    assert len(predictions) == 2
    with np.load(predictions[0], allow_pickle=False) as data:
        assert data["pred_pose"].shape == (6, 4, 3)
        np.testing.assert_array_equal(data["target_pose"], normalize_pose_yaw(payload["pose"], segments))
        assert json.loads(data["target_transform_json"].item()) == TARGET_TRANSFORM
        np.testing.assert_array_equal(data["pred_pose"][:, 1], 0)
        assert not np.array_equal(data["noisy_target_pose"], data["target_pose"])
        np.testing.assert_array_equal(data["noisy_target_pose"][:, 1], 0)
    with np.load(output / "preview.npz", allow_pickle=False) as preview:
        # Repeated timestamps are averaged for display, not counted twice.
        assert preview["pred_pose"].shape == (6, 4, 3)
        np.testing.assert_array_equal(preview["target_pose"], normalize_pose_yaw(payload["pose"], segments))
        assert np.all(np.diff(preview["time"]) > 0)
    assert image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert image.stat().st_size > 1000
    manifest = json.loads((output / "visualizations/manifest.json").read_text())
    assert len(manifest["clips"]) == 1
    assert manifest["clips"][0]["frames"] == 6
    assert manifest["checkpoint_epoch"] == 3
    assert (output / "visualizations/training_curves.png").is_file()
    assert (tmp_path / "run/training_curves.png").is_file()
    streams = capsys.readouterr()
    assert "Train 1/2" in streams.err
    assert "Test" in streams.err

    # Old output coordinates must never silently be interpreted in the new frame.
    del checkpoint["schema"]["target_transform"]
    torch.save(checkpoint, tmp_path / "legacy.pt")
    with pytest.raises(ValueError, match="Old world-axis checkpoints"):
        load_checkpoint(tmp_path / "legacy.pt")


def test_runtime_rotation_switch_seed_and_batch_independence(tmp_path):
    paths = [save_window(tmp_path / f"window{index}.npz") for index in range(3)]
    dataset = WindowDataset(paths)
    device = torch.device("cpu")
    criterion = PoseLoss(dataset.schema["root_index"], dataset.schema["sample_rate_hz"])

    class RecordingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inputs = []

        def forward(self, inputs):
            self.inputs.append(inputs.clone())
            return inputs.new_zeros((*inputs.shape[:2], len(dataset.schema["segment_names"]), 3))

    def capture(enabled, seed, batch_size):
        model = RecordingModel()
        targets = []
        loader = make_loader(dataset, batch_size=batch_size, workers=0, shuffle=False, device=device)
        result = run_epoch(model, loader, criterion, device, rotation_randomize=enabled,
                           rotation_max_degrees=20, rotation_seed=seed,
                           callback=lambda batch, prediction: targets.append(batch["y"].clone()))
        return torch.cat(model.inputs), torch.cat(targets), result

    clean, clean_targets, clean_result = capture(False, 42, 2)
    augmented, targets, result = capture(True, 42, 2)
    repeated, _, _ = capture(True, 42, 1)
    next_epoch, _, _ = capture(True, 43, 2)
    assert not torch.equal(clean.reshape(3, 4, 4, 6)[..., :3], augmented.reshape(3, 4, 4, 6)[..., :3])
    assert not torch.equal(clean.reshape(3, 4, 4, 6)[..., 3:6], augmented.reshape(3, 4, 4, 6)[..., 3:6])
    assert torch.equal(augmented, repeated)
    assert not torch.equal(augmented, next_epoch)
    assert torch.equal(clean_targets, targets)
    assert clean_result["rotation_augmentation"]["rotation_randomize"] is False
    assert result["rotation_augmentation"]["rotation_randomize"] is True


def test_identical_train_and_validation_files_rejected(tmp_path):
    path = save_window(tmp_path / "sample.npz")
    config = _write_config(tmp_path / "train.json", {
        "train_dir": [str(path)],
        "val_dir": [str(path)],
        "device": "cpu",
    })
    with pytest.raises(SystemExit) as error:
        train_main(["--config", str(config)])
    assert error.value.code == 2


def test_runtime_noise_targets_metrics_and_batch_independence(tmp_path):
    paths = [save_window(tmp_path / f"window{index}.npz") for index in range(3)]
    dataset = WindowDataset(paths)
    device = torch.device("cpu")
    config = NoiseConfig(mocap_noise=True, imu_noise=True)
    schema = dataset.schema

    class RecordingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inputs = []

        def forward(self, inputs):
            self.inputs.append(inputs.clone())
            return inputs.new_zeros((*inputs.shape[:2], len(schema["segment_names"]), 3))

    def capture(batch_size):
        model, observed = RecordingModel(), []
        loader = make_loader(dataset, batch_size=batch_size, workers=0, shuffle=False, device=device)
        criterion = PoseLoss(schema["root_index"], schema["sample_rate_hz"])
        result = run_epoch(model, loader, criterion, device, noise_config=config, noise_seed=52,
                           callback=lambda batch, prediction: observed.append(batch))
        return torch.cat(model.inputs), torch.cat([b["y"] for b in observed]), \
            torch.cat([b["noisy_target"] for b in observed]), result

    inputs, clean, noisy, result = capture(2)
    other_inputs, other_clean, other_noisy, _ = capture(1)
    assert torch.equal(inputs, other_inputs)
    assert torch.equal(clean, other_clean)
    assert torch.equal(noisy, other_noisy)
    for index in range(3):
        original = dataset.read_window(index)
        expected_x, expected_y = apply_window_noise(
            original["x"], original["y"], config, root_index=schema["root_index"],
            acc_divisor=schema["feature_config"]["feature_acc_divisor"],
            seed=52, sample_index=index,
        )
        np.testing.assert_array_equal(inputs[index].numpy(), expected_x)
        np.testing.assert_array_equal(noisy[index].numpy(), expected_y)
        np.testing.assert_array_equal(clean[index].numpy(), original["y"])
    metrics = PoseMetrics(schema["segment_names"], schema["root_index"])
    metrics.update(torch.zeros_like(clean), clean)
    assert result["mpjpe_mm"] == pytest.approx(metrics.compute()["mpjpe_mm"])
    expected_loss = PoseLoss(schema["root_index"], schema["sample_rate_hz"])(torch.zeros_like(noisy), noisy)
    assert result["loss_total"] == pytest.approx(expected_loss["total"].item())
    assert result["loss_target"] == "Gaussian-perturbed GT"
