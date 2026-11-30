"""Pose and velocity losses, model gradients and metric units."""

import math

import pytest
import torch

from dataset_interpolate.losses import PoseLoss, PoseTrunkLoss
from dataset_interpolate.metrics import PoseMetrics
from dataset_interpolate.model import ModelConfig, PoseEstimator, rotation_6d_to_matrix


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
    inputs = torch.randn(2, 5, 54)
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


def small_model():
    return PoseEstimator(ModelConfig(num_segments=3, root_index=1, embedding_size=8,
                                    hidden_size=6, num_layers=1, dropout=0))


def test_forward_exposes_only_frame_level_pose_and_trunk_outputs():
    model = small_model()
    output = model(torch.randn(4, 5, 54))
    assert output["pose"].shape == (4, 5, 3, 3)
    assert output["orientation"].shape == (4, 5, 3, 3, 3)
    assert set(output) == {"pose", "orientation", "trunk_motion"}
    assert output["trunk_motion"].shape == (4, 5, 4)
    assert torch.count_nonzero(output["pose"][:, :, 1]) == 0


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
    outputs = {'pose': torch.zeros(1, 2, 3, 3, requires_grad=True), 'orientation': predicted}
    criterion = PoseTrunkLoss(1, 50, orientation_weight=.02)

    def loss(mask):
        return criterion(outputs, torch.zeros_like(outputs['pose']),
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
    inputs = torch.randn(2, 4, 54, requires_grad=True)
    outputs = model(inputs)
    mask = torch.zeros(2, 4, 3, dtype=torch.bool)
    mask[:, :, 1] = True
    losses = PoseTrunkLoss(1, 50)(
        outputs, outputs['pose'].detach(),
        orientation_target=torch.eye(3).expand_as(outputs['orientation']), orientation_valid=mask,
        trunk_target=torch.zeros(2, 4, 4), trunk_valid=torch.zeros(2, 4, 4, dtype=torch.bool))
    losses['total'].backward()
    rotation_gradient = model.pose_head.weight.grad[model.position_dim:].reshape(3, 6, -1)
    assert rotation_gradient[1].abs().sum() > 0
    assert torch.count_nonzero(rotation_gradient[[0, 2]]) == 0
    assert torch.isfinite(inputs.grad).all()
    assert inputs.grad.reshape(2, 4, 9, 6)[..., 3:6].abs().sum() > 0


def test_trunk_loss_weight_units_and_invalid_target_gradients():
    prediction = torch.tensor([[[1., 2., 3., 4.], [2., 5., 6., 7.]]], requires_grad=True)
    valid = torch.tensor([[[True]*4, [True, False, False, False]]])
    target = torch.zeros_like(prediction)
    target[~valid] = float('nan')
    outputs = {'pose': torch.zeros(1, 2, 3, 3, requires_grad=True),
               'trunk_motion': prediction}
    losses = PoseTrunkLoss(0, 50)(outputs, torch.zeros_like(outputs['pose']), trunk_target=target, trunk_valid=valid)
    expected_height = (1 + 4) / 2
    expected_velocity = (4 + 9 + 16) / 3
    assert losses['trunk_height'].item() == pytest.approx(expected_height)
    assert losses['trunk_velocity'].item() == pytest.approx(expected_velocity)
    assert losses['total'].item() == pytest.approx(.01 * (expected_height + expected_velocity))
    losses['total'].backward()
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad[~valid].count_nonzero() == 0
    assert prediction.grad[valid].abs().sum() > 0


@pytest.mark.parametrize('input_dim', [54, 72])
def test_trunk_head_backpropagates_to_backbone_and_gyro(input_dim):
    torch.manual_seed(42)
    model = PoseEstimator(ModelConfig(input_dim=input_dim, num_segments=3, embedding_size=8,
                                     hidden_size=6, num_layers=1, dropout=0))
    inputs = torch.randn(2, 4, input_dim, requires_grad=True)
    output = model(inputs)
    # Isolate trunk gradients by exactly matching all other supervised outputs.
    losses = PoseTrunkLoss(0, 50)(output, output['pose'].detach(),
                                 orientation_target=output['orientation'].detach(),
                                 orientation_valid=torch.ones(2, 4, 3, dtype=torch.bool),
                                 trunk_target=torch.ones(2, 4, 4),
                                 trunk_valid=torch.ones(2, 4, 4, dtype=torch.bool))
    losses['total'].backward()
    for gradient in (model.trunk_head.weight.grad, model.backbone.input_projection[0].weight.grad,
                     inputs.grad.reshape(2, 4, 9, input_dim // 9)[..., 3:6]):
        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0
