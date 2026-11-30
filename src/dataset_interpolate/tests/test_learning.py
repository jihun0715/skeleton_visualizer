import json

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from dataset_interpolate.cli import parser
from dataset_interpolate.learning import _epoch, checkpoint_splits, predict_trial, train_model
from dataset_interpolate.schema import ALIGNED, MISSING, OBSERVED, SCHEMA, SEGMENTS, save_trial, trunk_targets
from dataset_interpolate.windows import augmented, features, labels, window_starts


def trial(bag='one', n=15, yaw=0.):
    names = list(SEGMENTS)
    heading = Rotation.from_euler('z', yaw)
    local = np.zeros((len(names), 3))
    local[names.index('LThigh'), 1] = .2
    local[names.index('RThigh'), 1] = -.2
    local[names.index('Trunk')] = [.1, .05, .4]
    offset = np.column_stack((np.arange(n) * .01, np.zeros(n), np.ones(n)))
    world = offset[:, None] + heading.apply(local)
    rng = np.random.default_rng(15)
    data = dict(time_ns=np.arange(n, dtype=np.int64) * 20_000_000, sample_rate_hz=np.array(50.),
                imu_names=np.array([f'imu{i}' for i in range(9)]), segment_names=np.array(names),
                acc_sensor=rng.normal(size=(n, 9, 3)).astype(np.float32),
                gyro=rng.normal(size=(n, 9, 3)).astype(np.float32),
                acc_valid=np.ones((n, 9), dtype=bool), gyro_valid=np.ones((n, 9), dtype=bool),
                imu_quat=np.tile([0., 0., 0., 1.], (n, 9, 1)),
                imu_orientation_valid=np.ones((n, 9), dtype=bool),
                mocap_pos=world, mocap_quat=np.tile(heading.as_quat(), (n, len(names), 1)),
                pos_source=np.full((n, len(names)), ALIGNED, dtype=np.uint8),
                rot_source=np.full((n, len(names)), OBSERVED, dtype=np.uint8),
                metadata_json=np.array(json.dumps({'schema': SCHEMA, 'bag_id': bag,
                                                   'imu_topics': [f'/i/{i}' for i in range(9)]})))
    data['trunk_motion'], data['trunk_motion_valid'] = trunk_targets(data)
    return data


def test_model_grid_bridges_at_most_100ms_without_changing_repair_masks():
    data = trial()
    rows = [0, 5, 10]
    times = data['time_ns'][rows].copy()
    times[-1] += 1  # Second interval exceeds the limit by 1 ns.
    for j in range(9):
        data[f'raw_imu_time_{j}'] = times
        for raw, key in [('acc', 'acc_sensor'), ('gyro', 'gyro'), ('quat', 'imu_quat')]:
            data[f'raw_imu_{raw}_{j}'] = data[key][rows, j]
    for j in range(len(SEGMENTS)):
        data[f'raw_time_{j}'] = times
        data[f'raw_pos_{j}'] = data['mocap_pos'][rows, j]
        data[f'raw_quat_{j}'] = data['mocap_quat'][rows, j]
    data['pos_source'][1:5] = MISSING
    data['acc_valid'][1:5] = False
    expected = np.arange(len(data['time_ns'])) <= 5
    for mode in ('none', 'no_yaw'):
        np.testing.assert_array_equal(features(data, mode)[1], expected)
    targets, good = labels(data, list(SEGMENTS))
    np.testing.assert_array_equal(good, expected)
    np.testing.assert_array_equal(targets['rot_ok'].all(axis=1), expected)
    np.testing.assert_array_equal(targets['trunk_ok'].all(axis=1), expected)
    assert (data['pos_source'][1:5] == MISSING).all()
    assert not data['acc_valid'][1:5].any()


def test_features_use_only_selected_channels_and_mounts():
    data = trial()
    base = Rotation.from_euler('zyx', [.3, .1, .2])
    data['imu_quat'][:] = base.as_quat()
    x, good = features(data, 'no_yaw')
    assert x.shape == (15, 72) and good.all()
    data['imu_quat'][:] = (Rotation.from_euler('z', 1.4) * base).as_quat()
    other, _ = features(data, 'no_yaw')
    np.testing.assert_allclose(other, x, atol=1e-6)
    a = augmented(x, np.random.default_rng(2), 20., 0., 0.).reshape(15, 9, 8)
    b = augmented(other, np.random.default_rng(2), 20., 0., 0.).reshape(15, 9, 8)
    np.testing.assert_allclose(a, b, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(a[..., :3], axis=-1),
                               np.linalg.norm(data['acc_sensor'] / 30., axis=-1), atol=1e-6)
    data['imu_orientation_valid'][0, 8] = False
    assert not features(data, 'no_yaw')[1][0]
    del data['imu_quat'], data['imu_orientation_valid']
    x, good = features(data, 'none')
    assert x.shape == (15, 54) and good.all()


def test_target_coordinates_and_sources():
    data = trial(yaw=1.1)
    names = list(SEGMENTS)
    hand = names.index('RHand')
    data['pos_source'][5, hand] = MISSING
    data['rot_source'][2, hand] = MISSING
    targets, good = labels(data, names)
    assert good.sum() == 14 and not good[5]
    assert not targets['rot_ok'][2, hand]
    np.testing.assert_allclose(targets['pose'][0, names.index('Trunk')], [.1, .05, .4], atol=1e-6)
    np.testing.assert_allclose(targets['rotation'][1, hand], np.eye(3), atol=1e-6)
    np.testing.assert_array_equal(window_starts(good, 4), [0, 1, 6, 7, 8, 9, 10, 11])


def test_train_cli_defaults_and_weight_overrides():
    command = ['train', '--train', 'train', '--output', 'run']
    defaults = vars(parser().parse_args(command))
    expected = dict(learning_rate=.0003, weight_decay=0., embedding_size=512, hidden_size=512,
                    num_layers=2, dropout=.2, velocity_weight=0., orientation_weight=.01,
                    trunk_weight=.01, batch_size=64, epochs=100)
    assert {key: defaults[key] for key in expected} == expected
    tuned = parser().parse_args([*command, '--weight-decay', '.02', '--velocity-weight', '.25'])
    assert (tuned.weight_decay, tuned.velocity_weight) == (.02, .25)


def test_pose_velocity_compares_motion_in_metres_per_second():
    # Two frames at 10 Hz. The non-root target advances 0.1 m along each axis.
    target = torch.zeros(1, 2, 2, 3)
    target[:, 1, 0] = 10.  # A root residual must contribute neither position nor velocity loss.
    target[:, 1, 1] = .1
    row = dict(x=torch.zeros(1, 2, 1), pose=target,
               rotation=torch.eye(3).expand(1, 2, 2, 3, 3), rot_ok=torch.ones(1, 2, 2, dtype=torch.bool),
               trunk=torch.zeros(1, 2, 4), trunk_ok=torch.ones(1, 2, 4, dtype=torch.bool))

    class FramePositions(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.positions = torch.nn.Parameter(torch.zeros_like(target))
            self.register_buffer('nonroot', torch.tensor([1]))

        def forward(self, x):
            return dict(pose=self.positions, rotation=row['rotation'], trunk=row['trunk'])

    model = FramePositions()
    weights = dict(orientation_weight=0., trunk_weight=0., sample_rate_hz=10., velocity_weight=.25)
    val = _epoch(model, [row], 'cpu', **weights)
    train = _epoch(model, [row], 'cpu', optimizer=torch.optim.SGD(model.parameters(), lr=.01), **weights)
    for metrics in (train, val):
        assert metrics['pose_velocity_mse'] == pytest.approx(1.)
        assert metrics['loss'] == pytest.approx(.005 + .25)
    # Only the velocity error moves the first frame, whose initial position error was zero.
    assert (model.positions[0, 0, 1] < 0).all()


def test_training_and_target_free_inference(tmp_path):
    data = trial()
    data['pos_source'][1, 0] = MISSING
    data['rot_source'][5, 2] = MISSING
    data['trunk_motion_valid'][8, 0] = False
    source, val, checkpoint = tmp_path/'train.npz', tmp_path/'val.npz', tmp_path/'best.pt'
    save_trial(source, data)
    save_trial(val, trial('two'))
    args = dict(epochs=1, window_frames=4, batch_size=4, hidden_size=6, embedding_size=5,
                num_layers=1, acc_noise=.01, mount_degrees=5.)
    stats = train_model([source], [val], checkpoint, **args)
    # Only starts 9, 10 and 11 are clean across positions, all rotations and trunk components.
    assert stats['train_windows'] == 3 and stats['val_windows'] == 12
    assert stats['best_epoch'] == 1 and np.isfinite(stats['history'][0]['val']['loss'])
    assert stats['history'][0]['val']['pose_velocity_mse'] is None
    assert checkpoint_splits(checkpoint)['val_bag_ids'] == ['two']
    # No mocap, derived trunk labels, GT masks or unused IMU orientation available at inference.
    inputs = {k: data[k] for k in ['acc_sensor', 'gyro', 'acc_valid', 'gyro_valid', 'time_ns',
                                    'imu_names', 'segment_names', 'sample_rate_hz', 'metadata_json']}
    inputs['acc_valid'][7, 0] = False
    result = predict_trial(inputs, checkpoint, batch_size=3)
    np.testing.assert_array_equal(result['window_count'], [1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1])
    assert np.isnan(result['pose'][7]).all() and np.isfinite(result['pose'][result['valid']]).all()
    assert np.isfinite(result['rotation'][result['valid']]).all()
    assert np.isfinite(result['trunk'][result['valid']]).all()
    np.testing.assert_allclose(result['pose'][result['valid'], 0], 0.)
    r = result['rotation'][result['valid'], 1]
    np.testing.assert_allclose(np.linalg.det(r), 1., atol=1e-5)
    np.testing.assert_allclose(r @ r.transpose(0, 2, 1), np.tile(np.eye(3), (len(r), 1, 1)), atol=1e-5)
    inputs['imu_names'] = inputs['imu_names'][::-1]
    with pytest.raises(ValueError, match='imu_names'):
        predict_trial(inputs, checkpoint)
    with pytest.raises(FileExistsError):
        train_model([source], [], checkpoint, **args)


def test_inactive_losses_allow_missing_labels_and_disable_untrained_predictions(tmp_path):
    data = trial()
    data['rot_source'][:] = MISSING
    data['trunk_motion_valid'][:] = False
    data['imu_orientation_valid'][0] = False
    source, checkpoint = tmp_path/'one.npz', tmp_path/'pose.pt'
    save_trial(source, data)
    with pytest.raises(ValueError, match='No clean windows'):
        train_model([source], [], checkpoint, epochs=1, window_frames=4)
    result = train_model([source], [], checkpoint, epochs=1, window_frames=4, orientation_weight=0.,
                         trunk_weight=0., mode='no_yaw', hidden_size=4, embedding_size=4, num_layers=1)
    assert result['train_windows'] == 11
    pred = predict_trial(data, checkpoint)
    assert np.isnan(pred['rotation']).all() and np.isnan(pred['trunk']).all()
    assert not pred['valid'][0] and pred['valid'][1:].all()


def test_split_rejects_conversion_copies_and_shared_subjects(tmp_path):
    data = trial()
    train, val = tmp_path/'one.npz', tmp_path/'copy.npz'
    save_trial(train, data)
    save_trial(val, data)
    with pytest.raises(ValueError, match='overlap'):
        train_model([train], [val], tmp_path/'none.pt', window_frames=3)
    for bag in ('a', 'b'):
        data = trial(bag)
        info = json.loads(data['metadata_json'].item())
        data['metadata_json'] = np.array(json.dumps({**info, 'subject_id': 'participant'}))
        save_trial(tmp_path/f'{bag}.npz', data)
    with pytest.raises(ValueError, match='subjects'):
        train_model([tmp_path/'a.npz'], [tmp_path/'b.npz'], tmp_path/'none.pt', window_frames=3)
