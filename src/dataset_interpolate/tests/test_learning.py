import json

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from dataset_interpolate.config import default_config, load_config, load_cli_config
from dataset_interpolate.train import build_parser, train as train_estimator
from dataset_interpolate.transforms import randomize_imu_rotations
from dataset_interpolate.losses import PoseLoss
from dataset_interpolate.learning import checkpoint_splits, predict_trial
from dataset_interpolate.schema import ALIGNED, MISSING, OBSERVED, SCHEMA, SEGMENTS, save_trial, trunk_targets
from dataset_interpolate.windows import features, labels, window_starts


def trial(bag='one', n=15, yaw=0., rate=50.):
    names = list(SEGMENTS)
    heading = Rotation.from_euler('z', yaw)
    local = np.zeros((len(names), 3))
    local[names.index('LThigh'), 1] = .2
    local[names.index('RThigh'), 1] = -.2
    local[names.index('Trunk')] = [.1, .05, .4]
    offset = np.column_stack((np.arange(n) * .01, np.zeros(n), np.ones(n)))
    world = offset[:, None] + heading.apply(local)
    rng = np.random.default_rng(15)
    data = dict(time_ns=np.arange(n, dtype=np.int64) * round(1e9 / rate), sample_rate_hz=np.array(rate),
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


def train_on(training, validation, directory, **options):
    settings = load_config(default_config("train"), "train", overrides={
        "train_dir": [str(path) for path in training], "val_dir": [str(path) for path in validation],
        "output": str(directory), "device": "cpu", "num_workers": 0, **options,
    })
    return train_estimator(settings)


def test_model_grid_bridges_at_most_100ms_without_changing_source_masks():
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


@pytest.mark.parametrize("extra_ns", [0, 1])
def test_repair_uses_inference_alignment_for_existing_trials(extra_ns):
    from dataset_interpolate.alignment import regrid_mocap
    from dataset_interpolate.model import ModelConfig, PoseEstimator
    from dataset_interpolate.repair import repair_trial
    from dataset_interpolate.schema import FILLED
    from dataset_interpolate.windows import contract

    data = trial(n=110)
    grid = data['time_ns']
    # One IMU skips four packets at 50 Hz. The original conversion marked them missing.
    for j in range(9):
        rows = np.arange(len(grid))
        if j == 8:
            rows = np.delete(rows, np.s_[51:55])
        data[f'raw_imu_time_{j}'] = grid[rows]
        for raw, key in [('acc', 'acc_sensor'), ('gyro', 'gyro'), ('quat', 'imu_quat')]:
            data[f'raw_imu_{raw}_{j}'] = data[key][rows, j]
    data['raw_imu_time_8'][51] += extra_ns
    data['acc_valid'][51:55, 8] = data['gyro_valid'][51:55, 8] = False
    for j in range(len(SEGMENTS)):
        data[f'raw_time_{j}'] = grid
        data[f'raw_pos_{j}'] = data['mocap_pos'][:, j].copy()
        data[f'raw_quat_{j}'] = data['mocap_quat'][:, j].copy()
    foot = SEGMENTS.index('LFoot')
    data[f'raw_pos_{foot}'][31:80] = np.nan
    regrid_mocap(data)

    saved = dict(layout=contract(data), mode='no_yaw', window_frames=50,
                 rotation_supervised=[True] * len(SEGMENTS), trunk_supervised=[True] * 4)
    model = PoseEstimator(ModelConfig(input_dim=72, embedding_size=4, hidden_size=4, num_layers=1))
    pred = predict_trial(data, None, prepared=(saved, model))
    pred['imu_valid'].setflags(write=False)  # Parallel evaluation shares read-only arrays.
    for method in 'BCD':
        result, events = repair_trial(data, pred, method=method)
        assert events[0]['reason'] == ('imu_or_model_coverage' if extra_ns else None)
        assert result['filled_pos_source'][52, foot] == (MISSING if extra_ns else FILLED)
    assert not data['acc_valid'][51:55, 8].any()


def test_features_use_only_selected_channels_and_mounts():
    data = trial()
    base = Rotation.from_euler('zyx', [.3, .1, .2])
    data['imu_quat'][:] = base.as_quat()
    x, good = features(data, 'no_yaw')
    assert x.shape == (15, 72) and good.all()
    data['imu_quat'][:] = (Rotation.from_euler('z', 1.4) * base).as_quat()
    other, _ = features(data, 'no_yaw')
    np.testing.assert_allclose(other, x, atol=1e-6)
    a = randomize_imu_rotations(x, 20., np.random.default_rng(2)).reshape(15, 9, 8)
    b = randomize_imu_rotations(other, 20., np.random.default_rng(2)).reshape(15, 9, 8)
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
    command = ['--train', 'train', '--output', 'run']
    defaults = vars(load_cli_config(build_parser().parse_args(command), 'train'))
    expected = dict(learning_rate=.0003, weight_decay=0., embedding_size=512, hidden_size=512,
                    num_layers=2, dropout=.2, velocity_weight=0., orientation_weight=.01,
                    trunk_weight=.01, batch_size=64, epochs=100)
    assert {key: defaults[key] for key in expected} == expected
    tuned = build_parser().parse_args([*command, '--weight-decay', '.02', '--velocity-weight', '.25'])
    assert (tuned.weight_decay, tuned.velocity_weight) == (.02, .25)


def test_pose_velocity_compares_motion_in_metres_per_second():
    # Two frames at 10 Hz. The non-root target advances 0.1 m along each axis.
    target = torch.zeros(1, 2, 2, 3)
    target[:, 1, 0] = 10.  # A root residual must contribute neither position nor velocity loss.
    target[:, 1, 1] = .1
    prediction = torch.zeros_like(target, requires_grad=True)
    loss = PoseLoss(root_index=0, sample_rate_hz=10., velocity_weight=.25)(prediction, target)
    assert loss["velocity"].item() == pytest.approx(1.)
    assert loss["total"].item() == pytest.approx(.005 + .25)
    loss["total"].backward()
    assert (prediction.grad[0, 0, 1] > 0).all()


def test_training_and_target_free_inference(tmp_path):
    data = trial(rate=4.)
    data['pos_source'][1, 0] = MISSING
    data['rot_source'][5, 2] = MISSING
    data['rot_source'][:, -1] = MISSING
    data['trunk_motion_valid'][8, 0] = False
    source, val, checkpoint = tmp_path/'train.npz', tmp_path/'val.npz', tmp_path/'run'/'best.pt'
    save_trial(source, data)
    save_trial(val, trial('two', rate=4.))
    args = dict(epochs=1, batch_size=4, hidden_size=6, embedding_size=5, imu_orientation='none',
                num_layers=1, imu_lin_noise_std_mps2=.01, rotation_max_degrees=5.)
    stats = train_on([source], [val], checkpoint.parent, **args)
    # Only starts 0 and 1 overlap the missing position. Other target masks affect the loss.
    assert stats['train_windows'] == 10 and stats['val_windows'] == 12
    assert stats['best_epoch'] == 1 and np.isfinite(stats['history'][0]['validation']['loss_total'])
    assert stats['history'][0]['validation']['loss_velocity'] == 0.
    training, validation = stats['history'][0]['train'], stats['history'][0]['validation']
    assert training['per_segment_orientation_count'][SEGMENTS[2]] == 36
    assert training['per_segment_orientation_count'][SEGMENTS[-1]] == 0
    assert training['trunk_height_frames'] == 36
    assert training['rotation_augmentation']['rotation_randomize']
    assert training['noise_augmentation']['mocap_noise'] and training['noise_augmentation']['imu_noise']
    assert training['metrics_target'] == validation['metrics_target'] == 'clean GT'
    assert not validation['rotation_augmentation']['rotation_randomize']
    assert not validation['noise_augmentation']['mocap_noise'] and not validation['noise_augmentation']['imu_noise']
    assert checkpoint_splits(checkpoint)['val_bag_ids'] == ['two']
    # No mocap, derived trunk labels, GT masks or unused IMU orientation available at inference.
    inputs = {k: data[k] for k in ['acc_sensor', 'gyro', 'acc_valid', 'gyro_valid', 'time_ns',
                                    'imu_names', 'segment_names', 'sample_rate_hz', 'metadata_json']}
    inputs['acc_valid'][7, 0] = False
    result = predict_trial(inputs, checkpoint, batch_size=3)
    np.testing.assert_array_equal(result['window_count'], [1, 2, 3, 4, 3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1])
    assert np.isnan(result['pose'][7]).all() and np.isfinite(result['pose'][result['valid']]).all()
    assert np.isfinite(result['rotation'][result['valid'], :-1]).all()
    assert np.isnan(result['rotation'][:, -1]).all()
    assert np.isfinite(result['trunk'][result['valid']]).all()
    np.testing.assert_allclose(result['pose'][result['valid'], 0], 0.)
    r = result['rotation'][result['valid'], 1]
    np.testing.assert_allclose(np.linalg.det(r), 1., atol=1e-5)
    np.testing.assert_allclose(r @ r.transpose(0, 2, 1), np.tile(np.eye(3), (len(r), 1, 1)), atol=1e-5)
    inputs['imu_names'] = inputs['imu_names'][::-1]
    with pytest.raises(ValueError, match='imu_names'):
        predict_trial(inputs, checkpoint)
    with pytest.raises(ValueError, match='not empty'):
        train_on([source], [], checkpoint.parent, **args)
    resumed = train_on([source], [val], checkpoint.parent, **{**args, 'epochs': 2},
                       resume=str(checkpoint.with_name('last.pt')))
    assert [entry['epoch'] for entry in resumed['history']] == [1, 2]
    assert resumed['selection'] == 'val_mpjpe_mm'


def test_v1_checkpoint_is_readable_by_restoration(tmp_path):
    from dataset_interpolate.model import ModelConfig, PoseEstimator
    from dataset_interpolate.windows import ACC_DIVISOR, contract

    data = trial(rate=4.)
    layout = contract(data)
    names = layout['segment_names']
    config = ModelConfig(num_segments=len(names), root_index=names.index('Pelvis'),
                         embedding_size=5, hidden_size=6, num_layers=1, dropout=0.)
    model = PoseEstimator(config).eval()
    old = {}
    for key, tensor in model.state_dict().items():
        key = key.replace('backbone.input_projection', 'projection').replace('backbone.temporal_encoder', 'encoder')
        old[key.replace('nonroot_indices', 'nonroot')] = tensor
    arch = config.to_dict()
    arch['segment_count'] = arch.pop('num_segments')
    arch['pelvis_index'] = arch.pop('root_index')
    path = tmp_path / 'old.pt'
    torch.save(dict(format='dataset_interpolate.9imu_pose_trunk.v1', architecture=arch, model=old,
                    mode='none', acc_divisor=ACC_DIVISOR, layout=layout, window_frames=4,
                    rotation_supervised=[True] * len(names), trunk_supervised=[True] * 4,
                    train_bag_ids=['one'], val_bag_ids=[], train_subject_ids=[], val_subject_ids=[]), path)
    with torch.no_grad():
        expected = model(torch.from_numpy(features(data, 'none')[0][:4]).unsqueeze(0))
    predicted = predict_trial(data, path)
    # The first frame belongs to exactly one window, with no overlap averaging.
    for name, output in [('pose', 'pose'), ('rotation', 'orientation'), ('trunk', 'trunk_motion')]:
        np.testing.assert_allclose(predicted[name][0], expected[output][0, 0].numpy(), atol=1e-5)
    assert checkpoint_splits(path)['train_bag_ids'] == ['one']


def test_inactive_losses_allow_missing_labels_and_disable_untrained_predictions(tmp_path):
    data = trial(rate=4.)
    data['rot_source'][:] = MISSING
    data['trunk_motion_valid'][:] = False
    data['imu_orientation_valid'][0] = False
    source, checkpoint = tmp_path/'one.npz', tmp_path/'run'/'best.pt'
    save_trial(source, data)
    with pytest.raises(ValueError, match='No valid mocap orientation targets'):
        train_on([source], [], tmp_path/'without_targets', epochs=1, hidden_size=4, embedding_size=4, num_layers=1)
    result = train_on([source], [], checkpoint.parent, epochs=1, orientation_weight=0.,
                         trunk_weight=0., imu_orientation='no_yaw', hidden_size=4, embedding_size=4, num_layers=1)
    assert result['train_windows'] == 11
    pred = predict_trial(data, checkpoint)
    assert np.isnan(pred['rotation']).all() and np.isnan(pred['trunk']).all()
    assert not pred['valid'][0] and pred['valid'][1:].all()


def test_split_rejects_conversion_copies_and_shared_subjects(tmp_path):
    data = trial(rate=4.)
    train, val = tmp_path/'one.npz', tmp_path/'copy.npz'
    save_trial(train, data)
    save_trial(val, data)
    with pytest.raises(ValueError, match='overlap'):
        train_on([train], [val], tmp_path/'unused')
    for bag in ('a', 'b'):
        data = trial(bag, rate=4.)
        info = json.loads(data['metadata_json'].item())
        data['metadata_json'] = np.array(json.dumps({**info, 'subject_id': 'participant'}))
        save_trial(tmp_path/f'{bag}.npz', data)
    with pytest.raises(ValueError, match='subjects'):
        train_on([tmp_path/'a.npz'], [tmp_path/'b.npz'], tmp_path/'unused')
