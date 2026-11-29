import json

import numpy as np
import pytest

from dataset_interpolate.downstream import export_windows, FOUR_IMUS
from dataset_interpolate.schema import ALIGNED, FILLED, MISSING, OBSERVED, SCHEMA, SEGMENTS, trunk_targets


def data_for_export():
    n = 16
    order = [6, 2, 0, 3, 8, 5, 1, 4, 7]
    q = np.tile([0.,0.,0.,1.], (n,len(SEGMENTS),1))
    p = np.zeros((n,len(SEGMENTS),3), dtype=np.float32)
    p[:,SEGMENTS.index('LThigh'),1] = .15
    p[:,SEGMENTS.index('RThigh'),1] = -.15
    p[:,SEGMENTS.index('Trunk'),0] = np.arange(n) * .05
    src = np.full(p.shape[:2], ALIGNED, np.uint8)
    block = np.broadcast_to(np.array(order)[None,:,None], (n,9,3)).astype(np.float32)
    meta = dict(schema=SCHEMA, source_bag='/raw/trial', relative_bag='kick/trial', group='/Body0_dynamic',
                imu_topics=[f'/ebimu/imu_{i}/data' for i in order],
                source_position_unit='mm', time_source='recorded', bag_id='source-take',
                repair={'method':'D','checkpoint_sha256':'test-digest'})
    data = dict(metadata_json=np.array(json.dumps(meta)), time_ns=10**18+np.arange(n,dtype=np.int64)*100_000_000,
                imu_names=np.array([f'imu{i}' for i in order]), segment_names=np.array(SEGMENTS),
                sample_rate_hz=np.array(10.), acc_sensor=block*30., gyro=block.copy(),
                imu_quat=np.tile([0.,0.,0.,1.], (n,9,1)), acc_valid=np.ones((n,9),bool),
                gyro_valid=np.ones((n,9),bool), imu_orientation_valid=np.ones((n,9),bool),
                mocap_pos=p.copy(), mocap_quat=q.copy(), pos_source=src.copy(), rot_source=src.copy(),
                filled_pos=p.copy(), filled_quat=q.copy(), filled_pos_source=src.copy(), filled_rot_source=src.copy())
    for seg in ['Trunk', 'LThigh']:
        j = SEGMENTS.index(seg)
        data['pos_source'][8,j] = MISSING
        data['mocap_pos'][8,j] = np.nan
        data['filled_pos_source'][8,j] = FILLED
    j = SEGMENTS.index('LFoot')
    data['mocap_quat'][4,j] = np.nan
    data['rot_source'][4,j] = MISSING
    data['filled_rot_source'][4,j] = FILLED
    data['imu_orientation_valid'][1,order.index(1)] = False
    data['imu_quat'][1,order.index(1)] = np.nan
    data['trunk_motion'], data['trunk_motion_valid'] = trunk_targets(data)
    return data


def test_export_source_and_derived_target_provenance(tmp_path):
    d = data_for_export()
    clean, mix = tmp_path/'clean', tmp_path/'mix'
    assert export_windows(d, clean, window_seconds=.2) == 13
    assert export_windows(d, mix, window_seconds=.2, include_filled=True) == 15
    assert not (clean/'window_00000007.npz').exists()
    with np.load(mix/'window_00000007.npz', allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['x'][:,::9], [[1.,2.,3.,4.]]*2)
        np.testing.assert_array_equal(archive['imu_names'], FOUR_IMUS)
        assert archive['x'].shape == (2,36)
        assert archive['pose_target_source'][1,SEGMENTS.index('LHand')] == FILLED
        assert archive['rotation_target_source'][1,SEGMENTS.index('LHand')] == FILLED
        assert archive['trunk_motion_source'][0,0] == ALIGNED
        assert (archive['trunk_motion_source'][0,1:] == FILLED).all()
        np.testing.assert_allclose(archive['trunk_motion'][:,1], .5, rtol=1e-5)
        record = json.loads(str(archive['metadata_json']))
        assert record['contains_filled_labels'] and record['bag_id'] == 'source-take'
        assert record['repair']['checkpoint_sha256'] == 'test-digest'
    with np.load(clean/'window_00000003.npz') as archive:
        assert not archive['mocap_orientation_valid'][1,SEGMENTS.index('LFoot')]
        assert not json.loads(str(archive['metadata_json']))['contains_filled_labels']
    with np.load(mix/'window_00000003.npz') as archive:
        assert archive['mocap_orientation_valid'][1,SEGMENTS.index('LFoot')]
        assert archive['rot_source'][1,SEGMENTS.index('LFoot')] == FILLED
    assert export_windows(d, tmp_path/'tilt', imu_orientation='no_yaw', window_seconds=.2) == 11
    with pytest.raises(FileExistsError):
        export_windows(d, mix, window_seconds=.2)


def test_mounting_names_override_custom_hardware_topics(tmp_path):
    d = data_for_export()
    d['imu_names'] = np.array([*FOUR_IMUS,'s5','s6','s7','s8','s9'])
    assert export_windows(d, tmp_path/'named', stride=5, window_seconds=.2) == 3
    with np.load(tmp_path/'named'/'window_00000000.npz') as archive:
        np.testing.assert_array_equal(archive['x'][0,::9], [6.,2.,0.,3.])
    d = data_for_export()
    hardware_names = d['imu_names'].tolist()
    hardware_names[hardware_names.index('imu1')] = 'ChestIMU'
    d['imu_names'] = np.array(hardware_names)
    with pytest.raises(ValueError, match='Conflicting mounting assignment.*ChestIMU'):
        export_windows(d, tmp_path/'wrong-mount')
    d['imu_names'] = np.array(['sensor'+str(k) for k in range(9)])
    meta = json.loads(str(d['metadata_json']))
    meta['imu_topics'] = ['/sensor/'+str(k) for k in range(9)]
    d['metadata_json'] = np.array(json.dumps(meta))
    with pytest.raises(ValueError, match='assignment'):
        export_windows(d, tmp_path/'bad')
