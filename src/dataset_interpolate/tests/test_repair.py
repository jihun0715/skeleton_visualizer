import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from dataset_interpolate.alignment import regrid_mocap
from dataset_interpolate.repair import needs_predictions, repair_trial, validate_policy
from dataset_interpolate.schema import FILLED, MISSING, SEGMENTS


def build_trial():
    t = np.arange(151, dtype=np.int64)*20_000_000
    n, j = len(t), len(SEGMENTS)
    pose = np.zeros((n,j,3))
    pose[:,SEGMENTS.index('Trunk'),2] = .5
    pose[:,SEGMENTS.index('LThigh'),1] = .15
    pose[:,SEGMENTS.index('RThigh'),1] = -.15
    foot = SEGMENTS.index('LFoot')
    pose[:,foot,2] = -.75 + np.maximum(0, 1-abs((np.arange(n)-75)/8))
    rotation = np.broadcast_to(np.eye(3),(n,j,3,3)).copy()
    rotation[:,foot] = Rotation.from_euler('x', 40*(pose[:,foot,2:3]+.75),degrees=True).as_matrix()
    trunk = np.zeros((n,4))
    trunk[:,0] = 1.5
    quat = Rotation.from_matrix(rotation.reshape(-1,3,3)).as_quat().reshape(n,j,4)
    data = dict(time_ns=t, segment_names=np.asarray(SEGMENTS), sample_rate_hz=np.array(50.),
                acc_valid=np.ones((n,9),bool), gyro_valid=np.ones((n,9),bool))
    for i in range(j):
        data[f'raw_time_{i}'] = t.copy()
        data[f'raw_pos_{i}'] = pose[:,i] + [2., 3., 1.]
        data[f'raw_quat_{i}'] = quat[:,i].copy()
    regrid_mocap(data)
    return data, dict(pose=pose,rotation=rotation,trunk=trunk,valid=np.ones(n,bool))


class TestRepair(unittest.TestCase):
    def test_methods_and_rotation_boundary_residual(self):
        data, pred = build_trial()
        i = SEGMENTS.index('LFoot')
        raw = data[f'raw_pos_{i}']
        original = raw.copy()
        truth_q = data[f'raw_quat_{i}'].copy()
        raw[51:100] = np.nan
        data[f'raw_quat_{i}'][60:90] = np.nan
        regrid_mocap(data)
        pred['pose'][:,i,2] += .2
        # A constant noncommuting world-frame error verifies left-multiplied correction.
        pred['rotation'][:,i] = Rotation.from_euler('y',20,degrees=True).as_matrix() @ pred['rotation'][:,i]
        pred['pose'][:,i,0] += np.linspace(0,.2,len(raw))
        for method in 'ABCD':
            with self.subTest(method=method):
                result, events = repair_trial(data, None if method == 'A' else pred, method=method)
                json.dumps(events, allow_nan=False)
                np.testing.assert_equal(result['mocap_pos'],data['mocap_pos'])
                keep = result['pos_source'] != MISSING
                np.testing.assert_equal(result['filled_pos'][keep], data['mocap_pos'][keep])
                self.assertEqual(np.sum(result['filled_pos_source']==FILLED),49)
                self.assertEqual(np.sum(result['filled_rot_source']==FILLED),30)
                self.assertTrue(np.isnan(raw[75]).all())
                if method in ('A','B'):
                    self.assertLess(result['filled_pos'][75,i,2],original[75,2]-.5)
                elif method == 'C':
                    self.assertAlmostEqual(result['filled_pos'][75,i,2],original[75,2]+.2,places=6)
                else:
                    np.testing.assert_allclose(result['filled_pos'][:,i],original,atol=1e-6)
                    recovered = result['filled_quat'][:,i]
                    np.testing.assert_allclose(np.abs((truth_q*recovered).sum(-1)),1.,atol=1e-6)

    def test_world_root_trunk_ablation_and_turn_threshold(self):
        data, pred = build_trial()
        z = .2*np.maximum(0,1-abs((np.arange(151)-75)/25))
        sec = data['time_ns']*1e-9
        x = .3*(np.cos(2*np.pi*(sec-1))-1)
        pred['trunk'][:,0] += z
        pred['trunk'][:,1] = -.6*np.pi*np.sin(2*np.pi*(sec-1))
        for i in range(len(SEGMENTS)):
            pos = data[f'raw_pos_{i}']
            pos[:,2] += z
            pos[:,0] += x
            pos[51:100] = np.nan
            data[f'raw_quat_{i}'][51:100] = np.nan
        regrid_mocap(data)
        i = SEGMENTS.index('Pelvis')
        filled,_ = repair_trial(data,pred)
        linear,_ = repair_trial(data,pred,use_trunk=False)
        np.testing.assert_allclose(filled['filled_pos'][75,i], [1.4,3.,1.2], atol=.001)
        np.testing.assert_allclose(linear['filled_pos'][75,i], [2.,3.,1.], atol=1e-6)
        for side in ['RThigh','LThigh']:
            k = SEGMENTS.index(side)
            data[f'raw_pos_{k}'][100:,1] = 6-data[f'raw_pos_{k}'][100:,1]
        regrid_mocap(data)
        result, events = repair_trial(data,pred)
        self.assertTrue(np.isnan(result['filled_pos'][75,i]).all())
        self.assertTrue(np.isfinite(result['relative_pose'][75]).all())
        self.assertTrue(any(e['reason']=='world_reference_unavailable' for e in events))

    def test_invalid_raw_packet_between_grid_points_and_quality_limits(self):
        data, pred = build_trial()
        i = SEGMENTS.index('LHand')
        t = data['time_ns']
        raw_t = np.arange(0,t[-1]+1,5_000_000,dtype=np.int64)
        raw_pos = np.zeros((len(raw_t),3))
        raw_pos[:,0] = (raw_t*1e-9)**2 + 2
        raw_pos[:,1:] = [3.,1.]
        k = 201
        truth = raw_pos[k].copy()
        raw_pos[k] = np.nan
        data[f'raw_time_{i}'] = raw_t
        data[f'raw_pos_{i}'] = raw_pos
        data[f'raw_quat_{i}'] = np.tile([0.,0.,0.,1.],(len(raw_t),1))
        regrid_mocap(data)
        result,events = repair_trial(data,pred,hermite=True)
        self.assertFalse(np.any(result['filled_pos_source']==FILLED))
        self.assertEqual(result[f'raw_filled_pos_source_{i}'][k],FILLED)
        np.testing.assert_allclose(result[f'raw_filled_pos_{i}'][k],truth,atol=.0001)
        self.assertEqual(events[0]['position_correction'],'hermite')
        self.assertEqual(events[0]['right_ns'],raw_t[k+1])
        held,events = repair_trial(data,pred,max_position_residual_m=.1)
        self.assertEqual(held[f'raw_filled_pos_source_{i}'][k],MISSING)
        self.assertEqual(events[0]['reason'],'boundary_residual_exceeds_limit')

    def test_one_sided_and_dropout(self):
        data,pred = build_trial()
        i = SEGMENTS.index('LFoot')
        data[f'raw_quat_{i}'][:5] = np.nan
        data[f'raw_pos_{i}'][51:100] = np.nan
        data['acc_valid'][75,8] = False
        regrid_mocap(data)
        held,events = repair_trial(data,pred)
        self.assertEqual(set(e['reason'] for e in events), {'imu_or_model_coverage','missing_boundary'})
        self.assertTrue(np.isnan(held['filled_pos'][75,i]).all())
        filled,_ = repair_trial(data,method='A')
        self.assertEqual(filled['filled_pos_source'][75,i],FILLED)
        _,events = repair_trial(data,method='A',max_gap_seconds=.9)
        self.assertIn('gap_too_long', [e['reason'] for e in events])

    def test_surviving_trunk_orientation_resolves_turn_during_position_gap(self):
        data, pred = build_trial()
        angles = np.clip((np.arange(151) - 50) / 50, 0., 1.) * 150.
        turns = Rotation.from_euler('z', angles[:, None], degrees=True)
        for j in range(len(SEGMENTS)):
            p = data[f'raw_pos_{j}']
            p[:] = turns.apply(p - [2.,3.,1.]) + [2.,3.,1.]
            data[f'raw_quat_{j}'] = (turns * Rotation.from_quat(data[f'raw_quat_{j}'])).as_quat()
            p[51:100] = np.nan
            if SEGMENTS[j] != 'Trunk':
                data[f'raw_quat_{j}'][51:100] = np.nan
        regrid_mocap(data)
        result, _ = repair_trial(data, pred)
        thigh = SEGMENTS.index('LThigh')
        np.testing.assert_allclose(result['filled_pos'][75, thigh],
                                   turns[75].apply(pred['pose'][75, thigh]) + [2.,3.,1.], atol=1e-6)

    def test_world_bridge_uses_exact_off_grid_boundaries_for_duration_limit(self):
        data, pred = build_trial()
        for i in range(len(SEGMENTS)):
            data[f'raw_time_{i}'] += 3_000_000
            data[f'raw_pos_{i}'][51:100] = np.nan
            data[f'raw_quat_{i}'][51:100] = np.nan
        regrid_mocap(data)
        result, events = repair_trial(data, pred, max_gap_seconds=1.)
        self.assertTrue(np.isfinite(result['filled_pos'][75]).all())
        inner = [e for e in events if e['gap_seconds'] is not None]
        self.assertTrue(all(e['gap_seconds'] == 1. and e['status'] == 'filled' for e in inner))

    def test_per_component_duration_policy(self):
        data, pred = build_trial()
        i = SEGMENTS.index('LFoot')
        data[f'raw_pos_{i}'][51:100] = np.nan
        data[f'raw_quat_{i}'][51:100] = np.nan
        regrid_mocap(data)
        policy = [
            {'method':'B', 'min_seconds':1., 'max_seconds':2.},
            {'method':'D', 'max_seconds':1., 'segments':['LFoot'], 'components':['position']},
            {'method':'A', 'max_seconds':1.},
        ]
        _, events = repair_trial(data, pred, method='A', policy=policy)
        self.assertEqual([e['method'] for e in events], ['D','A'])
        self.assertTrue(all(e['status'] == 'filled' for e in events))
        policy = [{'method':'A', 'max_seconds':1., 'components':['rotation']}]
        self.assertFalse(needs_predictions(policy=policy))
        _, events = repair_trial(data, policy=policy)
        self.assertEqual([e['reason'] for e in events], ['outside_policy', None])
        for rule in [{'method':'Y','max_seconds':2}, {'method':'A','max_seconds':0},
                     {'method':'A','max_seconds':1,'components':['xyz']},
                     {'method':'A','max_seconds':1,'segments':['Alien']},
                     {'method':'A','max_seconds':1,'typo':1}]:
            with self.subTest(rule=rule), self.assertRaises(ValueError):
                validate_policy([rule])

    def test_missing_packets_and_interleaved_actual_anchors(self):
        data,pred = build_trial()
        i = SEGMENTS.index('LFoot')
        times = data[f'raw_time_{i}']+3_000_000
        keep = np.ones(len(times), bool)
        keep[51:100] = False
        data[f'raw_time_{i}'] = times[keep]
        data[f'raw_pos_{i}'] = data[f'raw_pos_{i}'][keep]
        data[f'raw_quat_{i}'] = data[f'raw_quat_{i}'][keep]
        regrid_mocap(data)
        result,events = repair_trial(data,pred)
        inner = [e for e in events if e['component']=='position' and e['status']=='filled']
        self.assertEqual(len(inner),1)
        self.assertEqual(inner[0]['left_ns'],times[50])
        self.assertEqual(inner[0]['right_ns'],times[100])
        self.assertEqual(inner[0]['grid_samples'],50)
        self.assertEqual(result['filled_pos_source'][100,i], FILLED)


if __name__ == '__main__':
    unittest.main()
