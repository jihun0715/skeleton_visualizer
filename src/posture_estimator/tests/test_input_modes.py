"""Column-only loading, mounting/noise invariance, and trunk preview contracts."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from posture_estimator.data import WindowDataset
from posture_estimator.imu import input_columns, matrix_to_rpy, rpy_matrix
from posture_estimator.noise import NoiseConfig, apply_window_noise
from posture_estimator.preview import MultiPreviewCollector
from posture_estimator.reporting import export_visualizations
from posture_estimator.transforms import randomize_imu_rotations, sample_mounting_rotations
from posture_estimator.trunk import TrunkMetrics
from posture_estimator.visualization import predicted_ground_z
from window_fixtures import window_payload, save_window, edit_metadata


class InputModeTests(unittest.TestCase):
    def test_exact_column_exclusion_and_checkpoint_mode_selection(self):
        with tempfile.TemporaryDirectory() as d:
            payload = window_payload()
            blocks = payload['x'].reshape(4, 4, 9)
            blocks[..., 6:] = np.arange(4 * 4 * 3).reshape(4, 4, 3) / 20
            path = save_window(Path(d) / 'window.npz', payload)
            for mode, dim in [('none', 24), ('no_yaw', 32)]:
                dataset = WindowDataset([path], imu_orientation=mode)
                np.testing.assert_array_equal(dataset.read_window(0)['x'], payload['x'][:, input_columns(mode)])
                self.assertEqual(dataset.schema['input_dim'], dim)
                restored = WindowDataset([path], expected_schema=dataset.schema)
                self.assertEqual(restored.imu_orientation, mode)
            self.assertEqual(sorted(set(range(36)) - set(input_columns('no_yaw'))), [8, 17, 26, 35])
            with self.assertRaisesRegex(ValueError, 'schema mismatch'):
                WindowDataset([path], expected_schema=dataset.schema, imu_orientation='none')

    def test_none_does_not_consult_quaternion_reference_acceleration_or_rotation_validity(self):
        with tempfile.TemporaryDirectory() as d:
            a = window_payload()
            first = WindowDataset([save_window(Path(d) / 'a.npz', a)])
            a['x'].reshape(4, 4, 9)[..., 6:] = np.nan
            a['imu_orientation_valid'][:] = False
            a['imu_quat'][:] = np.nan
            a['ori'][:] = np.nan
            a['acc'][:] = np.nan
            edit_metadata(a, 'imu_reference_to_mocap', [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
            edit_metadata(a, 'gravity_vector', [1, 2, 3])
            path = save_window(Path(d) / 'b.npz', a)
            second = WindowDataset([path], expected_schema=first.schema)
            np.testing.assert_array_equal(first.read_window(0)['x'], second.read_window(0)['x'])
            with self.assertRaisesRegex(ValueError, 'selected x'):
                WindowDataset([path], imu_orientation='no_yaw')

    def test_no_yaw_does_not_use_discarded_yaw_values(self):
        with tempfile.TemporaryDirectory() as d:
            a = window_payload()
            first = WindowDataset([save_window(Path(d) / 'a.npz', a)], imu_orientation='no_yaw')
            a['x'][:, [8, 17, 26, 35]] = np.nan
            second = WindowDataset([save_window(Path(d) / 'b.npz', a)], expected_schema=first.schema)
            np.testing.assert_array_equal(first.read_window(0)['x'], second.read_window(0)['x'])

    def test_mounting_rotates_both_local_vectors_and_tilt_without_heading_dependence(self):
        rng = np.random.default_rng(8)
        rpy = rng.uniform(-.6, .6, size=(5, 4, 3))
        rpy[..., 2] = rng.uniform(-3, 3, size=(5, 4))
        local = rng.normal(size=(5, 4, 6))
        features = np.concatenate((local, rpy[..., :2]), axis=-1).reshape(5, 32)
        offsets = sample_mounting_rotations(np.random.default_rng(10), 20)
        changed = randomize_imu_rotations(features, 20, np.random.default_rng(10)).reshape(5, 4, 8)
        for start in (0, 3):
            np.testing.assert_allclose(changed[..., start:start+3],
                                       np.einsum('sji,tsj->tsi', offsets, local[..., start:start+3]), atol=1e-12)
        expected = matrix_to_rpy(np.einsum('tsij,sjk->tsik', rpy_matrix(rpy), offsets))[..., :2]
        np.testing.assert_allclose(changed[..., 6:], expected, atol=1e-12)
        no_orientation = randomize_imu_rotations(local.reshape(5, 24), 20, np.random.default_rng(10))
        np.testing.assert_allclose(no_orientation.reshape(5, 4, 6), changed[..., :6], atol=1e-12)

    def test_so3_noise_does_not_rotate_local_acceleration_or_gyro(self):
        for dim in (24, 32):
            inputs = np.arange(4 * dim, dtype=np.float32).reshape(4, dim) / 100
            changed, _ = apply_window_noise(inputs, np.zeros((4, 3, 3)),
                                            NoiseConfig(imu_noise=True, imu_lin_noise_std_mps2=0),
                                            root_index=0, acc_divisor=30)
            np.testing.assert_array_equal(changed.reshape(4, 4, -1)[..., :6], inputs.reshape(4, 4, -1)[..., :6])
            if dim == 32:
                self.assertFalse(np.array_equal(changed, inputs))

    def test_trunk_metrics_use_component_masks_and_physical_units(self):
        metrics = TrunkMetrics()
        pred = np.array([[[1., 2., 3., 4.], [99, 99, 99, 99]]])
        target = np.array([[[.8, 1., 1., 1.], [np.nan]*4]])
        valid = np.array([[[True]*4, [False]*4]])
        metrics.update(pred, target, valid)
        result = metrics.compute()
        self.assertAlmostEqual(result['trunk_height_m_mae'], .2)
        self.assertAlmostEqual(result['trunk_velocity_mps_mae'], 2)
        self.assertEqual(result['trunk_velocity_frames'], 1)

    def test_trunk_preview_average_floor_position_and_exports(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            dataset = WindowDataset([save_window(path / 'bag/w.npz')])
            window = dataset.read_window(0)
            collector = MultiPreviewCollector(dataset, 4)
            motion = dict(target_trunk_motion=window['trunk_motion'][None],
                          trunk_motion_valid=window['trunk_motion_valid'][None])
            for offset in (0.0, .2):
                collector.update([0], window['y'][None], window['y'][None], window['time_ns'][None],
                                 prediction_trunk_motion=window['trunk_motion'][None] + offset, **motion)
            clip = next(iter(collector.clips.values()))
            np.testing.assert_allclose(clip.trunk_arrays()['prediction_trunk_motion'], window['trunk_motion'] + .1)
            floor = predicted_ground_z(window['y'], dataset.schema['segment_names'], window['trunk_motion'])
            np.testing.assert_allclose(floor, -1, atol=1e-6)
            manifest = export_visualizations(collector, dataset.schema, path/'out', path/'overlay.png', 'z',
                                              {'per_segment_mm': dict.fromkeys(dataset.schema['segment_names'], 0)}, [], 1)
            self.assertTrue(Path(manifest['clips'][0]['files']['trunk_motion']).is_file())
            with np.load(path/'out/preview.npz') as data:
                np.testing.assert_allclose(data['pred_trunk_motion'], window['trunk_motion'] + .1)
            self.assertTrue((path/'overlay.png').is_file())


if __name__ == '__main__':
    unittest.main()
