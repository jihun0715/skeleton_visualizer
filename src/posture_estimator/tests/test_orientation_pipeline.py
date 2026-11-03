"""Geometry, legacy NPZ migration, gyro augmentation and orientation exports."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from posture_estimator.data import WindowDataset, SEGMENT_NAMES
from posture_estimator.noise import NoiseConfig, apply_window_noise, gaussian_so3
from posture_estimator.preview import MultiPreviewCollector
from posture_estimator.rotations import (OrientationMetrics, angular_error_degrees,
                                         project_to_so3, quaternion_matrices)
from posture_estimator.transforms import normalize_pose_yaw, randomize_imu_rotations
from posture_estimator.visualization import orientation_arrows, visualize_sequence
from posture_estimator.reporting import export_visualizations
from window_fixtures import save_window, window_payload


class OrientationPipelineTests(unittest.TestCase):
    def test_legacy_npz_and_new_npz_produce_identical_60_channel_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            old = WindowDataset([save_window(Path(directory)/'old.npz', window_payload(schema_version=1))])
            new = WindowDataset([save_window(Path(directory)/'new.npz')], expected_schema=old.schema)
            np.testing.assert_array_equal(old.read_window(0)['x'], new.read_window(0)['x'])
            np.testing.assert_array_equal(new.read_window(0)['x'][:, 12:24], window_payload()['gyro'].reshape(4, 12))
            self.assertEqual(new.schema['input_dim'], 60)

    def test_position_and_orientation_use_the_same_heading_transform(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = window_payload()
            # Use a physically sized hip baseline, without unrelated frame drift.
            payload['pose'][:] = payload['pose'][0]
            payload['pose'][:, SEGMENT_NAMES.index('LThigh')] = [.02, .12, -.05]
            payload['pose'][:, SEGMENT_NAMES.index('RThigh')] = [.02, -.12, -.05]
            base = normalize_pose_yaw(payload['pose'], SEGMENT_NAMES)
            yaw = np.array([-2.0, -.4, .6, 2.4])
            q = np.stack((np.zeros(4), np.zeros(4), np.sin(yaw/2), np.cos(yaw/2)), axis=-1)
            rotations = quaternion_matrices(q, np.ones(4, dtype=bool))
            payload['pose'][:] = np.einsum('tij,tsj->tsi', rotations, base)
            payload['mocap_quat'][:] = q[:, None]
            window = WindowDataset([save_window(Path(directory)/'yaw.npz', payload)]).read_window(0)
            np.testing.assert_allclose(window['y'], base, atol=5e-7)
            np.testing.assert_allclose(window['orientation'], np.broadcast_to(np.eye(3), (4, 15, 3, 3)), atol=5e-7)

    def test_invalid_rotation_targets_are_masked_but_invalid_gyro_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = window_payload()
            payload['mocap_quat'][0, 2] = np.nan
            payload['mocap_orientation_valid'][0, 2] = False
            data = WindowDataset([save_window(Path(directory)/'masked.npz', payload)]).read_window(0)
            self.assertFalse(data['orientation_valid'][0, 2])
            np.testing.assert_array_equal(data['orientation'][0, 2], np.eye(3))
            payload['mocap_orientation_valid'][0, 2] = True
            with self.assertRaisesRegex(ValueError, 'mocap_quat'):
                WindowDataset([save_window(Path(directory)/'bad_rotation.npz', payload)])
            payload = window_payload(schema_version=1)
            payload['gyro_valid'][1, 0] = False
            with self.assertRaisesRegex(ValueError, 'gyro_valid'):
                WindowDataset([save_window(Path(directory)/'bad_gyro.npz', payload)])

    def test_gyro_must_agree_with_new_x_channels(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = window_payload()
            payload['x'][0, 12] += 2
            with self.assertRaisesRegex(ValueError, 'gyro channels'):
                WindowDataset([save_window(Path(directory)/'inconsistent.npz', payload)])

    def test_mounting_offset_preserves_reference_angular_velocity(self):
        rng = np.random.default_rng(24)
        orientation = gaussian_so3(rng, 40, 20).reshape(5, 4, 3, 3)
        gyro = rng.normal(size=(5, 4, 3))
        features = np.concatenate((rng.normal(size=(5, 12)), gyro.reshape(5, 12), orientation.reshape(5, 36)), axis=1)
        changed = randomize_imu_rotations(features, 20, np.random.default_rng(7))
        reference_before = np.einsum('tsij,tsj->tsi', orientation, gyro)
        reference_after = np.einsum('tsij,tsj->tsi', changed[:, 24:].reshape(5, 4, 3, 3), changed[:, 12:24].reshape(5, 4, 3))
        np.testing.assert_allclose(reference_before, reference_after, atol=1e-12)
        self.assertFalse(np.allclose(features[:, 12:24], changed[:, 12:24]))
        np.testing.assert_array_equal(features[:, :12], changed[:, :12])
        noisy, _ = apply_window_noise(changed, np.zeros((5, 3, 3)), NoiseConfig(imu_noise=True),
                                      root_index=0, acc_divisor=30)
        np.testing.assert_array_equal(noisy[:, 12:24], changed[:, 12:24])

    def test_quaternion_sign_masked_metrics_and_so3_mean(self):
        q = np.array([[0, 0, 0, 1], [0, 0, np.sqrt(.5), np.sqrt(.5)], [0, 0, 1, 0]])
        matrices = quaternion_matrices(q, np.ones(3, dtype=bool)).astype(float)
        np.testing.assert_array_equal(matrices, quaternion_matrices(-q, np.ones(3, dtype=bool)))
        identity = np.broadcast_to(np.eye(3), matrices.shape)
        np.testing.assert_allclose(angular_error_degrees(matrices, identity), [0, 90, 180], atol=1e-5)
        metrics = OrientationMetrics(['Pelvis', 'LThigh', 'RThigh'])
        metrics.update(matrices[None, None], identity[None, None], np.array([[[True, False, True]]]))
        result = metrics.compute()
        self.assertAlmostEqual(result['orientation_error_deg'], 90)
        self.assertIsNone(result['per_segment_orientation_deg']['LThigh'])
        self.assertEqual(result['orientation_valid_count'], 2)
        near_pi = np.deg2rad([170, -170])
        q = np.stack((np.zeros(2), np.zeros(2), np.sin(near_pi/2), np.cos(near_pi/2)), axis=-1)
        mean = project_to_so3(quaternion_matrices(q, np.ones(2, dtype=bool)).mean(axis=0))
        self.assertAlmostEqual(float(angular_error_degrees(mean, np.eye(3))), 180, places=5)
        self.assertAlmostEqual(np.linalg.det(mean), 1)

    def test_arrow_geometry_respects_matrix_columns_and_validity(self):
        matrices = quaternion_matrices(np.array([[0, 0, np.sqrt(.5), np.sqrt(.5)]]), np.ones(1, dtype=bool))
        arrows = orientation_arrows(np.zeros((1, 3)), matrices, np.array([True]), .06)
        self.assertEqual(arrows.shape, (9, 2, 3))
        np.testing.assert_allclose(arrows[0, 1], [0, .06, 0], atol=1e-8)
        np.testing.assert_allclose(arrows[3, 1], [-.048, 0, 0], atol=1e-8)
        self.assertEqual(orientation_arrows(np.zeros((1, 3)), matrices, np.array([False]), .06).shape, (0, 2, 3))

    def test_preview_rotation_mean_is_proper_and_exports_are_connected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = WindowDataset([save_window(root/'bag/window.npz')])
            window = dataset.read_window(0)
            collector = MultiPreviewCollector(dataset, 4)
            rotations = {'target_orientation': window['orientation'][None],
                         'prediction_orientation': window['orientation'][None],
                         'orientation_valid': window['orientation_valid'][None]}
            for _ in range(2):
                collector.update([0], window['y'][None], window['y'][None], window['time_ns'][None], **rotations)
            clip = next(iter(collector.clips.values()))
            mean = clip.orientation_arrays()['prediction_orientation']
            np.testing.assert_allclose(np.linalg.det(mean), 1, atol=1e-8)
            output = root/'output'
            manifest = export_visualizations(collector, dataset.schema, output, root/'overlay.png', 'z',
                                              {'per_segment_mm': dict.fromkeys(SEGMENT_NAMES, 0)}, [], 1)
            with np.load(output/'preview.npz') as data:
                np.testing.assert_allclose(data['pred_orientation'], mean)
                self.assertTrue(data['orientation_valid'].all())
            self.assertTrue(Path(manifest['clips'][0]['files']['orientation_error']).is_file())
            self.assertTrue((root/'overlay.png').is_file())

    def test_orientation_viewer_mask_and_toggle(self):
        target = np.zeros((2, 2, 3))
        target[:, 1, 2] = -.4
        rotations = np.broadcast_to(np.eye(3), (2, 2, 3, 3)).copy()
        valid = np.array([[True, False], [True, True]])
        args = dict(target_orientation=rotations, prediction_orientation=rotations, orientation_valid=valid)
        figure, _ = visualize_sequence(target, target, ['Pelvis', 'LThigh'], show=False, **args)
        self.assertEqual(len(figure.axes[0].collections), 4)
        self.assertEqual(len(figure.axes[0].collections[2]._segments3d), 9)
        self.assertEqual(len(figure.axes[0].collections[3]._segments3d), 18)
        self.assertIn('Rotation error 0.0 deg', figure._suptitle.get_text())
        figure.clear()
        figure, _ = visualize_sequence(target, target, ['Pelvis', 'LThigh'], show=False, show_orientation=False, **args)
        self.assertEqual(len(figure.axes[0].collections), 2)
        figure.clear()


if __name__ == '__main__':
    unittest.main()
