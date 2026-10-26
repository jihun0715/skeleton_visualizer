"""Geometry checks runnable with NumPy and unittest, without PyTorch."""

import unittest

import numpy as np

from posture_estimator.transforms import (
    normalize_pose_yaw, randomize_imu_rotations, sample_mounting_rotations,
)


class TransformTests(unittest.TestCase):
    def test_rotations_are_proper_bounded_and_angle_uniform(self):
        rotations = sample_mounting_rotations(np.random.default_rng(123), 20.0, count=20000)
        identity = np.broadcast_to(np.eye(3), rotations.shape)
        np.testing.assert_allclose(rotations.swapaxes(-1, -2) @ rotations, identity, atol=1e-14)
        np.testing.assert_allclose(np.linalg.det(rotations), 1.0, atol=1e-14)
        angles = np.rad2deg(np.arccos(np.clip((np.trace(rotations, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
        self.assertGreaterEqual(angles.min(), 0.0)
        self.assertLessEqual(angles.max(), 20.0)
        counts, _ = np.histogram(angles, bins=10, range=(0, 20))
        self.assertTrue(np.all(np.abs(counts - 2000) < 200))
        # Rodrigues' skew part recovers the axis; verify isotropic first/second moments.
        axes = np.stack((rotations[:, 2, 1] - rotations[:, 1, 2],
                         rotations[:, 0, 2] - rotations[:, 2, 0],
                         rotations[:, 1, 0] - rotations[:, 0, 1]), axis=-1)
        axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
        np.testing.assert_allclose(axes.mean(axis=0), 0, atol=0.02)
        np.testing.assert_allclose((axes**2).mean(axis=0), 1/3, atol=0.02)

    def test_mounting_offset_is_sensor_specific_constant_and_physically_consistent(self):
        rng = np.random.default_rng(7)
        orientations = sample_mounting_rotations(rng, 170, count=24).reshape(6, 4, 3, 3)
        local_acc = rng.normal(size=(6, 4, 3))
        reference_acc = (orientations @ local_acc[..., None])[..., 0]
        features = np.concatenate((reference_acc.reshape(6, 12) / 30, orientations.reshape(6, 36)), axis=1)
        original = features.copy()
        augmented = randomize_imu_rotations(features, 20, np.random.default_rng(42))
        transformed_ori = augmented[:, 12:].reshape(6, 4, 3, 3)
        offsets = orientations.swapaxes(-1, -2) @ transformed_ori
        np.testing.assert_allclose(offsets, np.broadcast_to(offsets[0], offsets.shape), atol=1e-14)
        self.assertFalse(np.allclose(offsets[0, 0], offsets[0, 1]))
        self.assertFalse(np.allclose(offsets[0], np.eye(3)))
        new_local_acc = (offsets.swapaxes(-1, -2) @ local_acc[..., None])[..., 0]
        np.testing.assert_allclose((transformed_ori @ new_local_acc[..., None])[..., 0], reference_acc, atol=1e-14)
        np.testing.assert_array_equal(augmented[:, :12], features[:, :12])
        np.testing.assert_array_equal(features, original)

    def test_zero_angle_identity_dtype_and_seed(self):
        features = np.arange(5 * 48, dtype=np.float32).reshape(5, 48)
        zero = randomize_imu_rotations(features, 0, np.random.default_rng(1))
        np.testing.assert_array_equal(zero, features)
        a = randomize_imu_rotations(features, 20, np.random.default_rng(42))
        b = randomize_imu_rotations(features, 20, np.random.default_rng(42))
        c = randomize_imu_rotations(features, 20, np.random.default_rng(43))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        self.assertEqual(a.dtype, np.float32)

    def test_invalid_rotation_range(self):
        for angle in (-1, 180.01, np.nan, np.inf):
            with self.subTest(angle=angle), self.assertRaisesRegex(ValueError, "rotation_max_degrees"):
                sample_mounting_rotations(np.random.default_rng(1), angle)

    def test_yaw_normalization_removes_translation_and_time_varying_heading(self):
        names = ("LShank", "RThigh", "Pelvis", "LThigh", "Trunk")
        canonical = np.array([[.1, .15, -.5], [0, -.15, 0], [0, 0, 0],
                              [0, .15, 0], [.2, 0, .5]])
        headings = [-np.pi, -0.3, 0, 0.9, np.pi / 2]
        world = []
        for yaw in headings:
            c, s = np.cos(yaw), np.sin(yaw)
            rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            world.append(canonical @ rotation.T + np.array([4, -2, 1.3]))
        world = np.asarray(world)
        original = world.copy()
        normalized = normalize_pose_yaw(world, names)
        np.testing.assert_allclose(normalized, np.broadcast_to(canonical, world.shape), atol=1e-14)
        np.testing.assert_array_equal(normalized[:, 2], 0)
        np.testing.assert_array_equal(world, original)
        # Overlapping windows must give identical GT, independent of window context.
        np.testing.assert_array_equal(normalize_pose_yaw(world[2:4], names), normalized[2:4])

    def test_yaw_preserves_height_and_pairwise_distances(self):
        rng = np.random.default_rng(9)
        names = ("Pelvis", "Trunk", "LThigh", "RThigh")
        pose = rng.normal(size=(10, 4, 3)).astype(np.float32)
        normalized = normalize_pose_yaw(pose, names)
        np.testing.assert_array_equal(normalized[..., 2], pose[..., 2] - pose[:, 0, None, 2])
        np.testing.assert_allclose(normalized[:, 2, 0] - normalized[:, 3, 0], 0, atol=5e-7)
        self.assertTrue(np.all(normalized[:, 2, 1] > normalized[:, 3, 1]))
        original_lengths = np.linalg.norm(pose[:, :, None] - pose[:, None, :], axis=-1)
        normalized_lengths = np.linalg.norm(normalized[:, :, None] - normalized[:, None, :], axis=-1)
        np.testing.assert_allclose(normalized_lengths, original_lengths, atol=1e-6)
        self.assertEqual(normalized.dtype, np.float32)

    def test_missing_or_degenerate_heading_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "RThigh"):
            normalize_pose_yaw(np.zeros((2, 2, 3)), ["Pelvis", "LThigh"])
        pose = np.zeros((2, 3, 3))
        pose[:, 1, 2] = 0.2  # Vertical separation alone cannot define yaw.
        with self.assertRaisesRegex(ValueError, "Cannot determine yaw at frame 0"):
            normalize_pose_yaw(pose, ["Pelvis", "LThigh", "RThigh"])


if __name__ == "__main__":
    unittest.main()
