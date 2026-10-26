"""Physical units, SO(3), temporal consistency, and independent noise controls."""

import unittest

import numpy as np

from posture_estimator.noise import NoiseConfig, apply_window_noise, gaussian_so3


class NoiseTests(unittest.TestCase):
    def setUp(self):
        self.pose = np.random.default_rng(12).normal(size=(6, 5, 3)).astype(np.float32)
        self.pose[:, 2] = 0
        rotations = gaussian_so3(np.random.default_rng(13), 60, 24).reshape(6, 4, 3, 3)
        self.features = np.concatenate((np.full((6, 12), 0.1), rotations.reshape(6, 36)), axis=1).astype(np.float32)

    def apply(self, config, **kwargs):
        return apply_window_noise(self.features, self.pose, config, root_index=2,
                                  acc_divisor=30, **kwargs)

    def test_switches_and_zero_scales_leave_inputs_exactly_unchanged(self):
        for config in (NoiseConfig(), NoiseConfig(True, True, 0, 0, 0)):
            features, pose = self.apply(config)
            np.testing.assert_array_equal(features, self.features)
            np.testing.assert_array_equal(pose, self.pose)
            self.assertFalse(np.shares_memory(features, self.features))
            self.assertFalse(np.shares_memory(pose, self.pose))

    def test_mocap_is_per_point_constant_offset_root_fixed_and_velocity_preserved(self):
        original = self.pose.copy()
        features, pose = self.apply(NoiseConfig(mocap_noise=True), seed=34)
        offset = pose - self.pose
        np.testing.assert_allclose(offset, np.broadcast_to(offset[:1], offset.shape), atol=2e-7)
        np.testing.assert_array_equal(pose[:, 2], 0)
        self.assertFalse(np.allclose(offset[0, 0], offset[0, 1]))
        np.testing.assert_allclose(np.diff(pose, axis=0), np.diff(self.pose, axis=0), atol=3e-7)
        np.testing.assert_array_equal(features, self.features)
        np.testing.assert_array_equal(self.pose, original)
        self.assertEqual(pose.dtype, self.pose.dtype)

    def test_mocap_standard_deviation_is_mm_per_coordinate(self):
        pose = np.zeros((1, 40001, 3), dtype=np.float64)
        _, noisy = apply_window_noise(self.features[:1], pose, NoiseConfig(mocap_noise=True),
                                     root_index=0, acc_divisor=30, seed=43)
        samples = noisy[0, 1:]
        np.testing.assert_allclose(samples.mean(axis=0), 0, atol=2e-5)
        np.testing.assert_allclose(samples.std(axis=0), 0.001, rtol=0.02)

    def test_acceleration_offset_is_constant_and_respects_normalization_divisor(self):
        config = NoiseConfig(imu_noise=True, imu_lin_noise_std_mps2=0.03, imu_rot_noise_std_degrees=0)
        base = self.features.astype(np.float64)
        a, target = apply_window_noise(base, self.pose, config, root_index=2, acc_divisor=30, seed=7)
        b, _ = apply_window_noise(base, self.pose, config, root_index=2, acc_divisor=10, seed=7)
        offset_a, offset_b = a[:, :12] - base[:, :12], b[:, :12] - base[:, :12]
        np.testing.assert_allclose(offset_a, np.broadcast_to(offset_a[:1], offset_a.shape), atol=1e-15)
        np.testing.assert_allclose(offset_a * 30, offset_b * 10, atol=1e-15)
        self.assertGreater(np.linalg.norm(offset_a), 0)
        np.testing.assert_array_equal(a[:, 12:], base[:, 12:])
        np.testing.assert_array_equal(target, self.pose)

    def test_so3_is_proper_and_log_vectors_have_requested_gaussian_std(self):
        rotations = gaussian_so3(np.random.default_rng(8), 0.1, count=20000)
        np.testing.assert_allclose(rotations.swapaxes(-1, -2) @ rotations,
                                   np.broadcast_to(np.eye(3), rotations.shape), atol=1e-14)
        np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=1e-14)
        theta = np.arccos(np.clip((np.trace(rotations, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
        vectors = np.stack((rotations[:, 2, 1] - rotations[:, 1, 2],
                            rotations[:, 0, 2] - rotations[:, 2, 0],
                            rotations[:, 1, 0] - rotations[:, 0, 1]), axis=-1)
        vectors = np.rad2deg(vectors / (2 * np.sinc(theta / np.pi))[:, None])
        np.testing.assert_allclose(vectors.mean(axis=0), 0, atol=0.002)
        np.testing.assert_allclose(vectors.std(axis=0), 0.1, rtol=0.02)
        np.testing.assert_array_equal(gaussian_so3(np.random.default_rng(1), 0),
                                      np.broadcast_to(np.eye(3), (4, 3, 3)))
        self.assertTrue(np.isfinite(gaussian_so3(np.random.default_rng(1), 1e-12)).all())

    def test_orientation_error_rotates_acceleration_consistently_with_gravity(self):
        rng = np.random.default_rng(11)
        orientation = gaussian_so3(rng, 45, 24).reshape(6, 4, 3, 3)
        local_acc = rng.normal(size=(6, 4, 3))
        for gravity in (None, [0, 0, -9.80665]):
            g = np.zeros(3) if gravity is None else np.array(gravity)
            reference_acc = (orientation @ local_acc[..., None])[..., 0] + g
            original = np.concatenate((reference_acc.reshape(6, 12) / 30, orientation.reshape(6, 36)), axis=1)
            noisy, _ = apply_window_noise(original, self.pose,
                                          NoiseConfig(imu_noise=True, imu_lin_noise_std_mps2=0),
                                          root_index=2, acc_divisor=30, gravity_vector=gravity)
            new_orientation = noisy[:, 12:].reshape(6, 4, 3, 3)
            offsets = new_orientation @ orientation.swapaxes(-1, -2)
            np.testing.assert_allclose(offsets, np.broadcast_to(offsets[:1], offsets.shape), atol=1e-14)
            self.assertFalse(np.allclose(offsets[0, 0], offsets[0, 1]))
            expected_acc = (new_orientation @ local_acc[..., None])[..., 0] + g
            np.testing.assert_allclose(noisy[:, :12].reshape(6, 4, 3) * 30, expected_acc, atol=1e-13)

    def test_components_are_independent_and_originals_are_not_modified(self):
        original_features, original_pose = self.features.copy(), self.pose.copy()
        both_x, both_y = self.apply(NoiseConfig(True, True), seed=44, sample_index=2)
        imu_x, imu_y = self.apply(NoiseConfig(imu_noise=True), seed=44, sample_index=2)
        mocap_x, mocap_y = self.apply(NoiseConfig(mocap_noise=True), seed=44, sample_index=2)
        np.testing.assert_array_equal(both_x, imu_x)
        np.testing.assert_array_equal(both_y, mocap_y)
        np.testing.assert_array_equal(imu_y, original_pose)
        np.testing.assert_array_equal(mocap_x, original_features)
        rotation_only, _ = self.apply(NoiseConfig(imu_noise=True, imu_lin_noise_std_mps2=0), seed=44, sample_index=2)
        np.testing.assert_array_equal(rotation_only[:, 12:], both_x[:, 12:])
        np.testing.assert_array_equal(self.features, original_features)
        np.testing.assert_array_equal(self.pose, original_pose)
        self.assertEqual(both_x.dtype, self.features.dtype)

    def test_seed_and_sample_index_are_reproducible_independent_of_order(self):
        config = NoiseConfig(True, True)
        forward = {i: self.apply(config, seed=42, sample_index=i) for i in range(3)}
        reverse = {i: self.apply(config, seed=42, sample_index=i) for i in reversed(range(3))}
        for index in forward:
            for a, b in zip(forward[index], reverse[index]):
                np.testing.assert_array_equal(a, b)
        for other in (forward[1], self.apply(config, seed=43, sample_index=0)):
            for a, b in zip(forward[0], other):
                self.assertFalse(np.array_equal(a, b))

    def test_settings_and_invalid_inputs(self):
        self.assertFalse(NoiseConfig.from_settings({"epochs": 10}).imu_noise)
        for key in ("mocap_noise_std_mm", "imu_lin_noise_std_mps2", "imu_rot_noise_std_degrees"):
            for value in (-1, float("nan"), float("inf"), "1", True):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    NoiseConfig(**{key: value})
        for key in ("mocap_noise", "imu_noise"):
            with self.assertRaisesRegex(ValueError, key):
                NoiseConfig(**{key: "true"})
        with self.assertRaisesRegex(ValueError, "acc_divisor"):
            apply_window_noise(self.features, self.pose, NoiseConfig(), root_index=2, acc_divisor=0)


if __name__ == "__main__":
    unittest.main()
