"""Whole-bag targets and heading-independent local feature storage."""

import unittest

import numpy as np

from dataset_forming.alignment import align_group, quaternion_matrix
from dataset_forming.kinematics import matrix_to_rpy, trunk_targets
from test_core import bag_fixture


class KinematicsTests(unittest.TestCase):
    def test_trunk_velocity_rotates_world_derivative_into_body_not_rotated_position(self):
        time = np.arange(7) * .02
        stamps = 1_792_000_000_000_000_000 + np.rint(time * 1e9).astype(np.int64)
        pos = np.stack((2 * time + 4, -time + 5, .5 * time + 1.3), axis=-1)
        yaw = np.linspace(0, np.pi / 2, len(time))
        quat = np.stack((yaw * 0, yaw * 0, np.sin(yaw / 2), np.cos(yaw / 2)), axis=-1)
        rotation = quaternion_matrix(quat)
        valid = np.ones(len(time), dtype=bool)
        motion, mask = trunk_targets(pos, rotation, valid, valid, stamps)
        np.testing.assert_allclose(motion[:, 0], pos[:, 2])
        expected = np.einsum('tji,j->ti', rotation, [2, -1, .5])
        np.testing.assert_allclose(motion[:, 1:], expected, atol=1e-12)
        self.assertTrue(mask.all())
        # Rotating a stationary world position must not invent linear velocity.
        still, _ = trunk_targets(np.broadcast_to([4., 5., 1.3], pos.shape), rotation, valid, valid, stamps)
        np.testing.assert_allclose(still[:, 1:], 0, atol=1e-12)

    def test_missing_position_does_not_create_cross_gap_derivatives(self):
        pos = np.array([[0., 0, 1], [1, 0, 1], [np.nan, 0, 0], [100, 0, 2], [102, 0, 2]])
        rotations = np.broadcast_to(np.eye(3), (5, 3, 3))
        pv = np.array([True, True, False, True, True])
        rv = np.array([True, False, False, True, True])
        motion, mask = trunk_targets(pos, rotations, pv, rv, np.arange(5, dtype=np.int64) * 1_000_000_000)
        np.testing.assert_allclose(motion[[0, 3, 4], 1], [1, 2, 2])
        self.assertTrue(mask[1, 0])
        self.assertFalse(mask[1, 1:].any())
        self.assertFalse(mask[2].any())

    def test_world_heading_changes_only_stored_yaw(self):
        bag, config = bag_fixture(seconds=1.3)
        baseline = align_group(bag, next(iter(bag.groups)), config)
        for stream in bag.imu.values():
            stream.quaternions = [[0, 0, np.sin(.65), np.cos(.65)]] * len(stream.recorded)
        # Archive-only calibration/gravity must not affect the input blocks.
        config.imu_reference_to_mocap = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        config.gravity_vector = [0, 0, -9.81]
        changed = align_group(bag, next(iter(bag.groups)), config)
        a, b = baseline.arrays['x'].reshape(-1, 4, 9), changed.arrays['x'].reshape(-1, 4, 9)
        np.testing.assert_array_equal(a[..., :8], b[..., :8])
        np.testing.assert_allclose(b[..., 8], 1.3, atol=1e-6)

    def test_overlapping_windows_slice_identical_trunk_targets(self):
        bag, config = bag_fixture(seconds=1.3)
        stream = bag.poses[next(iter(bag.groups.values()))['Trunk']]
        t = np.arange(len(stream.recorded)) / 50
        stream.vectors = np.stack((t**2, t * 0, 1 + t**2), axis=-1).tolist()
        aligned = align_group(bag, next(iter(bag.groups)), config)
        first, second = aligned.windows[:2]
        a = aligned.arrays['trunk_motion'][slice(*first)]
        b = aligned.arrays['trunk_motion'][slice(*second)]
        np.testing.assert_array_equal(a[1:], b[:-1])
        # Interior derivative at t=.02 is .04, including in the second window.
        self.assertAlmostEqual(float(b[0, 1]), .04, places=6)

    def test_euler_single_axis_and_gimbal_lock_are_finite(self):
        q = np.array([[np.sin(.2), 0, 0, np.cos(.2)],
                      [0, np.sqrt(.5), 0, np.sqrt(.5)]])
        rpy = matrix_to_rpy(quaternion_matrix(q))
        np.testing.assert_allclose(rpy[0], [.4, 0, 0], atol=1e-7)
        self.assertTrue(np.isfinite(rpy).all())
        self.assertAlmostEqual(rpy[1, 1], np.pi / 2)


if __name__ == '__main__':
    unittest.main()
