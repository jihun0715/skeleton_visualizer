"""Unit tests for live and replay time semantics."""

import unittest

from skeleton_visualizer.pose_cache import CachedPose
from skeleton_visualizer.time_policy import ClockEvent, TimePolicy


def sample(
    *,
    steady_ns: int,
    ros_ns: int | None,
    epoch: int,
) -> CachedPose:
    return CachedPose(object(), steady_ns, ros_ns, epoch)


class LiveTimePolicyTest(unittest.TestCase):
    def test_live_is_ready_without_clock(self) -> None:
        policy = TimePolicy('live', stale_timeout_sec=0.5)
        self.assertTrue(policy.clock_started)
        self.assertTrue(policy.can_render)

    def test_live_staleness_uses_only_monotonic_receive_time(self) -> None:
        policy = TimePolicy('live', stale_timeout_sec=0.5)
        value = sample(steady_ns=1_000_000_000, ros_ns=100, epoch=0)
        self.assertFalse(
            policy.is_stale(
                value,
                now_steady_ns=1_500_000_000,
                now_ros_ns=9_000_000_000,
            )
        )
        self.assertTrue(
            policy.is_stale(
                value,
                now_steady_ns=1_500_000_001,
                now_ros_ns=100,
            )
        )


class BagTimePolicyTest(unittest.TestCase):
    def test_first_zero_clock_is_valid_and_starts_new_epoch(self) -> None:
        policy = TimePolicy('bag', stale_timeout_sec=0.5)
        self.assertFalse(policy.can_render)
        observation = policy.observe_clock(0)
        self.assertEqual(observation.event, ClockEvent.FIRST)
        self.assertEqual(observation.epoch, 1)
        self.assertTrue(policy.can_render)

    def test_equal_and_forward_clock_do_not_change_epoch(self) -> None:
        policy = TimePolicy('bag', stale_timeout_sec=0.5)
        policy.observe_clock(10)
        self.assertEqual(policy.observe_clock(10).event, ClockEvent.NONE)
        observation = policy.observe_clock(20)
        self.assertEqual(observation.event, ClockEvent.NONE)
        self.assertEqual(observation.epoch, 1)

    def test_backward_clock_starts_new_epoch(self) -> None:
        policy = TimePolicy('bag', stale_timeout_sec=0.5)
        policy.observe_clock(100)
        observation = policy.observe_clock(99)
        self.assertEqual(observation.event, ClockEvent.BACKWARD)
        self.assertEqual(observation.epoch, 2)

    def test_pause_does_not_age_pose_in_wall_time(self) -> None:
        policy = TimePolicy('bag', stale_timeout_sec=0.5)
        first = policy.observe_clock(2_000_000_000)
        value = sample(
            steady_ns=1,
            ros_ns=2_000_000_000,
            epoch=first.epoch,
        )
        self.assertFalse(
            policy.is_stale(
                value,
                now_steady_ns=999_000_000_000,
                now_ros_ns=2_000_000_000,
            )
        )

    def test_old_epoch_and_negative_ros_age_are_stale(self) -> None:
        policy = TimePolicy('bag', stale_timeout_sec=0.5)
        policy.observe_clock(100)
        self.assertTrue(
            policy.is_stale(
                sample(steady_ns=0, ros_ns=100, epoch=0),
                now_steady_ns=0,
                now_ros_ns=100,
            )
        )
        self.assertTrue(
            policy.is_stale(
                sample(steady_ns=0, ros_ns=101, epoch=1),
                now_steady_ns=0,
                now_ros_ns=100,
            )
        )

    def test_missing_clock_timeout_uses_steady_time(self) -> None:
        policy = TimePolicy(
            'bag', stale_timeout_sec=0.5, clock_start_timeout_sec=5.0
        )
        self.assertFalse(policy.clock_wait_timed_out(10, 5_000_000_009))
        self.assertTrue(policy.clock_wait_timed_out(10, 5_000_000_010))
        policy.observe_clock(0)
        self.assertFalse(policy.clock_wait_timed_out(10, 99_000_000_000))


if __name__ == '__main__':
    unittest.main()
