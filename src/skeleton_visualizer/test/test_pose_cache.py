"""Unit tests for latest-value cache and replay epochs."""

import unittest

from skeleton_visualizer.pose_cache import PoseCache


class PoseCacheTest(unittest.TestCase):
    def test_latest_value_replaces_only_same_source(self) -> None:
        cache = PoseCache()
        first = object()
        second = object()
        other = object()
        cache.update('pelvis', first, 10, 20)
        cache.update('head', other, 11, 21)
        cache.update('pelvis', second, 12, 22)
        snapshot = cache.snapshot()
        self.assertEqual(len(snapshot), 2)
        self.assertIs(snapshot['pelvis'].message, second)
        self.assertIs(snapshot['head'].message, other)

    def test_snapshot_mapping_is_independent_of_cache(self) -> None:
        cache = PoseCache()
        cache.update('pelvis', object(), 10, 20)
        snapshot = cache.snapshot()
        cache.clear()
        self.assertIn('pelvis', snapshot)
        self.assertEqual(len(cache), 0)

    def test_new_epoch_clears_and_rejects_old_callback(self) -> None:
        cache = PoseCache()
        old_epoch = cache.epoch
        cache.update('pelvis', object(), 10, 20, epoch=old_epoch)
        self.assertEqual(cache.begin_epoch(), 1)
        self.assertEqual(len(cache), 0)
        self.assertFalse(cache.update('pelvis', object(), 11, 21, epoch=old_epoch))
        self.assertTrue(cache.update('pelvis', object(), 12, 22, epoch=1))
        self.assertEqual(cache.snapshot()['pelvis'].epoch, 1)

    def test_epoch_must_advance(self) -> None:
        cache = PoseCache()
        with self.assertRaises(ValueError):
            cache.begin_epoch(0)

    def test_negative_receive_time_is_rejected(self) -> None:
        cache = PoseCache()
        with self.assertRaises(ValueError):
            cache.update('pelvis', object(), -1, None)


if __name__ == '__main__':
    unittest.main()
