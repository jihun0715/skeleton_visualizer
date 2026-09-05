"""Tests for the ROS/Qt-independent IMU time-series buffer."""

from concurrent.futures import ThreadPoolExecutor
import unittest

from imu_visualizer.series_buffer import TimeSeriesRingBuffer


class TimeSeriesRingBufferTest(unittest.TestCase):
    def test_default_window_is_thirty_seconds(self) -> None:
        buffer = TimeSeriesRingBuffer()

        self.assertEqual(buffer.history_seconds, 30.0)

    def test_appends_one_messages_mapping_to_curve_deques(self) -> None:
        buffer = TimeSeriesRingBuffer()

        rolled_back = buffer.append(
            '/ebimu/imu_0/data',
            12.5,
            {
                'orientation/x': 1.0,
                'orientation/y': 2.0,
            },
        )

        self.assertFalse(rolled_back)
        self.assertEqual(
            buffer.snapshot(),
            {
                'orientation/x': ((12.5, 1.0),),
                'orientation/y': ((12.5, 2.0),),
            },
        )

    def test_time_window_trims_every_curve_from_global_high_watermark(self) -> None:
        buffer = TimeSeriesRingBuffer(history_seconds=30.0)
        buffer.append('/data', 1.0, {'x': 1.0, 'y': 10.0})
        buffer.append('/mag', 10.0, {'m': 100.0})
        buffer.append('/data', 31.0, {'x': 2.0})
        buffer.append('/mag', 31.01, {'m': 101.0})

        self.assertEqual(
            buffer.snapshot(('x', 'y', 'm')),
            {
                'x': ((31.0, 2.0),),
                'y': (),
                'm': ((10.0, 100.0), (31.01, 101.0)),
            },
        )

    def test_selected_snapshot_preserves_requested_and_insertion_order(self) -> None:
        buffer = TimeSeriesRingBuffer(history_seconds=100.0)
        buffer.append('/source_a', 5.0, {'shared': 50.0, 'a': 1.0})
        buffer.append('/source_b', 3.0, {'shared': 30.0, 'b': 2.0})

        snapshot = buffer.snapshot(('b', 'shared', 'missing', 'a'))

        self.assertEqual(tuple(snapshot), ('b', 'shared', 'missing', 'a'))
        self.assertEqual(snapshot['shared'], ((5.0, 50.0), (3.0, 30.0)))
        self.assertEqual(snapshot['missing'], ())

    def test_snapshot_with_origin_is_atomic_and_resets_on_rollback(self) -> None:
        buffer = TimeSeriesRingBuffer(history_seconds=100.0)
        buffer.append('/data', 50.0, {'x': 1.0})
        buffer.append('/data', 51.0, {'x': 2.0})

        origin, snapshot = buffer.snapshot_with_origin(('x',))

        self.assertEqual(origin, 50.0)
        self.assertEqual(snapshot['x'], ((50.0, 1.0), (51.0, 2.0)))

        buffer.append('/data', 5.0, {'x': 3.0})
        origin, snapshot = buffer.snapshot_with_origin(('x',))
        self.assertEqual(origin, 5.0)
        self.assertEqual(snapshot['x'], ((5.0, 3.0),))

    def test_source_rollback_atomically_starts_a_new_epoch(self) -> None:
        buffer = TimeSeriesRingBuffer(history_seconds=100.0)
        buffer.append('/data', 100.0, {'old_data': 1.0})
        buffer.append('/mag', 99.0, {'old_mag': 2.0})

        rolled_back = buffer.append('/data', 10.0, {'new_data': 3.0})

        self.assertTrue(rolled_back)
        self.assertEqual(
            buffer.snapshot(('old_data', 'old_mag', 'new_data')),
            {'old_data': (), 'old_mag': (), 'new_data': ((10.0, 3.0),)},
        )
        self.assertFalse(
            buffer.append('/mag', 9.0, {'new_mag': 4.0})
        )

    def test_equal_source_timestamps_do_not_trigger_rollback(self) -> None:
        buffer = TimeSeriesRingBuffer()
        buffer.append('/data', 1.0, {'x': 1.0})

        rolled_back = buffer.append('/data', 1.0, {'x': 2.0})

        self.assertFalse(rolled_back)
        self.assertEqual(buffer.snapshot()['x'], ((1.0, 1.0), (1.0, 2.0)))

    def test_clear_selected_and_clear_all(self) -> None:
        buffer = TimeSeriesRingBuffer()
        buffer.append('/data', 10.0, {'x': 1.0, 'y': 2.0})

        buffer.clear(('x', 'missing'))

        self.assertEqual(buffer.snapshot(('x', 'y')), {'x': (), 'y': ((10.0, 2.0),)})
        buffer.clear()
        self.assertEqual(buffer.snapshot(), {})
        self.assertFalse(buffer.append('/data', 1.0, {'x': 3.0}))

    def test_concurrent_sources_do_not_lose_samples(self) -> None:
        buffer = TimeSeriesRingBuffer(history_seconds=1000.0)

        def append_source(source_index: int) -> None:
            source = f'/source_{source_index}'
            curve = f'curve_{source_index}'
            for timestamp in range(200):
                buffer.append(source, timestamp, {curve: timestamp})

        with ThreadPoolExecutor(max_workers=8) as executor:
            tuple(executor.map(append_source, range(8)))

        snapshot = buffer.snapshot(f'curve_{index}' for index in range(8))
        for index in range(8):
            samples = snapshot[f'curve_{index}']
            self.assertEqual(len(samples), 200)
            self.assertEqual(samples[0], (0.0, 0.0))
            self.assertEqual(samples[-1], (199.0, 199.0))

    def test_rejects_invalid_window_timestamp_keys_and_values(self) -> None:
        with self.assertRaises(ValueError):
            TimeSeriesRingBuffer(history_seconds=0.0)
        buffer = TimeSeriesRingBuffer()
        with self.assertRaises(ValueError):
            buffer.append('', 1.0, {'x': 1.0})
        with self.assertRaises(ValueError):
            buffer.append('/data', float('nan'), {'x': 1.0})
        with self.assertRaises(ValueError):
            buffer.append('/data', 1.0, {'': 1.0})
        with self.assertRaises(ValueError):
            buffer.append('/data', 1.0, {'x': float('inf')})


if __name__ == '__main__':
    unittest.main()
