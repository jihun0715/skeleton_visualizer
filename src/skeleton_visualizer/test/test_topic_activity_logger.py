"""Unit tests for topic activity collection and plot helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import skeleton_visualizer.topic_activity_logger as logger_module
from skeleton_visualizer.topic_activity_logger import (
    TopicActivityLoggerNode,
    elapsed_seconds,
    save_topic_activity_plot,
    topic_sort_key,
)


HAS_MATPLOTLIB = importlib.util.find_spec('matplotlib') is not None


class TopicActivityHelperTest(unittest.TestCase):
    """Exercise helpers that do not require a running ROS graph."""

    def test_topics_are_grouped_in_diagnostic_order(self) -> None:
        topics = [
            '/rosout',
            '/ebimu/imu_0/data',
            '/Body0_static_Pelvis/pose',
            '/Body0_dynamic_Pelvis/pose',
        ]

        self.assertEqual(
            sorted(topics, key=topic_sort_key),
            [
                '/Body0_dynamic_Pelvis/pose',
                '/Body0_static_Pelvis/pose',
                '/ebimu/imu_0/data',
                '/rosout',
            ],
        )

    def test_sorting_preserves_topic_with_embedded_slash(self) -> None:
        topic = '/Body0_dynamic_Head/Neck/pose'
        topics = ['/tf', topic]

        ordered = sorted(topics, key=topic_sort_key)

        self.assertEqual(ordered[0], topic)

    def test_elapsed_seconds_uses_common_monotonic_session_origin(self) -> None:
        session_start_ns = 10_000_000_000
        timestamps_ns = [
            session_start_ns,
            session_start_ns + 250_000_000,
            session_start_ns + 2_000_000_000,
        ]

        self.assertEqual(
            elapsed_seconds(timestamps_ns, session_start_ns),
            [0.0, 0.25, 2.0],
        )


class TopicActivityNodeLogicTest(unittest.TestCase):
    """Test graph bookkeeping through lightweight non-ROS harnesses."""

    def test_receive_callback_appends_one_monotonic_timestamp(self) -> None:
        record = logger_module._TopicRecord()
        harness = SimpleNamespace(_records={'/tf': record})

        with mock.patch.object(
            logger_module.time,
            'monotonic_ns',
            return_value=12_345,
        ):
            TopicActivityLoggerNode._record_receive(harness, '/tf')

        self.assertEqual(list(record.timestamps_ns), [12_345])

    def test_late_topic_reuses_row_and_subscription_after_reappearance(self) -> None:
        graph_entry = [('/late/topic', ['std_msgs/msg/String'])]
        harness = SimpleNamespace(
            _records={},
            _topic_subscriptions={},
            _attempted_subscriptions=set(),
            _warned=set(),
            get_topic_names_and_types=mock.Mock(
                side_effect=[[], graph_entry, [], graph_entry]
            ),
            count_publishers=mock.Mock(return_value=1),
            get_logger=mock.Mock(
                return_value=SimpleNamespace(info=mock.Mock())
            ),
            _warn_once=mock.Mock(),
        )

        def subscribe(topic_name, type_name, record):
            record.subscribed_types.add(type_name)
            harness._topic_subscriptions[(topic_name, type_name)] = object()
            return True

        harness._subscribe = mock.Mock(side_effect=subscribe)

        for _ in range(4):
            TopicActivityLoggerNode._discover_published_topics(harness)

        self.assertIn('/late/topic', harness._records)
        self.assertEqual(harness._subscribe.call_count, 1)
        self.assertEqual(
            harness._records['/late/topic'].subscribed_types,
            {'std_msgs/msg/String'},
        )

    def test_unsupported_type_does_not_escape_subscription_attempt(self) -> None:
        record = logger_module._TopicRecord()
        harness = SimpleNamespace(
            _topic_subscriptions={},
            _subscription_qos=object(),
            _subscription_event_callbacks=mock.Mock(return_value=None),
            create_subscription=mock.Mock(),
            _warn_once=mock.Mock(),
        )

        with mock.patch.object(
            logger_module,
            'get_message',
            side_effect=RuntimeError('type support unavailable'),
        ):
            subscribed = TopicActivityLoggerNode._subscribe(
                harness,
                '/unsupported',
                'vendor_msgs/msg/Unknown',
                record,
            )

        self.assertFalse(subscribed)
        self.assertIn('vendor_msgs/msg/Unknown', record.errors)
        harness.create_subscription.assert_not_called()
        harness._warn_once.assert_called_once()

    def test_node_save_plot_is_one_shot(self) -> None:
        record = logger_module._TopicRecord()
        record.timestamps_ns.append(1_500_000_000)
        output_path = Path('/tmp/topic_log.png')
        harness = SimpleNamespace(
            _plot_saved=False,
            _output_path=output_path,
            _session_start_ns=1_000_000_000,
            _started_at_text='2026-09-04 12:34:56 KST',
            _records={'/tf': record},
            _status_for=TopicActivityLoggerNode._status_for,
        )

        with (
            mock.patch.object(
                logger_module.time,
                'monotonic_ns',
                return_value=2_000_000_000,
            ),
            mock.patch.object(
                logger_module,
                'save_topic_activity_plot',
                return_value=output_path,
            ) as save_plot,
            mock.patch('builtins.print'),
        ):
            first = TopicActivityLoggerNode.save_plot(harness)
            second = TopicActivityLoggerNode.save_plot(harness)

        self.assertEqual(first, output_path)
        self.assertEqual(second, output_path)
        save_plot.assert_called_once()


@unittest.skipUnless(HAS_MATPLOTLIB, 'matplotlib is not installed on this host')
class TopicActivityPlotTest(unittest.TestCase):
    """Verify the PNG layout without requiring ROS 2."""

    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.output_directory = Path(self.temporary_directory.name) / 'logs'
        self.output_path = self.output_directory / 'topic_log.png'

    def _save_and_capture(
        self,
        events_by_topic: dict[str, list[int]],
        *,
        session_start_ns: int = 1_000_000_000,
        end_ns: int = 11_000_000_000,
    ):
        from matplotlib.figure import Figure

        captured: dict[str, Figure] = {}

        def fake_savefig(
            figure: Figure,
            path: str | Path,
            *args,
            **kwargs,
        ) -> None:
            del args, kwargs
            captured['figure'] = figure
            Path(path).write_bytes(b'png test fixture')

        with mock.patch.object(
            Figure,
            'savefig',
            autospec=True,
            side_effect=fake_savefig,
        ):
            result = save_topic_activity_plot(
                events_by_topic,
                session_start_ns,
                end_ns,
                self.output_path,
                started_at_text='2026-09-04 12:34:56 KST',
            )

        self.assertEqual(result, self.output_path)
        self.assertTrue(self.output_path.is_file())
        return captured['figure']

    def test_gap_is_drawn_as_unconnected_scatter_events(self) -> None:
        start = 1_000_000_000
        figure = self._save_and_capture(
            {
                '/Body0_dynamic_Head/Neck/pose': [
                    start,
                    start + 1_000_000_000,
                    start + 8_000_000_000,
                    start + 9_000_000_000,
                ]
            },
            session_start_ns=start,
            end_ns=start + 10_000_000_000,
        )

        axis = figure.axes[0]
        self.assertEqual(len(axis.lines), 0)
        self.assertEqual(len(axis.collections), 1)
        offsets = axis.collections[0].get_offsets()
        self.assertEqual([float(point[0]) for point in offsets], [0.0, 1.0, 8.0, 9.0])

    def test_zero_message_topic_keeps_its_own_row_and_full_name(self) -> None:
        figure = self._save_and_capture(
            {
                '/Body0_dynamic_Head/Neck/pose': [],
                '/ebimu/imu_0/data': [2_000_000_000],
            }
        )

        self.assertEqual(len(figure.axes), 2)
        labels = [axis.get_ylabel() for axis in figure.axes]
        self.assertIn('/Body0_dynamic_Head/Neck/pose', labels)
        self.assertIn('/ebimu/imu_0/data', labels)

    def test_empty_session_still_produces_explanatory_image(self) -> None:
        figure = self._save_and_capture({})

        visible_text = [text.get_text() for text in figure.texts]
        for axis in figure.axes:
            visible_text.extend(text.get_text() for text in axis.texts)
        self.assertTrue(
            any('topic' in text.lower() for text in visible_text),
            visible_text,
        )

    def test_113_topics_create_one_column_with_113_rows(self) -> None:
        events = {
            f'/Body0_dynamic_Test{index:03d}/pose': []
            for index in range(113)
        }

        figure = self._save_and_capture(events)

        self.assertEqual(len(figure.axes), 113)
        grid = figure.axes[0].get_subplotspec().get_gridspec()
        self.assertEqual(grid.nrows, 113)
        self.assertEqual(grid.ncols, 1)

    def test_repeated_save_atomically_leaves_only_final_png(self) -> None:
        self._save_and_capture({'/tf': [2_000_000_000]})
        self._save_and_capture({'/tf': [3_000_000_000]})

        self.assertEqual(
            [path.name for path in self.output_directory.iterdir()],
            ['topic_log.png'],
        )

    def test_headless_renderer_writes_a_real_png(self) -> None:
        result = save_topic_activity_plot(
            {'/ebimu/imu_0/data': [1_500_000_000]},
            1_000_000_000,
            2_000_000_000,
            self.output_path,
            started_at_text='2026-09-04 12:34:56 KST',
        )

        self.assertEqual(result, self.output_path)
        self.assertTrue(result.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))


if __name__ == '__main__':
    unittest.main()
