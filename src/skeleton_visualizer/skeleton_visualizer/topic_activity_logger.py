"""Record receive times for every published ROS topic and render one PNG."""

from __future__ import annotations

from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Optional


try:
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )
    from rosidl_runtime_py.utilities import get_message
except ModuleNotFoundError as error:  # Allow plot helpers to be tested without ROS.
    rclpy = None
    _ROS_IMPORT_ERROR: Optional[BaseException] = error

    class ExternalShutdownException(Exception):
        """Fallback used only while ROS Python packages are unavailable."""

    class Node:  # type: ignore[no-redef]
        """Fallback base used only to keep pure helpers importable."""

    DurabilityPolicy = None
    HistoryPolicy = None
    QoSProfile = None
    ReliabilityPolicy = None
    get_message = None
else:
    _ROS_IMPORT_ERROR = None

try:
    from rclpy.event_handler import SubscriptionEventCallbacks
except (ImportError, ModuleNotFoundError):
    try:
        # Humble keeps this class in qos_event; newer distributions moved it.
        from rclpy.qos_event import SubscriptionEventCallbacks
    except (ImportError, ModuleNotFoundError):
        SubscriptionEventCallbacks = None


NANOSECONDS_PER_SECOND = 1_000_000_000
DISCOVERY_PERIOD_SEC = 1.0
PLOT_DPI = 150
PLOT_WIDTH_INCHES = 18.0
PLOT_ROW_HEIGHT_INCHES = 0.38


def topic_sort_key(topic: str) -> tuple[int, str, str]:
    """Return the stable display order for a ROS topic name."""
    if topic.startswith('/Body0_dynamic_'):
        group = 0
    elif topic.startswith('/Body0_static_'):
        group = 1
    elif topic == '/ebimu_data' or topic.startswith('/ebimu/'):
        group = 2
    else:
        group = 3
    return group, topic.casefold(), topic


def elapsed_seconds(
    timestamps_ns: Sequence[int],
    session_start_ns: int,
) -> list[float]:
    """Convert monotonic timestamps to seconds since the session start."""
    return [
        (int(timestamp_ns) - session_start_ns) / NANOSECONDS_PER_SECOND
        for timestamp_ns in timestamps_ns
    ]


def _atomic_save_figure(figure: Any, output_path: Path) -> None:
    """Save a matplotlib figure beside its destination, then replace atomically."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f'.{output_path.stem}.',
        suffix='.tmp.png',
        dir=str(output_path.parent),
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        figure.savefig(
            temporary_path,
            format='png',
            dpi=PLOT_DPI,
            facecolor='white',
            bbox_inches='tight',
        )
        os.replace(temporary_path, output_path)
    finally:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass


def save_topic_activity_plot(
    events_by_topic: Mapping[str, Sequence[int]],
    session_start_ns: int,
    end_ns: int,
    output_path: str | os.PathLike[str],
    started_at_text: Optional[str] = None,
    topic_statuses: Optional[Mapping[str, str]] = None,
) -> Path:
    """Render topic receive events as an atomic, headless PNG file."""
    import matplotlib

    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt

    destination = Path(output_path).expanduser()
    topics = sorted(events_by_topic, key=topic_sort_key)
    statuses = topic_statuses or {}
    duration_sec = max(0, end_ns - session_start_ns) / NANOSECONDS_PER_SECOND
    total_messages = sum(len(events_by_topic[topic]) for topic in topics)
    started = started_at_text or datetime.now().astimezone().isoformat(
        timespec='seconds'
    )
    title = (
        'ROS topic activity log\n'
        f'start={started}  duration={duration_sec:.3f} s  '
        f'topics={len(topics)}  messages={total_messages}'
    )

    if not topics:
        figure, axis = plt.subplots(figsize=(PLOT_WIDTH_INCHES, 3.5))
        axis.set_axis_off()
        axis.text(
            0.5,
            0.5,
            'No published topics were discovered during this session.',
            ha='center',
            va='center',
            fontsize=12,
            color='#555555',
            transform=axis.transAxes,
        )
        figure.suptitle(title, fontsize=11)
    else:
        figure_height = max(
            3.5,
            len(topics) * PLOT_ROW_HEIGHT_INCHES + 1.7,
        )
        figure, axes_grid = plt.subplots(
            nrows=len(topics),
            ncols=1,
            sharex=True,
            squeeze=False,
            figsize=(PLOT_WIDTH_INCHES, figure_height),
        )
        axes = [row[0] for row in axes_grid]
        x_right = duration_sec if duration_sec > 0.0 else 1.0

        for index, (axis, topic) in enumerate(zip(axes, topics)):
            x_values = elapsed_seconds(events_by_topic[topic], session_start_ns)
            if x_values:
                axis.scatter(
                    x_values,
                    [0.5] * len(x_values),
                    color='#d62728',
                    marker='o',
                    s=3.0,
                    linewidths=0,
                    rasterized=True,
                )
            else:
                status = statuses.get(topic, 'no messages received')
                axis.text(
                    0.01,
                    0.5,
                    status,
                    ha='left',
                    va='center',
                    fontsize=5.5,
                    color='#777777',
                    transform=axis.transAxes,
                )

            axis.set_xlim(0.0, x_right)
            axis.set_ylim(0.0, 1.0)
            axis.set_yticks([])
            axis.set_ylabel(
                topic,
                rotation=0,
                ha='right',
                va='center',
                fontsize=6,
                labelpad=5,
            )
            axis.grid(
                visible=True,
                axis='x',
                color='#d9d9d9',
                linewidth=0.45,
                alpha=0.8,
            )
            axis.set_facecolor('white')
            axis.tick_params(
                axis='x',
                labelsize=7,
                length=2.5,
                width=0.5,
                labelbottom=index == len(topics) - 1,
            )
            for spine in axis.spines.values():
                spine.set_color('#777777')
                spine.set_linewidth(0.45)

        axes[-1].set_xlabel('elapsed time (seconds)', fontsize=8)
        longest_topic = max(len(topic) for topic in topics)
        left_margin = min(0.42, max(0.19, 0.012 + longest_topic * 0.0045))
        figure.subplots_adjust(
            left=left_margin,
            right=0.985,
            bottom=min(0.16, 0.7 / figure_height),
            top=max(0.75, 1.0 - 1.15 / figure_height),
            hspace=0.15,
        )
        figure.suptitle(title, fontsize=10, y=0.995)

    try:
        _atomic_save_figure(figure, destination)
    finally:
        plt.close(figure)
    return destination


@dataclass
class _TopicRecord:
    """Compact receive history and discovery state for one topic row."""

    timestamps_ns: array = field(default_factory=lambda: array('Q'))
    discovered_types: set[str] = field(default_factory=set)
    subscribed_types: set[str] = field(default_factory=set)
    errors: dict[str, str] = field(default_factory=dict)


class TopicActivityLoggerNode(Node):
    """Dynamically subscribe to every currently published ROS topic."""

    def __init__(self) -> None:
        """Prepare output storage and start recurring graph discovery."""
        if rclpy is None:
            raise RuntimeError(
                f'ROS 2 Python packages are unavailable: {_ROS_IMPORT_ERROR}'
            )
        super().__init__('topic_activity_logger')
        self.declare_parameter('output_path', '')
        configured_path = str(self.get_parameter('output_path').value).strip()
        if not configured_path:
            raise ValueError('output_path must not be empty')

        self._output_path = Path(configured_path).expanduser()
        if not self._output_path.is_absolute():
            raise ValueError('output_path must be an absolute path')
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        if not self._output_path.parent.is_dir():
            raise NotADirectoryError(self._output_path.parent)
        if not os.access(self._output_path.parent, os.W_OK):
            raise PermissionError(
                f'output directory is not writable: {self._output_path.parent}'
            )

        self._session_start_ns = time.monotonic_ns()
        self._started_at_text = datetime.now().astimezone().isoformat(
            timespec='seconds'
        )
        self._records: dict[str, _TopicRecord] = {}
        # Do not shadow rclpy.node.Node._subscriptions, which is an internal list.
        self._topic_subscriptions: dict[tuple[str, str], Any] = {}
        self._attempted_subscriptions: set[tuple[str, str]] = set()
        self._warned: set[str] = set()
        self._plot_saved = False

        self._subscription_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._discover_published_topics()
        self._discovery_timer = self.create_timer(
            DISCOVERY_PERIOD_SEC,
            self._discover_published_topics,
        )
        self.get_logger().info(
            f'output={self._output_path} discovery_period={DISCOVERY_PERIOD_SEC:.1f}s '
            f'topics={len(self._records)} '
            f'subscriptions={len(self._topic_subscriptions)}'
        )

    def _discover_published_topics(self) -> None:
        """Create subscriptions for newly discovered published topic/type pairs."""
        try:
            discovered = self.get_topic_names_and_types()
        except Exception as error:  # Graph APIs can race with context shutdown.
            self._warn_once(
                'graph-discovery',
                f'ROS graph discovery failed: {type(error).__name__}: {error}',
            )
            return

        new_topic_count = 0
        new_subscription_count = 0
        for topic_name, type_names in sorted(discovered):
            try:
                has_publisher = self.count_publishers(topic_name) > 0
            except Exception as error:
                self._warn_once(
                    f'publisher-count:{topic_name}',
                    f'cannot count publishers for {topic_name}: '
                    f'{type(error).__name__}: {error}',
                )
                continue
            if not has_publisher:
                continue

            record = self._records.get(topic_name)
            if record is None:
                record = _TopicRecord()
                self._records[topic_name] = record
                new_topic_count += 1

            normalized_types = sorted(set(type_names))
            if not normalized_types:
                record.errors['<unknown>'] = 'ROS graph reported no message type'
                self._warn_once(
                    f'no-type:{topic_name}',
                    f'{topic_name} has a publisher but no discoverable message type',
                )
                continue

            record.discovered_types.update(normalized_types)
            for type_name in normalized_types:
                key = topic_name, type_name
                if key in self._attempted_subscriptions:
                    continue
                self._attempted_subscriptions.add(key)
                if self._subscribe(topic_name, type_name, record):
                    new_subscription_count += 1

        if new_topic_count or new_subscription_count:
            self.get_logger().info(
                f'discovered topics+={new_topic_count} '
                f'subscriptions+={new_subscription_count} '
                f'total_topics={len(self._records)} '
                f'total_subscriptions={len(self._topic_subscriptions)}'
            )

    def _subscribe(
        self,
        topic_name: str,
        type_name: str,
        record: _TopicRecord,
    ) -> bool:
        """Try one dynamic message subscription without affecting other topics."""
        try:
            message_type = get_message(type_name)
            event_callbacks = self._subscription_event_callbacks(
                topic_name,
                type_name,
            )
            arguments: dict[str, Any] = {}
            if event_callbacks is not None:
                arguments['event_callbacks'] = event_callbacks
            # Serialized callbacks avoid decoding payload fields that are never read.
            arguments['raw'] = True
            subscription = self.create_subscription(
                message_type,
                topic_name,
                lambda _message, name=topic_name: self._record_receive(name),
                self._subscription_qos,
                **arguments,
            )
        except Exception as error:
            detail = f'{type(error).__name__}: {error}'
            record.errors[type_name] = detail
            self._warn_once(
                f'subscription:{topic_name}:{type_name}',
                f'cannot subscribe to {topic_name} [{type_name}]: {detail}',
            )
            return False

        self._topic_subscriptions[(topic_name, type_name)] = subscription
        record.subscribed_types.add(type_name)
        record.errors.pop(type_name, None)
        return True

    def _subscription_event_callbacks(
        self,
        topic_name: str,
        type_name: str,
    ) -> Optional[Any]:
        """Build a once-only incompatible-QoS warning callback when supported."""
        if SubscriptionEventCallbacks is None:
            return None
        return SubscriptionEventCallbacks(
            incompatible_qos=lambda event: self._warn_once(
                f'incompatible-qos:{topic_name}:{type_name}',
                f'incompatible QoS for {topic_name} [{type_name}] '
                f'(total={getattr(event, "total_count", "unknown")}, '
                f'policy={getattr(event, "last_policy_kind", "unknown")})',
            )
        )

    def _record_receive(self, topic_name: str) -> None:
        """Append exactly one compact local receive timestamp."""
        record = self._records.get(topic_name)
        if record is not None:
            record.timestamps_ns.append(time.monotonic_ns())

    def _warn_once(self, key: str, message: str) -> None:
        """Avoid warning feedback loops, especially while subscribing to rosout."""
        if key in self._warned:
            return
        self._warned.add(key)
        self.get_logger().warning(message)

    def save_plot(self) -> Optional[Path]:
        """Save the session once; subsequent calls return without rewriting it."""
        if self._plot_saved:
            return self._output_path

        end_ns = time.monotonic_ns()
        events = {
            topic: record.timestamps_ns
            for topic, record in self._records.items()
        }
        statuses = {
            topic: self._status_for(record)
            for topic, record in self._records.items()
            if not record.timestamps_ns
        }
        destination = save_topic_activity_plot(
            events,
            self._session_start_ns,
            end_ns,
            self._output_path,
            self._started_at_text,
            statuses,
        )
        self._plot_saved = True
        duration_sec = (end_ns - self._session_start_ns) / NANOSECONDS_PER_SECOND
        total_messages = sum(len(timestamps) for timestamps in events.values())
        print(
            f'topic_activity_logger: saved {destination} '
            f'topics={len(events)} duration={duration_sec:.3f}s '
            f'messages={total_messages}',
            flush=True,
        )
        return destination

    @staticmethod
    def _status_for(record: _TopicRecord) -> str:
        """Return concise text explaining an empty topic row."""
        if record.errors and not record.subscribed_types:
            failed_types = ', '.join(sorted(record.errors))
            return f'subscription unavailable: {failed_types}'
        if record.errors:
            failed_types = ', '.join(sorted(record.errors))
            return f'no messages; partial type failure: {failed_types}'
        return 'no messages received'


def main(args=None) -> None:
    """Run topic discovery/recording and save the plot during graceful shutdown."""
    if rclpy is None:
        print(
            f'topic_activity_logger: ROS 2 Python packages are unavailable: '
            f'{_ROS_IMPORT_ERROR}',
            file=sys.stderr,
        )
        raise SystemExit(2)

    rclpy.init(args=args)
    node: Optional[TopicActivityLoggerNode] = None
    try:
        node = TopicActivityLoggerNode()
        rclpy.spin(node)
    except (ExternalShutdownException, KeyboardInterrupt):
        pass
    except (OSError, RuntimeError, ValueError) as error:
        print(f'topic_activity_logger: {error}', file=sys.stderr)
        raise SystemExit(2) from error
    finally:
        if node is not None:
            try:
                node.save_plot()
            except Exception as error:
                print(
                    f'topic_activity_logger: failed to save '
                    f'{node._output_path}: {type(error).__name__}: {error}',
                    file=sys.stderr,
                    flush=True,
                )
            try:
                node.destroy_node()
            except KeyboardInterrupt:
                pass
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except KeyboardInterrupt:
                pass


if __name__ == '__main__':
    main()
