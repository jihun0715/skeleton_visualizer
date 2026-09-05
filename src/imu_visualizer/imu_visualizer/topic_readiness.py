"""Wait for configured IMU topic/type pairs to appear in the ROS graph."""

from __future__ import annotations

import math
import sys
import time
from typing import Mapping, Sequence, Tuple

try:
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.parameter import Parameter
except ModuleNotFoundError:  # Permit pure helper tests outside a ROS install.
    rclpy = None  # type: ignore[assignment]
    ExternalShutdownException = RuntimeError  # type: ignore[assignment,misc]
    Node = object  # type: ignore[assignment,misc]
    Parameter = None  # type: ignore[assignment]


TopicExpectation = Tuple[str, str]
_POLL_INTERVAL_SEC = 0.1


def normalize_expectations(
    topic_names: Sequence[str],
    type_names: Sequence[str],
) -> Tuple[TopicExpectation, ...]:
    """Pair parallel ROS parameters and reject an ambiguous contract."""
    if len(topic_names) != len(type_names):
        raise ValueError(
            'expected_topic_names and expected_topic_types must have equal length'
        )

    result = []
    seen = set()
    for position, (topic, type_name) in enumerate(zip(topic_names, type_names)):
        if not isinstance(topic, str) or not topic.startswith('/'):
            raise ValueError(
                f'expected_topic_names[{position}] must be an absolute topic name'
            )
        if not isinstance(type_name, str) or '/msg/' not in type_name:
            raise ValueError(
                f'expected_topic_types[{position}] must be a ROS interface type'
            )
        expectation = (topic, type_name)
        if expectation not in seen:
            result.append(expectation)
            seen.add(expectation)
    return tuple(result)


def find_missing_topics(
    expected: Sequence[TopicExpectation],
    discovered: Mapping[str, Sequence[str]],
) -> Tuple[TopicExpectation, ...]:
    """Return every expected pair absent from the latest ROS graph snapshot."""
    return tuple(
        (topic, type_name)
        for topic, type_name in expected
        if type_name not in discovered.get(topic, ())
    )


def format_missing_topics(
    missing: Sequence[TopicExpectation],
    discovered: Mapping[str, Sequence[str]],
    publisher_types: Mapping[str, Sequence[str]] | None = None,
) -> str:
    """Build a complete, stable timeout diagnostic for the terminal."""
    lines = [f'timed out waiting for {len(missing)} required IMU topic(s):']
    for topic, type_name in missing:
        graph_types = ', '.join(discovered.get(topic, ())) or '<not in graph>'
        published_types = ', '.join((publisher_types or {}).get(topic, ()))
        published_types = published_types or '<no publisher>'
        lines.append(
            f'  - {topic} [{type_name}]; graph types: {graph_types}; '
            f'publisher types: {published_types}'
        )
    return '\n'.join(lines)


class TopicReadinessNode(Node):
    """Poll graph metadata only and terminate when all requirements are ready."""

    def __init__(self) -> None:
        """Load launch parameters and begin bounded graph polling."""
        super().__init__('imu_topic_readiness')
        self.declare_parameter(
            'expected_topic_names', Parameter.Type.STRING_ARRAY
        )
        self.declare_parameter(
            'expected_topic_types', Parameter.Type.STRING_ARRAY
        )
        self.declare_parameter('timeout_sec', 10.0)

        names = self.get_parameter('expected_topic_names').value
        types = self.get_parameter('expected_topic_types').value
        self._expected = normalize_expectations(names, types)

        timeout_sec = float(self.get_parameter('timeout_sec').value)
        if not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
            raise ValueError('timeout_sec must be a finite number greater than zero')

        self._deadline = time.monotonic() + timeout_sec
        self.exit_code = 1
        self._finished = False
        self._timer = self.create_timer(_POLL_INTERVAL_SEC, self._poll_graph)

    def _finish(self, exit_code: int) -> None:
        if self._finished:
            return
        self._finished = True
        self.exit_code = exit_code
        self._timer.cancel()

    @property
    def finished(self) -> bool:
        """Report whether polling reached success or the configured timeout."""
        return self._finished

    def _poll_graph(self) -> None:
        discovered = dict(self.get_topic_names_and_types())
        publisher_types = {}
        for topic, expected_type in self._expected:
            if expected_type not in discovered.get(topic, ()):
                publisher_types[topic] = ()
                continue
            publisher_types[topic] = tuple(
                sorted(
                    {
                        endpoint.topic_type
                        for endpoint in self.get_publishers_info_by_topic(topic)
                    }
                )
            )
        missing = find_missing_topics(self._expected, publisher_types)
        if not missing:
            self.get_logger().info(
                f'all {len(self._expected)} required IMU topic(s) are ready'
            )
            self._finish(0)
            return

        if time.monotonic() >= self._deadline:
            self.get_logger().error(
                format_missing_topics(missing, discovered, publisher_types)
            )
            self._finish(2)


def main(args=None) -> int:
    """Run the readiness gate and expose success/failure as a process code."""
    if rclpy is None:
        print(
            'imu_topic_readiness: ROS 2 Python packages are unavailable',
            file=sys.stderr,
        )
        return 2

    rclpy.init(args=args)
    node = None
    exit_code = 2
    try:
        node = TopicReadinessNode()
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=_POLL_INTERVAL_SEC)
        exit_code = node.exit_code
    except KeyboardInterrupt:
        exit_code = 130
    except ExternalShutdownException:
        exit_code = node.exit_code if node is not None and node.finished else 130
    except (TypeError, ValueError) as exc:
        print(f'imu_topic_readiness: invalid parameters: {exc}', file=sys.stderr)
        exit_code = 2
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.try_shutdown()
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
