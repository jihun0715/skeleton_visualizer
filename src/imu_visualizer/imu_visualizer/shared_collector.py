"""Shared raw-topic subscriptions for all configured IMU plot curves.

The collector deliberately receives ROS message classes and QoS construction
as dependencies. That keeps its topic/field mapping testable without a ROS 2
installation while ensuring one subscription fans a source message out to all
of its plotted fields.
"""

from dataclasses import dataclass
import math
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Tuple

from .models import ImuProfileConfig


@dataclass(frozen=True)
class FieldBinding:
    """Map one nested message attribute to its stable rqt curve name."""

    curve_name: str
    attribute_path: Tuple[str, ...]


@dataclass(frozen=True)
class SourceBinding:
    """Describe one raw ROS topic and every enabled field read from it."""

    imu_index: int
    topic: str
    type_name: str
    fields: Tuple[FieldBinding, ...]


class SampleBuffer(Protocol):
    """Minimal buffer interface used by subscription callbacks."""

    def append(
        self,
        source_topic: str,
        timestamp: float,
        values: Mapping[str, float],
    ) -> bool:
        """Append one source message's extracted values."""


_SOURCE_TYPE_NAMES = {
    'data': 'sensor_msgs/msg/Imu',
    'mag': 'sensor_msgs/msg/MagneticField',
    'battery': 'sensor_msgs/msg/BatteryState',
}

_FIELD_DEFINITIONS = (
    (
        'orientation',
        'data',
        (
            ('orientation/x', ('orientation', 'x')),
            ('orientation/y', ('orientation', 'y')),
            ('orientation/z', ('orientation', 'z')),
            ('orientation/w', ('orientation', 'w')),
        ),
    ),
    (
        'angular_velocity',
        'data',
        (
            ('angular_velocity/x', ('angular_velocity', 'x')),
            ('angular_velocity/y', ('angular_velocity', 'y')),
            ('angular_velocity/z', ('angular_velocity', 'z')),
        ),
    ),
    (
        'linear_acceleration',
        'data',
        (
            ('linear_acceleration/x', ('linear_acceleration', 'x')),
            ('linear_acceleration/y', ('linear_acceleration', 'y')),
            ('linear_acceleration/z', ('linear_acceleration', 'z')),
        ),
    ),
    (
        'magnetic_field',
        'mag',
        (
            ('magnetic_field/x', ('magnetic_field', 'x')),
            ('magnetic_field/y', ('magnetic_field', 'y')),
            ('magnetic_field/z', ('magnetic_field', 'z')),
        ),
    ),
    (
        'battery_voltage',
        'battery',
        (('voltage', ('voltage',)),),
    ),
)


def build_source_bindings(
    profile: ImuProfileConfig,
) -> Tuple[SourceBinding, ...]:
    """Build one source entry per configured IMU and required suffix."""
    fields_by_suffix: dict[str, list[FieldBinding]] = {}
    for plot_key, suffix, fields in _FIELD_DEFINITIONS:
        if not getattr(profile.plots, plot_key):
            continue
        suffix_fields = fields_by_suffix.setdefault(suffix, [])
        for curve_suffix, attribute_path in fields:
            suffix_fields.append(
                FieldBinding(
                    curve_name=curve_suffix,
                    attribute_path=attribute_path,
                )
            )

    # This intentional order matches required_topics() and launch readiness.
    suffixes = tuple(
        suffix
        for suffix in ('data', 'mag', 'battery')
        if suffix in fields_by_suffix
    )
    return tuple(
        SourceBinding(
            imu_index=index,
            topic=f'{profile.topic_base(index)}/{suffix}',
            type_name=_SOURCE_TYPE_NAMES[suffix],
            fields=tuple(
                FieldBinding(
                    curve_name=(
                        f'{profile.topic_base(index)}/{suffix}/'
                        f'{field.curve_name}'
                    ),
                    attribute_path=field.attribute_path,
                )
                for field in fields_by_suffix[suffix]
            ),
        )
        for index in profile.imu_indices
        for suffix in suffixes
    )


class SharedTopicCollector:
    """Subscribe once per raw source and fan messages out into curve buffers."""

    def __init__(
        self,
        node: Any,
        profile: ImuProfileConfig,
        buffer: SampleBuffer,
        message_types_by_type_name: Mapping[str, Any],
        qos_factory: Callable[[str], Any],
        receipt_time: Callable[[], float],
        warn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._node = node
        self._buffer = buffer
        self._receipt_time = receipt_time
        self._warn = warn
        self._bindings = build_source_bindings(profile)
        self._subscriptions: list[Any] = []
        self._closed = False

        missing_types = sorted(
            {
                binding.type_name
                for binding in self._bindings
                if binding.type_name not in message_types_by_type_name
            }
        )
        if missing_types:
            rendered = ', '.join(missing_types)
            raise ValueError(f'missing injected message type(s): {rendered}')

        try:
            for binding in self._bindings:
                subscription = node.create_subscription(
                    message_types_by_type_name[binding.type_name],
                    binding.topic,
                    self._make_callback(binding),
                    qos_factory(binding.topic),
                )
                self._subscriptions.append(subscription)
        except Exception:
            self.close()
            raise

    @property
    def subscription_count(self) -> int:
        """Return the number of currently owned raw-topic subscriptions."""
        return len(self._subscriptions)

    def source_topics_for_indices(
        self,
        indices: Iterable[int],
    ) -> Tuple[str, ...]:
        """Return configured source topics for selected IMUs in stable order."""
        selected = set(indices)
        return tuple(
            binding.topic
            for binding in self._bindings
            if binding.imu_index in selected
        )

    def close(self) -> None:
        """Destroy all owned subscriptions; repeated calls are harmless."""
        if self._closed:
            return
        self._closed = True
        subscriptions, self._subscriptions = self._subscriptions, []
        for subscription in subscriptions:
            self._node.destroy_subscription(subscription)

    def _make_callback(
        self,
        binding: SourceBinding,
    ) -> Callable[[Any], None]:
        def receive(message: Any) -> None:
            try:
                timestamp = _message_timestamp(message, self._receipt_time)
                values = {
                    field.curve_name: _nested_float(
                        message,
                        field.attribute_path,
                    )
                    for field in binding.fields
                }
                self._buffer.append(binding.topic, timestamp, values)
            except (AttributeError, TypeError, ValueError, OverflowError) as exc:
                if self._warn is not None:
                    self._warn(
                        f'dropped invalid message on {binding.topic}: {exc}'
                    )

        return receive


def _message_timestamp(
    message: Any,
    receipt_time: Callable[[], float],
) -> float:
    """Read a nonzero ROS header stamp, otherwise use receipt time."""
    try:
        stamp = message.header.stamp
        seconds = int(stamp.sec)
        nanoseconds = int(stamp.nanosec)
    except (AttributeError, TypeError, ValueError, OverflowError):
        timestamp = float(receipt_time())
    else:
        if seconds != 0 or nanoseconds != 0:
            timestamp = seconds + nanoseconds * 1e-9
        else:
            timestamp = float(receipt_time())

    if not math.isfinite(timestamp):
        raise ValueError('message timestamp must be finite')
    return timestamp


def _nested_float(message: Any, path: Tuple[str, ...]) -> float:
    """Resolve a nested attribute path and return a finite float."""
    value = message
    for attribute in path:
        value = getattr(value, attribute)
    converted = float(value)
    if not math.isfinite(converted):
        rendered_path = '.'.join(path)
        raise ValueError(f'{rendered_path} must be finite')
    return converted
