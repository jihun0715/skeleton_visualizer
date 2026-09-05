"""Build deterministic topic requirements and rqt_plot commands."""

from dataclasses import dataclass
from typing import Tuple

from .models import ImuProfileConfig


@dataclass(frozen=True)
class TopicRequirement:
    """One ROS topic and the exact message type readiness must observe."""

    topic: str
    type_name: str


@dataclass(frozen=True)
class PlotSpec:
    """One independently launched rqt_plot process."""

    key: str
    node_name: str
    curves: Tuple[str, ...]

    @property
    def command(self) -> Tuple[str, ...]:
        """Return argv without shell interpretation."""
        return ('rqt_plot', '--empty', *self.curves)


_TOPIC_TYPES = (
    ('data', 'sensor_msgs/msg/Imu'),
    ('mag', 'sensor_msgs/msg/MagneticField'),
    ('battery', 'sensor_msgs/msg/BatteryState'),
)

_PLOT_DEFINITIONS = (
    (
        'orientation',
        'imu_plot_orientation',
        'data',
        ('orientation/x', 'orientation/y', 'orientation/z', 'orientation/w'),
    ),
    (
        'angular_velocity',
        'imu_plot_angular_velocity',
        'data',
        ('angular_velocity/x', 'angular_velocity/y', 'angular_velocity/z'),
    ),
    (
        'linear_acceleration',
        'imu_plot_linear_acceleration',
        'data',
        (
            'linear_acceleration/x',
            'linear_acceleration/y',
            'linear_acceleration/z',
        ),
    ),
    (
        'magnetic_field',
        'imu_plot_magnetic_field',
        'mag',
        ('magnetic_field/x', 'magnetic_field/y', 'magnetic_field/z'),
    ),
    (
        'battery_voltage',
        'imu_plot_battery_voltage',
        'battery',
        ('voltage',),
    ),
)


def required_topics(profile: ImuProfileConfig) -> Tuple[TopicRequirement, ...]:
    """Return the unique source topics needed by the enabled plot groups."""
    needed_suffixes = []
    if (
        profile.plots.orientation
        or profile.plots.angular_velocity
        or profile.plots.linear_acceleration
    ):
        needed_suffixes.append('data')
    if profile.plots.magnetic_field:
        needed_suffixes.append('mag')
    if profile.plots.battery_voltage:
        needed_suffixes.append('battery')

    types_by_suffix = dict(_TOPIC_TYPES)
    return tuple(
        TopicRequirement(
            topic=f'{profile.topic_base(index)}/{suffix}',
            type_name=types_by_suffix[suffix],
        )
        for index in profile.imu_indices
        for suffix in needed_suffixes
    )


def build_rqt_plot_command(spec: PlotSpec) -> Tuple[str, ...]:
    """Return the command for a plot spec as a convenience for launch code."""
    return spec.command


def build_plot_specs(profile: ImuProfileConfig) -> Tuple[PlotSpec, ...]:
    """Build one stable plot specification for each enabled group."""
    specs = []
    for key, node_name, suffix, fields in _PLOT_DEFINITIONS:
        if not getattr(profile.plots, key):
            continue
        curves = tuple(
            f'{profile.topic_base(index)}/{suffix}/{field}'
            for index in profile.imu_indices
            for field in fields
        )
        specs.append(
            PlotSpec(key=key, node_name=node_name, curves=curves)
        )
    return tuple(specs)
