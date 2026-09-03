"""Immutable configuration models for the skeleton visualizer."""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Tuple


class InputPositionUnit(str, Enum):
    """Position units supported at the mocap input boundary."""

    MILLIMETER = 'millimeter'
    CENTIMETER = 'centimeter'
    METER = 'meter'

    @property
    def scale_to_meter(self) -> float:
        """Return the factor which converts this unit to meters."""
        return {
            InputPositionUnit.MILLIMETER: 0.001,
            InputPositionUnit.CENTIMETER: 0.01,
            InputPositionUnit.METER: 1.0,
        }[self]


class SourceRole(str, Enum):
    """Semantic display roles accepted by graph profiles."""

    JOINT = 'joint'
    SEGMENT = 'segment'
    LANDMARK = 'landmark'
    HELPER = 'helper'


class ZeroStampPolicy(str, Enum):
    """How an input with a zero ROS timestamp is handled."""

    RECEIVE_TIME_WITH_WARNING = 'receive_time_with_warning'
    DROP = 'drop'


class Reliability(str, Enum):
    """Supported ROS 2 reliability policies."""

    BEST_EFFORT = 'best_effort'
    RELIABLE = 'reliable'


class Durability(str, Enum):
    """Supported ROS 2 durability policies."""

    VOLATILE = 'volatile'
    TRANSIENT_LOCAL = 'transient_local'


class History(str, Enum):
    """Supported ROS 2 history policies."""

    KEEP_LAST = 'keep_last'
    KEEP_ALL = 'keep_all'


class RuntimeMode(str, Enum):
    """Visualizer input modes."""

    LIVE = 'live'
    BAG = 'bag'


class StaticTransformProvider(str, Enum):
    """Owner of the configured static frame edge."""

    LAUNCHER = 'launcher'
    BAG = 'bag'
    EXTERNAL = 'external'
    NONE = 'none'


@dataclass(frozen=True)
class FrameConfig:
    """Frame transformation rules for a graph profile."""

    target_frame: str
    input_frame_override: Optional[str]
    use_tf_transform: bool
    transform_timeout_sec: float


@dataclass(frozen=True)
class RenderConfig:
    """Marker rendering and freshness settings."""

    publish_rate_hz: float
    stale_timeout_sec: float
    max_endpoint_skew_sec: float
    zero_stamp_policy: ZeroStampPolicy
    show_nodes: bool
    show_bones: bool
    show_labels: bool
    show_axes: bool
    node_diameter_m: float
    bone_width_m: float
    marker_lifetime_sec: float


@dataclass(frozen=True)
class QosConfig:
    """Input subscription QoS settings."""

    reliability: Reliability
    durability: Durability
    history: History
    depth: int


@dataclass(frozen=True)
class SourceConfig:
    """One configured mocap pose source."""

    id: str
    topic: str
    label: str
    role: SourceRole
    enabled: bool


@dataclass(frozen=True)
class GraphConfig:
    """Validated skeleton graph and rendering configuration."""

    schema_version: int
    profile_name: str
    input_position_unit: InputPositionUnit
    frames: FrameConfig
    render: RenderConfig
    qos: QosConfig
    sources: Tuple[SourceConfig, ...]
    edges: Tuple[Tuple[str, str], ...]

    @property
    def position_scale(self) -> float:
        """Return the configured input-position-to-meter factor."""
        return self.input_position_unit.scale_to_meter

    @property
    def active_sources(self) -> Tuple[SourceConfig, ...]:
        """Return enabled sources while preserving configured marker order."""
        return tuple(source for source in self.sources if source.enabled)


@dataclass(frozen=True)
class BagConfig:
    """rosbag playback settings."""

    play_from_launch: bool
    path: Optional[Path]
    rate: float
    loop: bool
    start_paused: bool


@dataclass(frozen=True)
class StaticTransformConfig:
    """Static transform provider and optional launcher transform values."""

    provider: StaticTransformProvider
    parent_frame: Optional[str]
    child_frame: Optional[str]
    translation_m: Optional[Tuple[float, float, float]]
    rotation_rpy_rad: Optional[Tuple[float, float, float]]


@dataclass(frozen=True)
class RuntimeConfig:
    """Validated live/bag runtime configuration."""

    schema_version: int
    mode: RuntimeMode
    use_sim_time: bool
    clock_start_timeout_sec: float
    bag: Optional[BagConfig]
    static_transform: StaticTransformConfig
