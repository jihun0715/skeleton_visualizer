"""Immutable configuration models for the IMU visualizer."""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Tuple


class RuntimeMode(str, Enum):
    """Supported data-source modes."""

    LIVE = 'live'
    BAG = 'bag'


@dataclass(frozen=True)
class PlotConfig:
    """Enabled state for each supported dashboard plot tab."""

    orientation: bool
    angular_velocity: bool
    linear_acceleration: bool
    magnetic_field: bool
    battery_voltage: bool

    @property
    def enabled_keys(self) -> Tuple[str, ...]:
        """Return enabled plot keys in the stable display order."""
        return tuple(
            key
            for key in (
                'orientation',
                'angular_velocity',
                'linear_acceleration',
                'magnetic_field',
                'battery_voltage',
            )
            if getattr(self, key)
        )


@dataclass(frozen=True)
class RenderConfig:
    """Visible-tab refresh, history, and plot downsampling settings."""

    refresh_interval_ms: int
    history_seconds: float
    downsampling_factor: int


@dataclass(frozen=True)
class ImuProfileConfig:
    """Validated IMU selection and plot profile."""

    schema_version: int
    profile_name: str
    imu_indices: Tuple[int, ...]
    topic_prefix: str
    plots: PlotConfig
    render: RenderConfig

    def topic_base(self, index: int) -> str:
        """Expand the validated topic template for one configured IMU."""
        return self.topic_prefix.replace('{index}', str(index))


@dataclass(frozen=True)
class BagConfig:
    """Optional managed rosbag playback settings."""

    play_from_launch: bool
    path: Optional[Path]
    rate: float
    loop: bool
    start_paused: bool
    delay_sec: float


@dataclass(frozen=True)
class RuntimeConfig:
    """Validated live or bag runtime settings."""

    schema_version: int
    mode: RuntimeMode
    use_sim_time: bool
    topic_wait_timeout_sec: float
    bag: Optional[BagConfig]
