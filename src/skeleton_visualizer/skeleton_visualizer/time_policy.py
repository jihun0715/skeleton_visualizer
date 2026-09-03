"""Pure live/bag clock and staleness policy."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Union

from .models import RuntimeMode
from .pose_cache import CachedPose


NANOSECONDS_PER_SECOND = 1_000_000_000


class ClockEvent(str, Enum):
    """Events relevant to replay lifecycle."""

    NONE = 'none'
    FIRST = 'first'
    BACKWARD = 'backward'


@dataclass(frozen=True)
class ClockObservation:
    """Result of consuming one `/clock` sample."""

    event: ClockEvent
    clock_ns: int
    epoch: int


class TimePolicy:
    """Separate live monotonic age from bag ROS-time age."""

    def __init__(
        self,
        mode: Union[RuntimeMode, str],
        stale_timeout_sec: float,
        clock_start_timeout_sec: float = 5.0,
    ) -> None:
        """Create a clock policy with validated positive timeout windows."""
        try:
            self.mode = mode if isinstance(mode, RuntimeMode) else RuntimeMode(mode)
        except ValueError as exc:
            raise ValueError(f'unsupported runtime mode: {mode}') from exc
        if stale_timeout_sec <= 0.0:
            raise ValueError('stale_timeout_sec must be greater than zero')
        if clock_start_timeout_sec <= 0.0:
            raise ValueError('clock_start_timeout_sec must be greater than zero')
        self.stale_timeout_ns = int(stale_timeout_sec * NANOSECONDS_PER_SECOND)
        self.clock_start_timeout_ns = int(
            clock_start_timeout_sec * NANOSECONDS_PER_SECOND
        )
        self._last_clock_ns: Optional[int] = None
        self._epoch = 0

    @property
    def epoch(self) -> int:
        """Return the current time epoch."""
        return self._epoch

    @property
    def clock_started(self) -> bool:
        """Return whether a bag `/clock` sample has been observed."""
        return self.mode is RuntimeMode.LIVE or self._last_clock_ns is not None

    @property
    def can_render(self) -> bool:
        """Return whether rendering may proceed in the selected mode."""
        return self.clock_started

    def observe_clock(self, clock_ns: int) -> ClockObservation:
        """Consume a bag clock value and detect first activation or rewind."""
        if self.mode is not RuntimeMode.BAG:
            raise RuntimeError('observe_clock is only valid in bag mode')
        if clock_ns < 0:
            raise ValueError('clock_ns must not be negative')
        if self._last_clock_ns is None:
            self._epoch += 1
            event = ClockEvent.FIRST
        elif clock_ns < self._last_clock_ns:
            self._epoch += 1
            event = ClockEvent.BACKWARD
        else:
            event = ClockEvent.NONE
        self._last_clock_ns = clock_ns
        return ClockObservation(event=event, clock_ns=clock_ns, epoch=self._epoch)

    def clock_wait_timed_out(self, start_steady_ns: int, now_steady_ns: int) -> bool:
        """Check the first-clock deadline using a monotonic time source."""
        if start_steady_ns < 0 or now_steady_ns < 0:
            raise ValueError('steady timestamps must not be negative')
        if self.mode is RuntimeMode.LIVE or self.clock_started:
            return False
        return now_steady_ns - start_steady_ns >= self.clock_start_timeout_ns

    def is_stale(
        self,
        sample: CachedPose,
        *,
        now_steady_ns: int,
        now_ros_ns: Optional[int],
    ) -> bool:
        """Return whether a cached pose is outside the active freshness window."""
        if sample.epoch != self._epoch:
            return True
        if self.mode is RuntimeMode.LIVE:
            age_ns = now_steady_ns - sample.receive_steady_ns
        else:
            if not self.clock_started or now_ros_ns is None or sample.receive_ros_ns is None:
                return True
            age_ns = now_ros_ns - sample.receive_ros_ns
        if age_ns < 0:
            return True
        return age_ns > self.stale_timeout_ns
