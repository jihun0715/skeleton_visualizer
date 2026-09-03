"""Latest-value pose cache independent of ROS runtime imports."""

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional


@dataclass(frozen=True)
class CachedPose:
    """One raw pose and the local times at which it was received."""

    message: Any
    receive_steady_ns: int
    receive_ros_ns: Optional[int]
    epoch: int


class PoseCache:
    """Hold at most one raw message per configured source."""

    def __init__(self) -> None:
        """Initialize an empty cache in epoch zero."""
        self._samples: Dict[str, CachedPose] = {}
        self._epoch = 0

    @property
    def epoch(self) -> int:
        """Return the current replay epoch."""
        return self._epoch

    def update(
        self,
        source_id: str,
        message: Any,
        receive_steady_ns: int,
        receive_ros_ns: Optional[int],
        *,
        epoch: Optional[int] = None,
    ) -> bool:
        """Store a sample, rejecting callbacks belonging to an older epoch."""
        if not source_id:
            raise ValueError('source_id must not be empty')
        if receive_steady_ns < 0:
            raise ValueError('receive_steady_ns must not be negative')
        if receive_ros_ns is not None and receive_ros_ns < 0:
            raise ValueError('receive_ros_ns must not be negative')
        callback_epoch = self._epoch if epoch is None else epoch
        if callback_epoch != self._epoch:
            return False
        self._samples[source_id] = CachedPose(
            message=message,
            receive_steady_ns=receive_steady_ns,
            receive_ros_ns=receive_ros_ns,
            epoch=self._epoch,
        )
        return True

    def snapshot(self) -> Mapping[str, CachedPose]:
        """Return a shallow point-in-time copy of all latest samples."""
        return dict(self._samples)

    def clear(self) -> None:
        """Clear samples without changing the epoch."""
        self._samples.clear()

    def begin_epoch(self, epoch: Optional[int] = None) -> int:
        """Clear samples and enter a strictly newer replay epoch."""
        next_epoch = self._epoch + 1 if epoch is None else epoch
        if next_epoch <= self._epoch:
            raise ValueError('new epoch must be greater than the current epoch')
        self._epoch = next_epoch
        self._samples.clear()
        return self._epoch

    def __len__(self) -> int:
        """Return the number of sources currently cached."""
        return len(self._samples)
