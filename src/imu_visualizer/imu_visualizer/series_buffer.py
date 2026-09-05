"""Thread-safe, time-bounded storage for IMU plot samples.

This module deliberately has no ROS or Qt dependencies so callbacks and GUI
code can share one small, independently testable data store.
"""

from collections import deque
import math
from threading import RLock
from typing import Deque, Dict, Iterable, Mapping, Optional, Tuple


Sample = Tuple[float, float]
CurveSnapshot = Dict[str, Tuple[Sample, ...]]
OriginSnapshot = Tuple[Optional[float], CurveSnapshot]


class TimeSeriesRingBuffer:
    """Store curve samples from whole source messages within a time window.

    Timestamps are tracked independently for every source topic. If a source
    timestamp moves backwards, the event is treated as a replay/clock epoch
    change: every curve and every source watermark is cleared atomically before
    the new message is appended.
    """

    def __init__(self, history_seconds: float = 30.0) -> None:
        history_seconds = float(history_seconds)
        if not math.isfinite(history_seconds) or history_seconds <= 0.0:
            raise ValueError('history_seconds must be a finite positive number')

        self._history_seconds = history_seconds
        self._curves: Dict[str, Deque[Sample]] = {}
        self._last_timestamp_by_source: Dict[str, float] = {}
        self._latest_timestamp: Optional[float] = None
        self._origin_timestamp: Optional[float] = None
        self._lock = RLock()

    @property
    def history_seconds(self) -> float:
        """Return the configured retention window in seconds."""
        return self._history_seconds

    def append(
        self,
        source_topic: str,
        timestamp: float,
        values: Mapping[str, float],
    ) -> bool:
        """Append all curve values extracted from one source message.

        Returns ``True`` when this message detected a timestamp rollback and
        began a new epoch. Mapping iteration order is retained when new curve
        buffers are created.
        """
        if not isinstance(source_topic, str) or not source_topic:
            raise ValueError('source_topic must be a non-empty string')

        timestamp = float(timestamp)
        if not math.isfinite(timestamp):
            raise ValueError('timestamp must be finite')

        converted_values = []
        for curve_key, value in values.items():
            if not isinstance(curve_key, str) or not curve_key:
                raise ValueError('curve keys must be non-empty strings')
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError('curve values must be finite')
            converted_values.append((curve_key, numeric_value))

        with self._lock:
            previous_timestamp = self._last_timestamp_by_source.get(source_topic)
            rolled_back = (
                previous_timestamp is not None
                and timestamp < previous_timestamp
            )
            if rolled_back:
                self._clear_all_unlocked()

            self._last_timestamp_by_source[source_topic] = timestamp
            if self._origin_timestamp is None:
                self._origin_timestamp = timestamp
            if self._latest_timestamp is None:
                self._latest_timestamp = timestamp
            else:
                self._latest_timestamp = max(self._latest_timestamp, timestamp)

            for curve_key, value in converted_values:
                samples = self._curves.setdefault(curve_key, deque())
                samples.append((timestamp, value))

            self._trim_curves_unlocked(
                curve_key for curve_key, _value in converted_values
            )
            return rolled_back

    def snapshot(
        self,
        curve_keys: Optional[Iterable[str]] = None,
    ) -> CurveSnapshot:
        """Copy selected curves without sorting keys or samples.

        When keys are supplied, their iteration order is preserved and missing
        keys are returned as empty tuples. With no keys, curve creation order is
        preserved by the returned dictionary.
        """
        with self._lock:
            if curve_keys is None:
                keys = tuple(self._curves)
            else:
                keys = tuple(curve_keys)
            self._trim_curves_unlocked(keys)
            return {
                curve_key: tuple(self._curves.get(curve_key, ()))
                for curve_key in keys
            }

    def snapshot_with_origin(
        self,
        curve_keys: Optional[Iterable[str]] = None,
    ) -> OriginSnapshot:
        """Atomically copy samples together with their current epoch origin."""
        with self._lock:
            if curve_keys is None:
                keys = tuple(self._curves)
            else:
                keys = tuple(curve_keys)
            self._trim_curves_unlocked(keys)
            curves = {
                curve_key: tuple(self._curves.get(curve_key, ()))
                for curve_key in keys
            }
            return self._origin_timestamp, curves

    def clear(self, curve_keys: Optional[Iterable[str]] = None) -> None:
        """Remove selected curves, or reset all state when no keys are given."""
        with self._lock:
            if curve_keys is None:
                self._clear_all_unlocked()
                return
            for curve_key in curve_keys:
                self._curves.pop(curve_key, None)

    def _trim_curves_unlocked(self, curve_keys: Iterable[str]) -> None:
        if self._latest_timestamp is None:
            return

        cutoff = self._latest_timestamp - self._history_seconds
        empty_keys = []
        for curve_key in curve_keys:
            samples = self._curves.get(curve_key)
            if samples is None:
                continue
            while samples and samples[0][0] < cutoff:
                samples.popleft()
            if not samples:
                empty_keys.append(curve_key)

        for curve_key in empty_keys:
            self._curves.pop(curve_key, None)

    def _clear_all_unlocked(self) -> None:
        self._curves.clear()
        self._last_timestamp_by_source.clear()
        self._latest_timestamp = None
        self._origin_timestamp = None
