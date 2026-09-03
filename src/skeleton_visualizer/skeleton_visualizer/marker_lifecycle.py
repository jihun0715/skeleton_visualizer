"""Track RViz marker identities and explicitly delete disappeared markers."""

from __future__ import annotations

from typing import Iterable, Set, Tuple

from builtin_interfaces.msg import Time as TimeMessage
from visualization_msgs.msg import Marker, MarkerArray

from .marker_builder import marker_key


MarkerKey = Tuple[str, int]


class MarkerLifecycle:
    """Generate DELETE actions for markers absent from the new frame."""

    def __init__(self, frame_id: str) -> None:
        """Initialize marker identity tracking for one target frame."""
        self._frame_id = frame_id
        self._previous: Set[MarkerKey] = set()
        self._prepend_delete_all = True

    def apply(self, current: Iterable[Marker], stamp: TimeMessage) -> MarkerArray:
        """Return DELETEALL/DELETE markers followed by current ADD markers."""
        additions = list(current)
        current_keys = {marker_key(marker) for marker in additions}
        output = MarkerArray()
        if self._prepend_delete_all:
            output.markers.append(self._delete_all(stamp))
            self._prepend_delete_all = False
        else:
            for namespace, marker_id in sorted(self._previous - current_keys):
                deletion = Marker()
                deletion.header.frame_id = self._frame_id
                deletion.header.stamp = stamp
                deletion.ns = namespace
                deletion.id = marker_id
                deletion.action = Marker.DELETE
                deletion.pose.orientation.w = 1.0
                output.markers.append(deletion)
        output.markers.extend(additions)
        self._previous = current_keys
        return output

    def request_reset(self) -> None:
        """Clear identities and prepend DELETEALL to the next published frame."""
        self._previous.clear()
        self._prepend_delete_all = True

    def reset_message(self, stamp: TimeMessage) -> MarkerArray:
        """Immediately clear RViz and reset lifecycle tracking."""
        self._previous.clear()
        self._prepend_delete_all = False
        return MarkerArray(markers=[self._delete_all(stamp)])

    def _delete_all(self, stamp: TimeMessage) -> Marker:
        marker = Marker()
        marker.header.frame_id = self._frame_id
        marker.header.stamp = stamp
        marker.action = Marker.DELETEALL
        marker.pose.orientation.w = 1.0
        return marker


__all__ = ['MarkerLifecycle']
