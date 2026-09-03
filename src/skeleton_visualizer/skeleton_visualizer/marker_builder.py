"""Build deterministic RViz markers from resolved poses."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

from builtin_interfaces.msg import Duration as DurationMessage
from builtin_interfaces.msg import Time as TimeMessage
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker

from .frame_transformer import ResolvedPose, _rotate_vector
from .models import GraphConfig


ColorTuple = Tuple[float, float, float, float]

ROLE_COLORS: Dict[str, ColorTuple] = {
    'joint': (0.98, 0.45, 0.12, 1.0),
    'segment': (0.20, 0.70, 1.00, 1.0),
    'landmark': (0.35, 0.90, 0.40, 1.0),
    'helper': (0.65, 0.65, 0.65, 1.0),
}
AXIS_COLORS: Tuple[ColorTuple, ...] = (
    (1.0, 0.1, 0.1, 1.0),
    (0.1, 1.0, 0.1, 1.0),
    (0.1, 0.3, 1.0, 1.0),
)
AXIS_DIRECTIONS = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _point(values: Sequence[float]) -> Point:
    result = Point()
    result.x, result.y, result.z = (float(values[0]), float(values[1]), float(values[2]))
    return result


def _color(values: ColorTuple) -> ColorRGBA:
    result = ColorRGBA()
    result.r, result.g, result.b, result.a = values
    return result


def _duration(seconds: float) -> DurationMessage:
    total_nanoseconds = int(round(seconds * 1.0e9))
    return DurationMessage(
        sec=total_nanoseconds // 1_000_000_000,
        nanosec=total_nanoseconds % 1_000_000_000,
    )


class MarkerBuilder:
    """Create markers using stable namespaces and source-order identifiers."""

    def __init__(self, graph: GraphConfig) -> None:
        """Precompute stable marker identifiers from configured source order."""
        self._graph = graph
        self._source_index = {source.id: index for index, source in enumerate(graph.sources)}

    def _base_marker(
        self,
        namespace: str,
        marker_id: int,
        marker_type: int,
        stamp: TimeMessage,
    ) -> Marker:
        marker = Marker()
        marker.header.frame_id = self._graph.frames.target_frame
        marker.header.stamp = stamp
        marker.ns = namespace
        marker.id = marker_id
        marker.type = marker_type
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.lifetime = _duration(self._graph.render.marker_lifetime_sec)
        return marker

    def build(self, poses: Iterable[ResolvedPose], stamp: TimeMessage) -> List[Marker]:
        """Build the currently visible marker set."""
        pose_by_id = {pose.source_id: pose for pose in poses}
        markers: List[Marker] = []
        profile = self._graph.profile_name

        if self._graph.render.show_nodes and pose_by_id:
            nodes = self._base_marker(f'{profile}/nodes', 0, Marker.SPHERE_LIST, stamp)
            diameter = self._graph.render.node_diameter_m
            nodes.scale.x = diameter
            nodes.scale.y = diameter
            nodes.scale.z = diameter
            # RViz uses the marker-level alpha even when per-point RGB colors
            # are supplied for list markers.
            nodes.color = _color((1.0, 1.0, 1.0, 1.0))
            for source in self._graph.sources:
                pose = pose_by_id.get(source.id)
                if pose is None:
                    continue
                nodes.points.append(_point(pose.position_m))
                nodes.colors.append(_color(ROLE_COLORS[source.role]))
            if nodes.points:
                markers.append(nodes)

        if self._graph.render.show_bones:
            bones = self._base_marker(f'{profile}/bones', 0, Marker.LINE_LIST, stamp)
            bones.scale.x = self._graph.render.bone_width_m
            bones.color = _color((0.94, 0.94, 0.94, 1.0))
            max_skew_ns = int(self._graph.render.max_endpoint_skew_sec * 1.0e9)
            for parent_id, child_id in self._graph.edges:
                parent = pose_by_id.get(parent_id)
                child = pose_by_id.get(child_id)
                if parent is None or child is None:
                    continue
                if abs(parent.effective_stamp_ns - child.effective_stamp_ns) > max_skew_ns:
                    continue
                bones.points.extend((_point(parent.position_m), _point(child.position_m)))
            if bones.points:
                markers.append(bones)

        if self._graph.render.show_labels:
            markers.extend(self._build_labels(pose_by_id, stamp))
        if self._graph.render.show_axes:
            markers.extend(self._build_axes(pose_by_id, stamp))
        return markers

    def _build_labels(self, poses: Dict[str, ResolvedPose], stamp: TimeMessage) -> List[Marker]:
        labels: List[Marker] = []
        profile = self._graph.profile_name
        for source in self._graph.sources:
            pose = poses.get(source.id)
            if pose is None:
                continue
            marker = self._base_marker(
                f'{profile}/labels',
                self._source_index[source.id] + 1,
                Marker.TEXT_VIEW_FACING,
                stamp,
            )
            marker.text = source.label
            marker.pose.position = _point(
                (
                    pose.position_m[0],
                    pose.position_m[1],
                    pose.position_m[2] + self._graph.render.node_diameter_m,
                )
            )
            marker.scale.z = max(0.03, self._graph.render.node_diameter_m)
            marker.color = _color((1.0, 1.0, 1.0, 0.92))
            labels.append(marker)
        return labels

    def _build_axes(self, poses: Dict[str, ResolvedPose], stamp: TimeMessage) -> List[Marker]:
        axes: List[Marker] = []
        profile = self._graph.profile_name
        axis_length = max(0.08, 2.5 * self._graph.render.node_diameter_m)
        for source in self._graph.sources:
            pose = poses.get(source.id)
            if pose is None or pose.orientation_xyzw is None:
                continue
            source_index = self._source_index[source.id]
            for axis_index, (direction, color) in enumerate(zip(AXIS_DIRECTIONS, AXIS_COLORS)):
                marker = self._base_marker(
                    f'{profile}/axes',
                    1000 + source_index * 3 + axis_index,
                    Marker.ARROW,
                    stamp,
                )
                rotated = _rotate_vector(pose.orientation_xyzw, direction)
                endpoint = tuple(
                    pose.position_m[index] + rotated[index] * axis_length
                    for index in range(3)
                )
                marker.points.extend((_point(pose.position_m), _point(endpoint)))
                marker.scale.x = 0.006
                marker.scale.y = 0.012
                marker.scale.z = 0.018
                marker.color = _color(color)
                axes.append(marker)
        return axes


def marker_key(marker: Marker) -> Tuple[str, int]:
    """Return the stable identity RViz uses to replace a marker."""
    return marker.ns, marker.id


__all__ = ['MarkerBuilder', 'marker_key']
