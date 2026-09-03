"""ROS-message unit tests for RViz marker construction and lifecycle."""

import importlib.util
import unittest

if importlib.util.find_spec('visualization_msgs') is None:
    raise unittest.SkipTest('ROS 2 message packages are not installed')

from builtin_interfaces.msg import Time
from visualization_msgs.msg import Marker

from skeleton_visualizer.frame_transformer import ResolvedPose
from skeleton_visualizer.marker_builder import MarkerBuilder
from skeleton_visualizer.marker_lifecycle import MarkerLifecycle
from skeleton_visualizer.models import (
    Durability,
    FrameConfig,
    GraphConfig,
    History,
    InputPositionUnit,
    QosConfig,
    Reliability,
    RenderConfig,
    SourceConfig,
    SourceRole,
    ZeroStampPolicy,
)


def make_graph(*, show_axes: bool = False, max_skew_sec: float = 0.02) -> GraphConfig:
    """Build a three-source marker graph with stable configured ordering."""
    sources = (
        SourceConfig(
            id='pelvis',
            topic='/pelvis/pose',
            label='Pelvis',
            role=SourceRole.SEGMENT,
            enabled=True,
        ),
        SourceConfig(
            id='trunk',
            topic='/trunk/pose',
            label='Trunk',
            role=SourceRole.SEGMENT,
            enabled=True,
        ),
        SourceConfig(
            id='head',
            topic='/head/pose',
            label='Head',
            role=SourceRole.JOINT,
            enabled=True,
        ),
    )
    return GraphConfig(
        schema_version=1,
        profile_name='marker_test',
        input_position_unit=InputPositionUnit.METER,
        frames=FrameConfig(
            target_frame='world',
            input_frame_override=None,
            use_tf_transform=True,
            transform_timeout_sec=0.0,
        ),
        render=RenderConfig(
            publish_rate_hz=30.0,
            stale_timeout_sec=0.5,
            max_endpoint_skew_sec=max_skew_sec,
            zero_stamp_policy=ZeroStampPolicy.RECEIVE_TIME_WITH_WARNING,
            show_nodes=True,
            show_bones=True,
            show_labels=True,
            show_axes=show_axes,
            node_diameter_m=0.04,
            bone_width_m=0.015,
            marker_lifetime_sec=0.1,
        ),
        qos=QosConfig(
            reliability=Reliability.BEST_EFFORT,
            durability=Durability.VOLATILE,
            history=History.KEEP_LAST,
            depth=10,
        ),
        sources=sources,
        edges=(('pelvis', 'trunk'), ('trunk', 'head')),
    )


def pose(
    source_id: str,
    x: float,
    stamp_ns: int,
    *,
    with_orientation: bool = True,
) -> ResolvedPose:
    """Build a resolved meter-space pose fixture."""
    orientation = (0.0, 0.0, 0.0, 1.0) if with_orientation else None
    return ResolvedPose(
        source_id=source_id,
        position_m=(x, 0.0, 1.0),
        orientation_xyzw=orientation,
        effective_stamp_ns=stamp_ns,
    )


def by_namespace(markers, suffix: str):
    """Return markers whose namespace has the requested final component."""
    return [marker for marker in markers if marker.ns.endswith(f'/{suffix}')]


class MarkerBuilderTest(unittest.TestCase):
    def test_aggregate_nodes_and_bones_have_deterministic_content(self) -> None:
        graph = make_graph()
        markers = MarkerBuilder(graph).build(
            [pose('head', 2.0, 10), pose('pelvis', 0.0, 10), pose('trunk', 1.0, 10)],
            Time(sec=4, nanosec=5),
        )
        nodes = by_namespace(markers, 'nodes')[0]
        bones = by_namespace(markers, 'bones')[0]

        self.assertEqual(nodes.type, Marker.SPHERE_LIST)
        self.assertEqual(nodes.id, 0)
        self.assertEqual(nodes.header.frame_id, 'world')
        self.assertEqual([point.x for point in nodes.points], [0.0, 1.0, 2.0])
        self.assertEqual(len(nodes.colors), len(nodes.points))
        self.assertEqual(nodes.color.a, 1.0)
        self.assertEqual(nodes.pose.orientation.w, 1.0)
        self.assertEqual(bones.type, Marker.LINE_LIST)
        self.assertEqual([point.x for point in bones.points], [0.0, 1.0, 1.0, 2.0])
        self.assertEqual(bones.scale.x, graph.render.bone_width_m)

    def test_endpoint_skew_excludes_only_the_bone(self) -> None:
        graph = make_graph(max_skew_sec=0.02)
        markers = MarkerBuilder(graph).build(
            [pose('pelvis', 0.0, 0), pose('trunk', 1.0, 20_000_001)],
            Time(),
        )
        self.assertEqual(len(by_namespace(markers, 'nodes')), 1)
        self.assertEqual(by_namespace(markers, 'bones'), [])
        self.assertEqual(len(by_namespace(markers, 'labels')), 2)

    def test_label_and_axis_ids_follow_config_order_when_sources_disappear(self) -> None:
        graph = make_graph(show_axes=True)
        builder = MarkerBuilder(graph)
        only_trunk = builder.build([pose('trunk', 1.0, 10)], Time())
        self.assertEqual([marker.id for marker in by_namespace(only_trunk, 'labels')], [2])
        self.assertEqual(
            [marker.id for marker in by_namespace(only_trunk, 'axes')],
            [1003, 1004, 1005],
        )

        outside_sources = builder.build(
            [pose('pelvis', 0.0, 10), pose('head', 2.0, 10)], Time()
        )
        self.assertEqual(
            [marker.id for marker in by_namespace(outside_sources, 'labels')],
            [1, 3],
        )
        self.assertEqual(
            [marker.id for marker in by_namespace(outside_sources, 'axes')],
            [1000, 1001, 1002, 1006, 1007, 1008],
        )

    def test_missing_orientation_hides_axes_but_keeps_node_and_label(self) -> None:
        graph = make_graph(show_axes=True)
        markers = MarkerBuilder(graph).build(
            [pose('pelvis', 0.0, 10, with_orientation=False)], Time()
        )
        self.assertEqual(len(by_namespace(markers, 'nodes')), 1)
        self.assertEqual(len(by_namespace(markers, 'labels')), 1)
        self.assertEqual(by_namespace(markers, 'axes'), [])


class MarkerLifecycleTest(unittest.TestCase):
    def test_first_frame_delete_all_and_missing_aggregate_delete(self) -> None:
        graph = make_graph()
        builder = MarkerBuilder(graph)
        lifecycle = MarkerLifecycle('world')
        stamp = Time(sec=1)
        full = builder.build(
            [pose('pelvis', 0.0, 10), pose('trunk', 1.0, 10)], stamp
        )
        first = lifecycle.apply(full, stamp)
        self.assertEqual(first.markers[0].action, Marker.DELETEALL)
        self.assertTrue(all(marker.action == Marker.ADD for marker in first.markers[1:]))

        skewed = builder.build(
            [pose('pelvis', 0.0, 0), pose('trunk', 1.0, 20_000_001)], stamp
        )
        second = lifecycle.apply(skewed, stamp)
        deletes = [marker for marker in second.markers if marker.action == Marker.DELETE]
        self.assertEqual([(marker.ns, marker.id) for marker in deletes], [
            ('marker_test/bones', 0),
        ])

    def test_label_delete_and_explicit_delete_all_reset(self) -> None:
        graph = make_graph()
        builder = MarkerBuilder(graph)
        lifecycle = MarkerLifecycle('world')
        stamp = Time(sec=2)
        initial = builder.build(
            [pose('pelvis', 0.0, 10), pose('trunk', 1.0, 10)], stamp
        )
        lifecycle.apply(initial, stamp)

        pelvis_only = builder.build([pose('pelvis', 0.0, 10)], stamp)
        reduced = lifecycle.apply(pelvis_only, stamp)
        deleted_keys = {
            (marker.ns, marker.id)
            for marker in reduced.markers
            if marker.action == Marker.DELETE
        }
        self.assertIn(('marker_test/labels', 2), deleted_keys)
        self.assertIn(('marker_test/bones', 0), deleted_keys)

        reset = lifecycle.reset_message(stamp)
        self.assertEqual(len(reset.markers), 1)
        self.assertEqual(reset.markers[0].action, Marker.DELETEALL)
        self.assertEqual(reset.markers[0].header.frame_id, 'world')

    def test_requested_reset_prepends_delete_all_before_new_additions(self) -> None:
        graph = make_graph()
        builder = MarkerBuilder(graph)
        lifecycle = MarkerLifecycle('world')
        stamp = Time()
        additions = builder.build([pose('pelvis', 0.0, 10)], stamp)
        lifecycle.apply(additions, stamp)
        lifecycle.request_reset()
        after_reset = lifecycle.apply(additions, stamp)
        self.assertEqual(after_reset.markers[0].action, Marker.DELETEALL)
        self.assertTrue(
            all(marker.action == Marker.ADD for marker in after_reset.markers[1:])
        )


if __name__ == '__main__':
    unittest.main()
