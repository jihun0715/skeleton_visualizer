"""ROS-message unit tests for meter conversion and exact-stamp TF lookup."""

import importlib.util
import unittest

if importlib.util.find_spec('geometry_msgs') is None:
    raise unittest.SkipTest('ROS 2 message packages are not installed')

from geometry_msgs.msg import PoseStamped, TransformStamped

from skeleton_visualizer.frame_transformer import FrameTransformer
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
from skeleton_visualizer.pose_cache import CachedPose


def make_graph(
    *,
    unit: InputPositionUnit = InputPositionUnit.MILLIMETER,
    target_frame: str = 'world',
    show_axes: bool = False,
    transform_timeout_sec: float = 0.0,
    input_frame_override: str | None = None,
) -> GraphConfig:
    """Build a small immutable graph fixture."""
    source = SourceConfig(
        id='pelvis',
        topic='/Body0_dynamic_Pelvis/pose',
        label='Pelvis',
        role=SourceRole.SEGMENT,
        enabled=True,
    )
    return GraphConfig(
        schema_version=1,
        profile_name='test_profile',
        input_position_unit=unit,
        frames=FrameConfig(
            target_frame=target_frame,
            input_frame_override=input_frame_override,
            use_tf_transform=True,
            transform_timeout_sec=transform_timeout_sec,
        ),
        render=RenderConfig(
            publish_rate_hz=30.0,
            stale_timeout_sec=0.5,
            max_endpoint_skew_sec=0.02,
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
        sources=(source,),
        edges=(),
    )


def make_pose(
    *,
    frame_id: str,
    stamp_sec: int = 12,
    stamp_nanosec: int = 345,
    position: tuple[float, float, float] = (1000.0, 0.0, 0.0),
    orientation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
) -> PoseStamped:
    """Build a PoseStamped fixture without requiring a running ROS graph."""
    message = PoseStamped()
    message.header.frame_id = frame_id
    message.header.stamp.sec = stamp_sec
    message.header.stamp.nanosec = stamp_nanosec
    message.pose.position.x, message.pose.position.y, message.pose.position.z = position
    (
        message.pose.orientation.x,
        message.pose.orientation.y,
        message.pose.orientation.z,
        message.pose.orientation.w,
    ) = orientation
    return message


def cached(message: PoseStamped) -> CachedPose:
    """Wrap a pose in a current-epoch cache fixture."""
    return CachedPose(
        message=message,
        receive_steady_ns=20_000_000_000,
        receive_ros_ns=20_000_000_000,
        epoch=0,
    )


class FailingBuffer:
    """Fail if a same-frame conversion unexpectedly asks tf2 for a transform."""

    def lookup_transform(self, *args, **kwargs):
        raise AssertionError('lookup_transform must not be called for identical frames')


class RecordingBuffer:
    """Return one transform while recording the exact tf2 lookup arguments."""

    def __init__(self, translation: tuple[float, float, float]) -> None:
        self.calls = []
        self.transform = TransformStamped()
        self.transform.header.frame_id = 'world'
        self.transform.child_frame_id = 'mocap_origin'
        (
            self.transform.transform.translation.x,
            self.transform.transform.translation.y,
            self.transform.transform.translation.z,
        ) = translation
        self.transform.transform.rotation.w = 1.0

    def lookup_transform(self, target_frame, source_frame, stamp, *, timeout):
        self.calls.append((target_frame, source_frame, stamp, timeout))
        return self.transform


class FrameTransformerTest(unittest.TestCase):
    def test_millimeters_are_scaled_once_without_mutating_input(self) -> None:
        graph = make_graph()
        message = make_pose(frame_id='world', position=(1000.0, -250.0, 30.0))
        result = FrameTransformer(graph, FailingBuffer()).resolve(
            graph.sources[0], cached(message)
        )
        self.assertIsNotNone(result)
        self.assertEqual(result.position_m, (1.0, -0.25, 0.03))
        self.assertEqual(message.pose.position.x, 1000.0)
        self.assertEqual(message.pose.position.y, -250.0)

    def test_tf_translation_stays_in_meters_and_lookup_is_exact_nonblocking(self) -> None:
        graph = make_graph(transform_timeout_sec=0.0)
        message = make_pose(
            frame_id='mocap_origin',
            stamp_sec=7,
            stamp_nanosec=123,
            position=(1000.0, 0.0, 0.0),
        )
        buffer = RecordingBuffer((10.0, 2.0, -3.0))
        result = FrameTransformer(graph, buffer).resolve(
            graph.sources[0], cached(message)
        )

        self.assertIsNotNone(result)
        self.assertEqual(result.position_m, (11.0, 2.0, -3.0))
        self.assertEqual(result.effective_stamp_ns, 7_000_000_123)
        self.assertEqual(len(buffer.calls), 1)
        target, source, stamp, timeout = buffer.calls[0]
        self.assertEqual(target, 'world')
        self.assertEqual(source, 'mocap_origin')
        self.assertEqual(stamp.nanoseconds, 7_000_000_123)
        self.assertEqual(timeout.nanoseconds, 0)

    def test_world_override_bypasses_incorrect_upstream_link_and_tf(self) -> None:
        graph = make_graph(input_frame_override='world')
        message = make_pose(frame_id='imu_n_link', position=(1000.0, 0.0, 0.0))

        result = FrameTransformer(graph, FailingBuffer()).resolve(
            graph.sources[0], cached(message)
        )

        self.assertIsNotNone(result)
        self.assertEqual(result.position_m, (1.0, 0.0, 0.0))

    def test_invalid_quaternion_hides_only_axes(self) -> None:
        graph = make_graph(show_axes=True)
        message = make_pose(
            frame_id='world',
            position=(500.0, 1000.0, 1500.0),
            orientation=(0.0, 0.0, 0.0, 0.0),
        )
        warnings = []
        result = FrameTransformer(
            graph,
            FailingBuffer(),
            lambda key, text: warnings.append((key, text)),
        ).resolve(graph.sources[0], cached(message))

        self.assertIsNotNone(result)
        self.assertEqual(result.position_m, (0.5, 1.0, 1.5))
        self.assertIsNone(result.orientation_xyzw)
        self.assertTrue(any(key.endswith(':orientation') for key, _ in warnings))

    def test_negative_stamp_drops_only_that_source(self) -> None:
        graph = make_graph()
        message = make_pose(frame_id='world', stamp_sec=-1, stamp_nanosec=0)
        warnings = []
        result = FrameTransformer(
            graph,
            FailingBuffer(),
            lambda key, text: warnings.append((key, text)),
        ).resolve(graph.sources[0], cached(message))
        self.assertIsNone(result)
        self.assertTrue(any(key.endswith(':stamp') for key, _ in warnings))

    def test_zero_stamp_before_first_bag_clock_uses_steady_receive_time(self) -> None:
        graph = make_graph(input_frame_override='world')
        message = make_pose(frame_id='imu_n_link', stamp_sec=0, stamp_nanosec=0)
        sample = CachedPose(
            message=message,
            receive_steady_ns=20_000_000_000,
            receive_ros_ns=None,
            epoch=0,
        )

        result = FrameTransformer(graph, FailingBuffer()).resolve(
            graph.sources[0], sample
        )

        self.assertIsNotNone(result)
        self.assertEqual(result.effective_stamp_ns, 20_000_000_000)

    def test_non_finite_tf_translation_is_rejected(self) -> None:
        graph = make_graph()
        message = make_pose(frame_id='mocap_origin')
        buffer = RecordingBuffer((float('nan'), 0.0, 0.0))
        result = FrameTransformer(graph, buffer).resolve(
            graph.sources[0], cached(message)
        )
        self.assertIsNone(result)


if __name__ == '__main__':
    unittest.main()
