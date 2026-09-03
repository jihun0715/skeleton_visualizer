"""ROS 2 node for rendering configured mocap poses as an RViz skeleton."""

from __future__ import annotations

from functools import partial
import sys
from typing import Dict, Optional

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from rclpy.time import Time
from rosgraph_msgs.msg import Clock as ClockMessage
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import MarkerArray

from .config_loader import load_graph_config, load_runtime_config
from .frame_transformer import FrameTransformer
from .marker_builder import MarkerBuilder
from .marker_lifecycle import MarkerLifecycle
from .models import Durability, History, Reliability, RuntimeMode
from .pose_cache import PoseCache
from .time_policy import ClockEvent, TimePolicy
from .validation import ConfigError


NANOSECONDS_PER_SECOND = 1_000_000_000


class SkeletonVisualizerNode(Node):
    """Subscribe to mocap poses and publish a configured MarkerArray skeleton."""

    def __init__(self) -> None:
        """Load configuration and connect all ROS publishers and subscriptions."""
        super().__init__('skeleton_visualizer')
        self.declare_parameter('graph_config_file', '')
        self.declare_parameter('runtime_config_file', '')

        graph_path = str(self.get_parameter('graph_config_file').value).strip()
        runtime_path = str(self.get_parameter('runtime_config_file').value).strip()
        if not graph_path:
            raise ConfigError('<ros-parameter>', 'graph_config_file', 'must not be empty')
        if not runtime_path:
            raise ConfigError('<ros-parameter>', 'runtime_config_file', 'must not be empty')

        self._graph = load_graph_config(graph_path)
        self._runtime = load_runtime_config(runtime_path)
        if self.has_parameter('use_sim_time'):
            actual_use_sim_time = bool(self.get_parameter('use_sim_time').value)
            if actual_use_sim_time != self._runtime.use_sim_time:
                raise ConfigError(
                    runtime_path,
                    '$.use_sim_time',
                    'must match the ROS use_sim_time parameter supplied by launch',
                )

        self._steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self._started_steady_ns = self._steady_clock.now().nanoseconds
        self._last_warning_ns: Dict[str, int] = {}
        self._last_graph_check_ns = 0
        self._current_clock_ns: Optional[int] = None

        self._cache = PoseCache()
        self._time_policy = TimePolicy(
            self._runtime.mode,
            self._graph.render.stale_timeout_sec,
            self._runtime.clock_start_timeout_sec,
        )
        self._marker_builder = MarkerBuilder(self._graph)
        self._lifecycle = MarkerLifecycle(self._graph.frames.target_frame)
        self._marker_publisher = self.create_publisher(
            MarkerArray,
            '/skeleton_visualizer/markers',
            QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
            ),
        )

        self._tf_buffer: Buffer
        self._tf_listener: TransformListener
        self._frame_transformer: FrameTransformer
        self._create_tf_pipeline()

        self._input_qos = self._input_qos_profile()
        self._pose_subscriptions = {}
        self._replace_pose_subscriptions(self._cache.epoch)
        self._clock_subscription = None
        if self._runtime.mode is RuntimeMode.BAG:
            self._clock_subscription = self.create_subscription(
                ClockMessage,
                '/clock',
                self._on_clock,
                QoSProfile(
                    history=HistoryPolicy.KEEP_LAST,
                    depth=1,
                    reliability=ReliabilityPolicy.BEST_EFFORT,
                    durability=DurabilityPolicy.VOLATILE,
                ),
            )

        self._render_timer = self.create_timer(
            1.0 / self._graph.render.publish_rate_hz,
            self._render,
            clock=self._steady_clock,
        )
        self.get_logger().info(
            f'profile={self._graph.profile_name} mode={self._runtime.mode.value} '
            f'sources={len(self._graph.active_sources)} '
            f'input_unit={self._graph.input_position_unit.value} '
            f'target_frame={self._graph.frames.target_frame}'
        )

    def _input_qos_profile(self) -> QoSProfile:
        qos = self._graph.qos
        reliability = {
            Reliability.BEST_EFFORT: ReliabilityPolicy.BEST_EFFORT,
            Reliability.RELIABLE: ReliabilityPolicy.RELIABLE,
        }[qos.reliability]
        durability = {
            Durability.VOLATILE: DurabilityPolicy.VOLATILE,
            Durability.TRANSIENT_LOCAL: DurabilityPolicy.TRANSIENT_LOCAL,
        }[qos.durability]
        history = {
            History.KEEP_LAST: HistoryPolicy.KEEP_LAST,
            History.KEEP_ALL: HistoryPolicy.KEEP_ALL,
        }[qos.history]
        return QoSProfile(
            history=history,
            depth=qos.depth,
            reliability=reliability,
            durability=durability,
        )

    def _create_tf_pipeline(self) -> None:
        # Do not pass node=self here: Humble would create a new tf2_frames
        # service every time the replay epoch rebuilds this pipeline.
        self._tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self._tf_listener = TransformListener(self._tf_buffer, self, spin_thread=False)
        self._frame_transformer = FrameTransformer(
            self._graph,
            self._tf_buffer,
            self._warn_throttled,
        )

    def _reset_tf_pipeline(self) -> None:
        unregister = getattr(self._tf_listener, 'unregister', None)
        if callable(unregister):
            unregister()
        self._create_tf_pipeline()

    def _replace_pose_subscriptions(self, epoch: int) -> None:
        for subscription in self._pose_subscriptions.values():
            self.destroy_subscription(subscription)
        self._pose_subscriptions = {
            source.id: self.create_subscription(
                PoseStamped,
                source.topic,
                partial(
                    self._on_pose,
                    source_id=source.id,
                    callback_epoch=epoch,
                ),
                self._input_qos,
            )
            for source in self._graph.active_sources
        }

    def _on_pose(
        self,
        message: PoseStamped,
        *,
        source_id: str,
        callback_epoch: int,
    ) -> None:
        now_steady_ns = self._steady_clock.now().nanoseconds
        if self._runtime.mode is RuntimeMode.BAG:
            receive_ros_ns = self._current_clock_ns
        else:
            receive_ros_ns = self.get_clock().now().nanoseconds
        self._cache.update(
            source_id,
            message,
            now_steady_ns,
            receive_ros_ns,
            epoch=callback_epoch,
        )

    def _on_clock(self, message: ClockMessage) -> None:
        clock_ns = int(message.clock.sec) * NANOSECONDS_PER_SECOND + int(
            message.clock.nanosec
        )
        observation = self._time_policy.observe_clock(clock_ns)
        self._current_clock_ns = clock_ns
        if observation.event not in (ClockEvent.FIRST, ClockEvent.BACKWARD):
            return

        self._cache.begin_epoch(observation.epoch)
        self._reset_tf_pipeline()
        self._replace_pose_subscriptions(observation.epoch)
        self._marker_publisher.publish(
            self._lifecycle.reset_message(Time(nanoseconds=clock_ns).to_msg())
        )
        if observation.event is ClockEvent.BACKWARD:
            self.get_logger().info(
                f'ROS time moved backward; started replay epoch {observation.epoch}'
            )

    def _render(self) -> None:
        now_steady_ns = self._steady_clock.now().nanoseconds
        if not self._time_policy.can_render:
            if self._time_policy.clock_wait_timed_out(
                self._started_steady_ns,
                now_steady_ns,
            ):
                self._warn_throttled(
                    'clock_missing',
                    'bag mode is waiting for /clock; use ros2 bag play ... --clock '
                    'and keep use_sim_time enabled',
                )
            return

        if self._runtime.mode is RuntimeMode.BAG:
            assert self._current_clock_ns is not None
            # rclpy's TimeSource and this node's explicit /clock subscription
            # are separate callbacks. If TimeSource has already observed a
            # rewind, wait for _on_clock to reset the replay epoch first.
            if self.get_clock().now().nanoseconds < self._current_clock_ns:
                return
            now_ros_ns = self._current_clock_ns
        else:
            now_ros_ns = self.get_clock().now().nanoseconds
        resolved = []
        samples = self._cache.snapshot()
        for source in self._graph.active_sources:
            sample = samples.get(source.id)
            if sample is None:
                continue
            if self._time_policy.is_stale(
                sample,
                now_steady_ns=now_steady_ns,
                now_ros_ns=now_ros_ns,
            ):
                continue
            pose = self._frame_transformer.resolve(source, sample)
            if pose is not None:
                resolved.append(pose)

        render_stamp = Time(nanoseconds=now_ros_ns).to_msg()
        current_markers = self._marker_builder.build(resolved, render_stamp)
        self._marker_publisher.publish(
            self._lifecycle.apply(current_markers, render_stamp)
        )
        if now_steady_ns - self._last_graph_check_ns >= 5 * NANOSECONDS_PER_SECOND:
            self._warn_for_duplicate_publishers()
            self._last_graph_check_ns = now_steady_ns

    def _warn_for_duplicate_publishers(self) -> None:
        if self._runtime.mode is RuntimeMode.BAG:
            clock_publishers = self.count_publishers('/clock')
            if clock_publishers > 1:
                self._warn_throttled(
                    'clock:duplicate_publishers',
                    f'/clock has {clock_publishers} publishers; replay time is ambiguous',
                )
        for source in self._graph.active_sources:
            publisher_count = self.count_publishers(source.topic)
            if publisher_count > 1:
                self._warn_throttled(
                    f'{source.id}:duplicate_publishers',
                    f'{source.topic} has {publisher_count} publishers; do not mix live '
                    'and bag sources',
                )

    def _warn_throttled(self, key: str, message: str) -> None:
        now_ns = self._steady_clock.now().nanoseconds
        last_ns = self._last_warning_ns.get(key)
        if last_ns is not None and now_ns - last_ns < 5 * NANOSECONDS_PER_SECOND:
            return
        self._last_warning_ns[key] = now_ns
        self.get_logger().warning(message)


def main(args=None) -> None:
    """Run the skeleton visualizer node."""
    rclpy.init(args=args)
    node: Optional[SkeletonVisualizerNode] = None
    try:
        node = SkeletonVisualizerNode()
        rclpy.spin(node)
    except (ConfigError, RuntimeError, ValueError) as error:
        print(f'skeleton_visualizer: {error}', file=sys.stderr)
        raise SystemExit(2) from error
    except (ExternalShutdownException, KeyboardInterrupt):
        pass
    finally:
        if node is not None:
            try:
                node.destroy_node()
            except KeyboardInterrupt:
                pass
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except KeyboardInterrupt:
                pass


if __name__ == '__main__':
    main()
