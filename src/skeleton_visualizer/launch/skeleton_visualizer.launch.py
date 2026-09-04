"""Launch the visualizer, topic logger, optional RViz, TF, and bag player."""

from dataclasses import replace
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    OpaqueFunction,
    RegisterEventHandler,
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from skeleton_visualizer.config_loader import load_graph_config, load_runtime_config
from skeleton_visualizer.models import RuntimeMode, StaticTransformProvider


def _as_bool(value: str, name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {'true', '1', 'yes', 'on'}:
        return True
    if normalized in {'false', '0', 'no', 'off'}:
        return False
    raise RuntimeError(f'{name} must be true or false, got {value!r}')


def _resolve_package_path(value: str, package_share: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (package_share / path).resolve()


def _resolve_output_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _launch_setup(context, *args, **kwargs):
    del args, kwargs
    package_share = Path(get_package_share_directory('skeleton_visualizer'))
    graph_path = _resolve_package_path(
        LaunchConfiguration('graph_config_file').perform(context),
        package_share,
    )
    runtime_path = _resolve_package_path(
        LaunchConfiguration('runtime_config_file').perform(context),
        package_share,
    )
    topic_log_output = _resolve_output_path(
        LaunchConfiguration('topic_log_output').perform(context)
    )
    graph = load_graph_config(graph_path)
    runtime = load_runtime_config(runtime_path)

    bag_override = LaunchConfiguration('bag_path').perform(context).strip()
    if bag_override:
        if runtime.mode is not RuntimeMode.BAG or runtime.bag is None:
            raise RuntimeError('bag_path may only be used with a bag runtime config')
        bag_path = Path(bag_override).expanduser().resolve()
        runtime = replace(
            runtime,
            bag=replace(runtime.bag, path=bag_path, play_from_launch=True),
        )

    actions = [
        Node(
            package='skeleton_visualizer',
            executable='topic_activity_logger',
            name='topic_activity_logger',
            output='screen',
            parameters=[{'output_path': str(topic_log_output)}],
            # The first headless matplotlib render may build a font cache, and
            # long sessions can contain millions of receive timestamps.
            sigterm_timeout='120.0',
            sigkill_timeout='30.0',
        )
    ]
    visualizer = Node(
        package='skeleton_visualizer',
        executable='skeleton_visualizer',
        name='skeleton_visualizer',
        output='screen',
        parameters=[
            {
                'graph_config_file': str(graph_path),
                'runtime_config_file': str(runtime_path),
                'use_sim_time': runtime.use_sim_time,
            }
        ],
    )
    actions.append(visualizer)

    if runtime.static_transform.provider is StaticTransformProvider.LAUNCHER:
        static = runtime.static_transform
        assert static.translation_m is not None
        assert static.rotation_rpy_rad is not None
        assert static.parent_frame is not None
        assert static.child_frame is not None
        x, y, z = static.translation_m
        roll, pitch, yaw = static.rotation_rpy_rad
        actions.append(
            Node(
                package='tf2_ros',
                executable='static_transform_publisher',
                name='mocap_static_frame_bridge',
                output='screen',
                arguments=[
                    '--x', str(x), '--y', str(y), '--z', str(z),
                    '--roll', str(roll), '--pitch', str(pitch), '--yaw', str(yaw),
                    '--frame-id', static.parent_frame,
                    '--child-frame-id', static.child_frame,
                ],
                parameters=[{'use_sim_time': runtime.use_sim_time}],
            )
        )

    if _as_bool(LaunchConfiguration('rviz').perform(context), 'rviz'):
        actions.append(
            Node(
                package='rviz2',
                executable='rviz2',
                name='skeleton_visualizer_rviz',
                output='screen',
                arguments=[
                    '-d', str(package_share / 'rviz' / 'skeleton_visualizer.rviz'),
                    '-f', graph.frames.target_frame,
                ],
                parameters=[{'use_sim_time': runtime.use_sim_time}],
            )
        )

    if runtime.mode is RuntimeMode.BAG and runtime.bag is not None:
        bag = runtime.bag
        if bag.play_from_launch:
            if bag.path is None:
                raise RuntimeError('managed bag playback requires a bag path')
            if not bag.path.exists():
                raise RuntimeError(f'bag path does not exist: {bag.path}')
            command = [
                'ros2', 'bag', 'play', str(bag.path),
                '--clock', '--rate', str(bag.rate),
            ]
            if bag.loop:
                command.append('--loop')
            if bag.start_paused:
                command.append('--start-paused')
            bag_process = ExecuteProcess(cmd=command, output='screen')
            actions.append(TimerAction(period=1.0, actions=[bag_process]))
            actions.append(
                RegisterEventHandler(
                    OnProcessExit(
                        target_action=bag_process,
                        on_exit=[
                            EmitEvent(
                                event=Shutdown(reason='managed rosbag playback exited')
                            )
                        ],
                    )
                )
            )

    return actions


def generate_launch_description() -> LaunchDescription:
    """Create a launch description with config parsing deferred to context."""
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                'graph_config_file',
                default_value='config/profiles/body0_dynamic.yaml',
                description='Package-share-relative or absolute graph profile path',
            ),
            DeclareLaunchArgument(
                'runtime_config_file',
                default_value='config/runtime/live.yaml',
                description='Package-share-relative or absolute runtime config path',
            ),
            DeclareLaunchArgument(
                'bag_path',
                default_value='',
                description='Optional managed bag path overriding runtime YAML',
            ),
            DeclareLaunchArgument(
                'topic_log_output',
                default_value='logs/topic_log.png',
                description='Absolute or invocation-relative topic activity PNG path',
            ),
            DeclareLaunchArgument(
                'rviz',
                default_value='true',
                description='Whether to start RViz2',
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )
