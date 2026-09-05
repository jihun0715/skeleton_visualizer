"""Launch one tabbed rqt GUI for configured live or rosbag IMU topics."""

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
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from imu_visualizer.config_loader import load_profile_config, load_runtime_config
from imu_visualizer.models import RuntimeMode
from imu_visualizer.plot_command_builder import required_topics


def _resolve_package_path(value: str, package_share: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (package_share / path).resolve()


def _context_is_shutting_down(context) -> bool:
    value = getattr(context, 'is_shutdown', False)
    return bool(value() if callable(value) else value)


def _managed_bag_command(bag) -> list[str]:
    command = [
        'ros2',
        'bag',
        'play',
        str(bag.path),
        '--clock',
        '--rate',
        str(bag.rate),
        '--delay',
        str(bag.delay_sec),
    ]
    if bag.loop:
        command.append('--loop')
    # Always gate managed playback until the dashboard has constructed its
    # initial rqt_plot subscriptions. The plugin resumes automatically unless
    # the runtime explicitly requested a user-controlled paused start.
    command.append('--start-paused')
    return command


def _dashboard_node(
    profile_path: Path,
    use_sim_time: bool,
    resume_managed_bag: bool = False,
) -> Node:
    """Create exactly one rqt window hosting every enabled plot tab."""
    return Node(
        package='rqt_gui',
        executable='rqt_gui',
        name='imu_visualizer_gui',
        output='screen',
        arguments=[
            '--force-discover',
            '--standalone',
            'imu_visualizer/ImuVisualizer',
        ],
        parameters=[
            {
                'profile_config_file': str(profile_path),
                'resume_managed_bag': resume_managed_bag,
                'use_sim_time': use_sim_time,
            }
        ],
    )


def _readiness_exit_actions(plot_nodes):
    def handle_exit(event, context):
        if _context_is_shutting_down(context):
            return []
        if event.returncode == 0:
            return list(plot_nodes)
        return [
            EmitEvent(
                event=Shutdown(
                    reason=(
                        'IMU topic readiness failed with exit code '
                        f'{event.returncode}'
                    )
                )
            )
        ]

    return handle_exit


def _managed_bag_exit_actions(event, context):
    del event
    if _context_is_shutting_down(context):
        return []
    return [
        EmitEvent(event=Shutdown(reason='managed rosbag playback exited'))
    ]


def _launch_setup(context, *args, **kwargs):
    del args, kwargs
    package_share = Path(get_package_share_directory('imu_visualizer'))
    profile_path = _resolve_package_path(
        LaunchConfiguration('profile_config_file').perform(context),
        package_share,
    )
    runtime_path = _resolve_package_path(
        LaunchConfiguration('runtime_config_file').perform(context),
        package_share,
    )
    profile = load_profile_config(profile_path)
    runtime = load_runtime_config(runtime_path)

    bag_override = LaunchConfiguration('bag_path').perform(context).strip()
    if bag_override:
        if runtime.mode is not RuntimeMode.BAG or runtime.bag is None:
            raise RuntimeError('bag_path may only be used with a bag runtime config')
        runtime = replace(
            runtime,
            bag=replace(
                runtime.bag,
                path=Path(bag_override).expanduser().resolve(),
                play_from_launch=True,
            ),
        )

    requirements = required_topics(profile)
    if not requirements or not profile.plots.enabled_keys:
        raise RuntimeError('profile must enable at least one plot group')

    readiness = Node(
        package='imu_visualizer',
        executable='topic_readiness',
        name='imu_topic_readiness',
        output='screen',
        parameters=[
            {
                'expected_topic_names': [item.topic for item in requirements],
                'expected_topic_types': [item.type_name for item in requirements],
                'timeout_sec': runtime.topic_wait_timeout_sec,
            }
        ],
    )
    managed_bag = (
        runtime.mode is RuntimeMode.BAG
        and runtime.bag is not None
        and runtime.bag.play_from_launch
    )
    dashboard = _dashboard_node(
        profile_path,
        runtime.use_sim_time,
        resume_managed_bag=(managed_bag and not runtime.bag.start_paused),
    )

    # Register exit handlers before starting their target processes. This avoids
    # losing an immediate readiness result or a very short bag playback exit.
    actions = [
        RegisterEventHandler(
            OnProcessExit(
                target_action=readiness,
                on_exit=_readiness_exit_actions([dashboard]),
            )
        )
    ]

    if runtime.mode is RuntimeMode.BAG and runtime.bag is not None:
        bag = runtime.bag
        if bag.play_from_launch:
            if bag.path is None:
                raise RuntimeError('managed bag playback requires a bag path')
            if not bag.path.exists():
                raise RuntimeError(f'bag path does not exist: {bag.path}')
            bag_process = ExecuteProcess(
                cmd=_managed_bag_command(bag),
                output='screen',
            )
            actions.extend(
                [
                    RegisterEventHandler(
                        OnProcessExit(
                            target_action=bag_process,
                            on_exit=_managed_bag_exit_actions,
                        )
                    ),
                    bag_process,
                ]
            )

    # In managed mode the player action is visited first; readiness then waits
    # for the advertised name/type pairs before it permits any GUI process.
    actions.append(readiness)
    return actions


def generate_launch_description() -> LaunchDescription:
    """Create launch arguments and defer config parsing until launch context."""
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                'profile_config_file',
                default_value='config/profiles/all_imus.yaml',
                description='Package-share-relative or absolute IMU profile path',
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
            OpaqueFunction(function=_launch_setup),
        ]
    )
