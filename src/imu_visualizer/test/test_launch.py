"""Launch wiring tests which skip cleanly outside a ROS 2 installation."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest


HAS_ROS_LAUNCH = (
    importlib.util.find_spec('launch') is not None
    and importlib.util.find_spec('launch_ros') is not None
    and importlib.util.find_spec('ament_index_python') is not None
)


@unittest.skipUnless(HAS_ROS_LAUNCH, 'ROS 2 launch packages are unavailable')
class LaunchWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        launch_path = (
            Path(__file__).resolve().parents[1]
            / 'launch'
            / 'imu_visualizer.launch.py'
        )
        spec = importlib.util.spec_from_file_location(
            'imu_visualizer_launch_under_test', launch_path
        )
        cls.module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(cls.module)

    def test_managed_bag_command_has_clock_rate_and_five_second_delay(self):
        bag = SimpleNamespace(
            path=Path('/tmp/example bag'),
            rate=0.5,
            delay_sec=5.0,
            loop=True,
            start_paused=True,
        )

        command = self.module._managed_bag_command(bag)

        self.assertEqual(command[:4], ['ros2', 'bag', 'play', '/tmp/example bag'])
        self.assertEqual(command[4:10], ['--clock', '--rate', '0.5', '--delay', '5.0', '--loop'])
        self.assertEqual(command[-1], '--start-paused')

    def test_readiness_success_releases_plot_actions(self):
        plots = [object(), object()]
        handler = self.module._readiness_exit_actions(plots)

        result = handler(
            SimpleNamespace(returncode=0),
            SimpleNamespace(is_shutdown=False),
        )

        self.assertEqual(result, plots)

    def test_readiness_failure_shuts_launch_down(self):
        handler = self.module._readiness_exit_actions([object()])

        result = handler(
            SimpleNamespace(returncode=2),
            SimpleNamespace(is_shutdown=False),
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(type(result[0]).__name__, 'EmitEvent')

    def test_exit_handlers_do_nothing_during_existing_shutdown(self):
        context = SimpleNamespace(is_shutdown=True)
        readiness_handler = self.module._readiness_exit_actions([object()])

        self.assertEqual(
            readiness_handler(SimpleNamespace(returncode=-15), context),
            [],
        )
        self.assertEqual(
            self.module._managed_bag_exit_actions(object(), context),
            [],
        )

    def test_launch_description_exposes_only_three_public_arguments(self):
        description = self.module.generate_launch_description()
        arguments = [
            entity
            for entity in description.entities
            if type(entity).__name__ == 'DeclareLaunchArgument'
        ]

        self.assertEqual(len(arguments), 3)
        self.assertEqual(
            [argument.name for argument in arguments],
            ['profile_config_file', 'runtime_config_file', 'bag_path'],
        )


if __name__ == '__main__':
    unittest.main()
