"""Tests for deterministic rqt_plot command construction."""

from pathlib import Path
import unittest

from imu_visualizer.plot_command_builder import (
    build_plot_specs,
    build_rqt_plot_command,
    required_topics,
)
from imu_visualizer.validation import parse_profile_config


SOURCE = Path('/tmp/imu_visualizer_test.yaml')


def all_imus_profile():
    """Build the default all-sensors profile without requiring PyYAML."""
    return parse_profile_config(
        {
            'schema_version': 1,
            'profile_name': 'all_imus',
            'imu_indices': list(range(9)),
            'topic_prefix': '/ebimu/imu_{index}',
            'plots': {
                'orientation': True,
                'angular_velocity': True,
                'linear_acceleration': True,
                'magnetic_field': True,
                'battery_voltage': True,
            },
        },
        SOURCE,
    )


class PlotCommandTest(unittest.TestCase):
    def test_default_curve_counts_and_fixed_group_order(self) -> None:
        specs = build_plot_specs(all_imus_profile())
        self.assertEqual(
            [spec.key for spec in specs],
            [
                'orientation',
                'angular_velocity',
                'linear_acceleration',
                'magnetic_field',
                'battery_voltage',
            ],
        )
        self.assertEqual([len(spec.curves) for spec in specs], [36, 27, 27, 27, 9])

    def test_curves_use_explicit_slash_leaf_paths(self) -> None:
        specs = {spec.key: spec for spec in build_plot_specs(all_imus_profile())}
        self.assertEqual(
            specs['orientation'].curves[:4],
            (
                '/ebimu/imu_0/data/orientation/x',
                '/ebimu/imu_0/data/orientation/y',
                '/ebimu/imu_0/data/orientation/z',
                '/ebimu/imu_0/data/orientation/w',
            ),
        )
        self.assertIn(
            '/ebimu/imu_8/data/angular_velocity/z',
            specs['angular_velocity'].curves,
        )
        self.assertIn(
            '/ebimu/imu_8/data/linear_acceleration/z',
            specs['linear_acceleration'].curves,
        )
        self.assertIn(
            '/ebimu/imu_8/mag/magnetic_field/z',
            specs['magnetic_field'].curves,
        )
        self.assertEqual(
            specs['battery_voltage'].curves[-1],
            '/ebimu/imu_8/battery/voltage',
        )
        self.assertTrue(all('.' not in curve for spec in specs.values() for curve in spec.curves))

    def test_commands_start_empty_and_process_names_are_unique(self) -> None:
        specs = build_plot_specs(all_imus_profile())
        self.assertEqual(len({spec.node_name for spec in specs}), len(specs))
        for spec in specs:
            self.assertEqual(build_rqt_plot_command(spec)[:2], ('rqt_plot', '--empty'))
            self.assertEqual(build_rqt_plot_command(spec)[2:], spec.curves)

    def test_required_topics_are_unique_with_exact_types(self) -> None:
        requirements = required_topics(all_imus_profile())
        self.assertEqual(len(requirements), 27)
        self.assertEqual(len({item.topic for item in requirements}), 27)
        self.assertEqual(
            requirements[:3],
            (
                type(requirements[0])(
                    '/ebimu/imu_0/data', 'sensor_msgs/msg/Imu'
                ),
                type(requirements[0])(
                    '/ebimu/imu_0/mag', 'sensor_msgs/msg/MagneticField'
                ),
                type(requirements[0])(
                    '/ebimu/imu_0/battery', 'sensor_msgs/msg/BatteryState'
                ),
            ),
        )

    def test_disabled_groups_are_omitted_and_data_topic_is_deduplicated(self) -> None:
        document = {
            'schema_version': 1,
            'profile_name': 'motion_only',
            'imu_indices': [3],
            'topic_prefix': '/custom/imu_{index}',
            'plots': {
                'orientation': False,
                'angular_velocity': True,
                'linear_acceleration': True,
                'magnetic_field': False,
                'battery_voltage': False,
            },
        }
        profile = parse_profile_config(document, SOURCE)
        self.assertEqual(
            [spec.key for spec in build_plot_specs(profile)],
            ['angular_velocity', 'linear_acceleration'],
        )
        requirements = required_topics(profile)
        self.assertEqual(len(requirements), 1)
        self.assertEqual(requirements[0].topic, '/custom/imu_3/data')


if __name__ == '__main__':
    unittest.main()
