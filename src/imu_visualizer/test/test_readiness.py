"""Pure tests for the IMU topic readiness gate."""

import inspect
import unittest

from imu_visualizer import topic_readiness
from imu_visualizer.topic_readiness import (
    find_missing_topics,
    format_missing_topics,
    normalize_expectations,
)


class ExpectationTests(unittest.TestCase):
    def test_parallel_parameters_become_stable_unique_pairs(self):
        expected = normalize_expectations(
            ['/ebimu/imu_0/data', '/ebimu/imu_0/data'],
            ['sensor_msgs/msg/Imu', 'sensor_msgs/msg/Imu'],
        )

        self.assertEqual(
            expected,
            (('/ebimu/imu_0/data', 'sensor_msgs/msg/Imu'),),
        )

    def test_parallel_parameter_lengths_must_match(self):
        with self.assertRaisesRegex(ValueError, 'equal length'):
            normalize_expectations(
                ['/ebimu/imu_0/data'],
                ['sensor_msgs/msg/Imu', 'sensor_msgs/msg/MagneticField'],
            )

    def test_topic_name_must_be_absolute(self):
        with self.assertRaisesRegex(ValueError, 'absolute topic name'):
            normalize_expectations(
                ['ebimu/imu_0/data'],
                ['sensor_msgs/msg/Imu'],
            )

    def test_type_name_must_be_message_interface(self):
        with self.assertRaisesRegex(ValueError, 'ROS interface type'):
            normalize_expectations(['/ebimu/imu_0/data'], ['Imu'])


class MissingTopicTests(unittest.TestCase):
    def setUp(self):
        self.expected = (
            ('/ebimu/imu_0/data', 'sensor_msgs/msg/Imu'),
            ('/ebimu/imu_0/mag', 'sensor_msgs/msg/MagneticField'),
            ('/ebimu/imu_0/battery', 'sensor_msgs/msg/BatteryState'),
        )

    def test_all_expected_name_type_pairs_are_ready(self):
        discovered = {
            '/ebimu/imu_0/data': ['sensor_msgs/msg/Imu'],
            '/ebimu/imu_0/mag': ['sensor_msgs/msg/MagneticField'],
            '/ebimu/imu_0/battery': ['sensor_msgs/msg/BatteryState'],
        }

        self.assertEqual(find_missing_topics(self.expected, discovered), ())

    def test_wrong_type_is_missing_even_when_topic_name_exists(self):
        discovered = {
            '/ebimu/imu_0/data': ['std_msgs/msg/String'],
            '/ebimu/imu_0/mag': ['sensor_msgs/msg/MagneticField'],
        }

        self.assertEqual(
            find_missing_topics(self.expected, discovered),
            (
                ('/ebimu/imu_0/data', 'sensor_msgs/msg/Imu'),
                ('/ebimu/imu_0/battery', 'sensor_msgs/msg/BatteryState'),
            ),
        )

    def test_timeout_diagnostic_lists_every_missing_pair_and_observed_type(self):
        discovered = {'/ebimu/imu_0/data': ['std_msgs/msg/String']}
        publisher_types = {'/ebimu/imu_0/data': ['std_msgs/msg/String']}
        message = format_missing_topics(
            self.expected, discovered, publisher_types
        )

        self.assertIn('3 required IMU topic(s)', message)
        self.assertIn('/ebimu/imu_0/data [sensor_msgs/msg/Imu]', message)
        self.assertIn('graph types: std_msgs/msg/String', message)
        self.assertIn('publisher types: std_msgs/msg/String', message)
        self.assertIn('/ebimu/imu_0/mag [sensor_msgs/msg/MagneticField]', message)
        self.assertIn('/ebimu/imu_0/battery [sensor_msgs/msg/BatteryState]', message)
        self.assertEqual(message.count('  - '), 3)

    def test_subscription_only_topic_is_not_ready(self):
        graph_types = {'/ebimu/imu_0/data': ['sensor_msgs/msg/Imu']}
        publisher_types = {'/ebimu/imu_0/data': []}

        self.assertEqual(
            find_missing_topics(self.expected[:1], publisher_types),
            (('/ebimu/imu_0/data', 'sensor_msgs/msg/Imu'),),
        )
        message = format_missing_topics(
            self.expected[:1], graph_types, publisher_types
        )
        self.assertIn('graph types: sensor_msgs/msg/Imu', message)
        self.assertIn('publisher types: <no publisher>', message)

    def test_helper_never_creates_payload_subscriptions(self):
        source = inspect.getsource(topic_readiness)
        self.assertNotIn('create_' + 'subscription(', source)


if __name__ == '__main__':
    unittest.main()
