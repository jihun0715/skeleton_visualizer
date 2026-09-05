"""ROS-independent tests for shared IMU source subscriptions."""

from pathlib import Path
from types import SimpleNamespace
import unittest

from imu_visualizer.plot_command_builder import build_plot_specs
from imu_visualizer.shared_collector import (
    SharedTopicCollector,
    build_source_bindings,
)
from imu_visualizer.validation import parse_profile_config


SOURCE = Path('/tmp/imu_visualizer_shared_collector_test.yaml')
MESSAGE_TYPES = {
    'sensor_msgs/msg/Imu': object(),
    'sensor_msgs/msg/MagneticField': object(),
    'sensor_msgs/msg/BatteryState': object(),
}


def make_profile(indices=range(9), **plot_overrides):
    plots = {
        'orientation': True,
        'angular_velocity': True,
        'linear_acceleration': True,
        'magnetic_field': True,
        'battery_voltage': True,
    }
    plots.update(plot_overrides)
    return parse_profile_config(
        {
            'schema_version': 1,
            'profile_name': 'collector_test',
            'imu_indices': list(indices),
            'topic_prefix': '/ebimu/imu_{index}',
            'plots': plots,
        },
        SOURCE,
    )


class FakeNode:
    def __init__(self, fail_topic=None):
        self.fail_topic = fail_topic
        self.created = []
        self.destroyed = []

    def create_subscription(self, message_type, topic, callback, qos):
        if topic == self.fail_topic:
            raise RuntimeError('injected subscription failure')
        subscription = SimpleNamespace(
            message_type=message_type,
            topic=topic,
            callback=callback,
            qos=qos,
        )
        self.created.append(subscription)
        return subscription

    def destroy_subscription(self, subscription):
        self.destroyed.append(subscription)


class FakeBuffer:
    def __init__(self):
        self.calls = []

    def append(self, source_topic, timestamp, values):
        self.calls.append((source_topic, timestamp, values))
        return False


def vector(x, y, z):
    return SimpleNamespace(x=x, y=y, z=z)


def stamp(sec=0, nanosec=0):
    return SimpleNamespace(sec=sec, nanosec=nanosec)


def imu_message(sec=0, nanosec=0):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=stamp(sec, nanosec)),
        orientation=SimpleNamespace(x=1, y=2, z=3, w=4),
        angular_velocity=vector(5, 6, 7),
        linear_acceleration=vector(8, 9, 10),
    )


class SharedTopicCollectorTest(unittest.TestCase):
    def make_collector(self, profile=None, **kwargs):
        node = kwargs.pop('node', FakeNode())
        buffer = kwargs.pop('buffer', FakeBuffer())
        collector = SharedTopicCollector(
            node,
            profile or make_profile(),
            buffer,
            kwargs.pop('message_types', MESSAGE_TYPES),
            kwargs.pop('qos_factory', lambda topic: f'qos:{topic}'),
            kwargs.pop('receipt_time', lambda: 99.25),
            kwargs.pop('warn', None),
        )
        self.assertFalse(kwargs)
        return collector, node, buffer

    def test_all_imus_create_exactly_twenty_seven_source_subscriptions(self):
        collector, node, _ = self.make_collector()

        self.assertEqual(collector.subscription_count, 27)
        self.assertEqual(len(node.created), 27)
        self.assertEqual(len({item.topic for item in node.created}), 27)
        self.assertEqual(
            [item.topic for item in node.created[:4]],
            [
                '/ebimu/imu_0/data',
                '/ebimu/imu_0/mag',
                '/ebimu/imu_0/battery',
                '/ebimu/imu_1/data',
            ],
        )
        self.assertEqual(node.created[0].qos, 'qos:/ebimu/imu_0/data')

    def test_source_fields_exactly_cover_existing_plot_curve_contract(self):
        profile = make_profile()

        collected_curves = {
            field.curve_name
            for binding in build_source_bindings(profile)
            for field in binding.fields
        }
        plotted_curves = {
            curve
            for plot in build_plot_specs(profile)
            for curve in plot.curves
        }

        self.assertEqual(collected_curves, plotted_curves)

    def test_one_data_message_appends_all_ten_fields_once(self):
        _, node, buffer = self.make_collector(make_profile(indices=(3,)))
        data_subscription = next(
            item for item in node.created if item.topic.endswith('/data')
        )

        data_subscription.callback(imu_message(12, 500_000_000))

        self.assertEqual(len(buffer.calls), 1)
        source_topic, timestamp, values = buffer.calls[0]
        self.assertEqual(source_topic, '/ebimu/imu_3/data')
        self.assertEqual(timestamp, 12.5)
        self.assertEqual(
            values,
            {
                '/ebimu/imu_3/data/orientation/x': 1.0,
                '/ebimu/imu_3/data/orientation/y': 2.0,
                '/ebimu/imu_3/data/orientation/z': 3.0,
                '/ebimu/imu_3/data/orientation/w': 4.0,
                '/ebimu/imu_3/data/angular_velocity/x': 5.0,
                '/ebimu/imu_3/data/angular_velocity/y': 6.0,
                '/ebimu/imu_3/data/angular_velocity/z': 7.0,
                '/ebimu/imu_3/data/linear_acceleration/x': 8.0,
                '/ebimu/imu_3/data/linear_acceleration/y': 9.0,
                '/ebimu/imu_3/data/linear_acceleration/z': 10.0,
            },
        )

    def test_mag_and_battery_preserve_existing_curve_names(self):
        _, node, buffer = self.make_collector(make_profile(indices=(0,)))
        subscriptions = {item.topic: item for item in node.created}
        subscriptions['/ebimu/imu_0/mag'].callback(
            SimpleNamespace(
                header=SimpleNamespace(stamp=stamp(7, 0)),
                magnetic_field=vector(0.1, 0.2, 0.3),
            )
        )
        subscriptions['/ebimu/imu_0/battery'].callback(
            SimpleNamespace(
                header=SimpleNamespace(stamp=stamp(8, 0)),
                voltage=11.7,
            )
        )

        self.assertEqual(
            buffer.calls[0][2],
            {
                '/ebimu/imu_0/mag/magnetic_field/x': 0.1,
                '/ebimu/imu_0/mag/magnetic_field/y': 0.2,
                '/ebimu/imu_0/mag/magnetic_field/z': 0.3,
            },
        )
        self.assertEqual(
            buffer.calls[1][2],
            {'/ebimu/imu_0/battery/voltage': 11.7},
        )

    def test_zero_or_missing_header_uses_injected_receipt_time(self):
        profile = make_profile(
            indices=(0,),
            orientation=False,
            angular_velocity=False,
            linear_acceleration=False,
            magnetic_field=False,
        )
        _, node, buffer = self.make_collector(profile)
        subscription = node.created[0]

        subscription.callback(
            SimpleNamespace(
                header=SimpleNamespace(stamp=stamp()),
                voltage=12.0,
            )
        )
        subscription.callback(SimpleNamespace(voltage=11.9))

        self.assertEqual([call[1] for call in buffer.calls], [99.25, 99.25])

    def test_selected_source_topics_keep_profile_and_suffix_order(self):
        collector, _, _ = self.make_collector(make_profile(indices=(8, 3, 1)))

        topics = collector.source_topics_for_indices((1, 8))

        self.assertEqual(
            topics,
            (
                '/ebimu/imu_8/data',
                '/ebimu/imu_8/mag',
                '/ebimu/imu_8/battery',
                '/ebimu/imu_1/data',
                '/ebimu/imu_1/mag',
                '/ebimu/imu_1/battery',
            ),
        )

    def test_disabled_groups_remove_unneeded_sources_and_fields(self):
        profile = make_profile(
            indices=(2,),
            orientation=False,
            linear_acceleration=False,
            magnetic_field=False,
            battery_voltage=False,
        )
        bindings = build_source_bindings(profile)
        collector, node, buffer = self.make_collector(profile)

        self.assertEqual(len(bindings), 1)
        self.assertEqual(collector.subscription_count, 1)
        node.created[0].callback(imu_message(1, 0))
        self.assertEqual(
            tuple(buffer.calls[0][2]),
            (
                '/ebimu/imu_2/data/angular_velocity/x',
                '/ebimu/imu_2/data/angular_velocity/y',
                '/ebimu/imu_2/data/angular_velocity/z',
            ),
        )

    def test_invalid_message_is_dropped_and_optionally_warned(self):
        warnings = []
        profile = make_profile(
            indices=(0,),
            orientation=False,
            angular_velocity=False,
            linear_acceleration=False,
            magnetic_field=False,
        )
        _, node, buffer = self.make_collector(profile, warn=warnings.append)

        node.created[0].callback(
            SimpleNamespace(
                header=SimpleNamespace(stamp=stamp(1, 0)),
                voltage=float('nan'),
            )
        )

        self.assertEqual(buffer.calls, [])
        self.assertEqual(len(warnings), 1)
        self.assertIn('/ebimu/imu_0/battery', warnings[0])

    def test_close_is_idempotent_and_constructor_failure_cleans_up(self):
        collector, node, _ = self.make_collector(make_profile(indices=(0,)))

        collector.close()
        collector.close()

        self.assertEqual(collector.subscription_count, 0)
        self.assertEqual(node.destroyed, node.created)

        failing_node = FakeNode(fail_topic='/ebimu/imu_0/mag')
        with self.assertRaises(RuntimeError):
            self.make_collector(
                make_profile(indices=(0,)),
                node=failing_node,
            )
        self.assertEqual(failing_node.destroyed, failing_node.created)

    def test_missing_injected_type_fails_before_creating_subscriptions(self):
        node = FakeNode()

        with self.assertRaisesRegex(ValueError, 'MagneticField'):
            self.make_collector(
                make_profile(indices=(0,)),
                node=node,
                message_types={
                    'sensor_msgs/msg/Imu': object(),
                    'sensor_msgs/msg/BatteryState': object(),
                },
            )

        self.assertEqual(node.created, [])


if __name__ == '__main__':
    unittest.main()
