from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from skeleton_analyzer.bag_reader import read_bag


class FakeReader:
    def __init__(self, messages, count=None):
        self.messages = list(messages)
        self.count = count if count is not None else len(messages)
        self.closed = False
        self.filter_topics = None

    def open(self, storage, converter):
        self.storage = storage

    def get_metadata(self):
        return SimpleNamespace(
            starting_time=SimpleNamespace(nanoseconds=0),
            duration=SimpleNamespace(nanoseconds=100),
            topics_with_message_count=[SimpleNamespace(
                topic_metadata=SimpleNamespace(
                    name='/Body0_dynamic_Trunk/pose', type='geometry_msgs/msg/PoseStamped',
                    serialization_format='cdr',
                ), message_count=self.count,
            )],
        )

    def set_filter(self, storage_filter):
        self.filter_topics = storage_filter.topics

    def has_next(self):
        return bool(self.messages)

    def read_next(self):
        return self.messages.pop(0)

    def close(self):
        self.closed = True


def ros_modules(reader, deserialize):
    rosbag = ModuleType('rosbag2_py')
    rosbag.SequentialReader = lambda: reader
    rosbag.StorageOptions = SimpleNamespace
    rosbag.ConverterOptions = lambda *_: None
    rosbag.StorageFilter = SimpleNamespace
    geometry = ModuleType('geometry_msgs.msg')
    geometry.PoseStamped = object
    serialization = ModuleType('rclpy.serialization')
    serialization.deserialize_message = deserialize
    return {'rosbag2_py': rosbag, 'geometry_msgs.msg': geometry,
            'rclpy.serialization': serialization}


class ReaderTests(unittest.TestCase):
    def test_uses_recorded_time_and_preserves_invalid_position_topic_event(self):
        name = '/Body0_dynamic_Trunk/pose'
        reader = FakeReader([(name, b'valid', 10), (name, b'bad', 20)])

        def deserialize(payload, _):
            if payload == b'bad':
                raise ValueError('bad payload')
            return SimpleNamespace(
                header=SimpleNamespace(stamp=999999, frame_id='world'),
                pose=SimpleNamespace(position=SimpleNamespace(x=1, y=2, z=3)),
            )

        with patch.dict('sys.modules', ros_modules(reader, deserialize)), \
                patch('skeleton_analyzer.bag_reader.storage_for', return_value='sqlite3'):
            data = read_bag(Path('/bag'))
        self.assertTrue(reader.closed)
        self.assertEqual(reader.filter_topics, [name])
        self.assertEqual(list(data.topics[name].times), [10, 20])
        self.assertEqual(list(data.topics[name].trunk.times), [10])
        self.assertEqual(data.topics[name].trunk.invalid_count, 1)
        self.assertTrue(data.warnings)

    def test_count_mismatch_fails_and_closes_reader(self):
        reader = FakeReader([], count=10)
        with patch.dict('sys.modules', ros_modules(reader, lambda *_: None)), \
                patch('skeleton_analyzer.bag_reader.storage_for', return_value='sqlite3'):
            with self.assertRaisesRegex(ValueError, '메시지 수'):
                read_bag(Path('/bag'))
        self.assertTrue(reader.closed)

    def test_metadata_bounds_violation_not_silently_clamped(self):
        reader = FakeReader([('/Body0_dynamic_Trunk/pose', b'', 101)])
        with patch.dict('sys.modules', ros_modules(reader, lambda *_: None)), \
                patch('skeleton_analyzer.bag_reader.storage_for', return_value='sqlite3'):
            with self.assertRaisesRegex(ValueError, '시간 범위'):
                read_bag(Path('/bag'))
        self.assertTrue(reader.closed)


if __name__ == '__main__':
    unittest.main()
