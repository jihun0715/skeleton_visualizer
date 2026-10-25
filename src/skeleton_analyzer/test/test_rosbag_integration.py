"""Creates tiny real SQLite/MCAP bags on ROS hosts; skipped on non-ROS hosts."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

from skeleton_analyzer.analysis import analyze_bag
from skeleton_analyzer.bag_reader import read_bag
from skeleton_analyzer.discovery import discover_bags


HAS_ROS = (importlib.util.find_spec('rosbag2_py') is not None and
           importlib.util.find_spec('yaml') is not None)


@unittest.skipUnless(HAS_ROS, 'ROS 2 / PyYAML unavailable; run this test on the Ubuntu ROS host')
class RosbagIntegrationTests(unittest.TestCase):
    def check_storage(self, storage):
        import rosbag2_py
        from geometry_msgs.msg import PoseStamped
        from rclpy.serialization import serialize_message

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / 'recording'
            writer = rosbag2_py.SequentialWriter()
            writer.open(rosbag2_py.StorageOptions(uri=str(path), storage_id=storage),
                        rosbag2_py.ConverterOptions('', ''))
            topics = ['/vrpn_mocap/Body1_dynamic_Trunk/pose',
                      '/vrpn_mocap/Body1_dynamic_L_Hand/pose', '/unrelated/pose']
            for number, name in enumerate(topics):
                fields = dict(name=name, type='geometry_msgs/msg/PoseStamped',
                              serialization_format='cdr')
                try:
                    metadata = rosbag2_py.TopicMetadata(id=number, **fields)
                except TypeError:  # Older ROS 2 releases did not expose topic id.
                    metadata = rosbag2_py.TopicMetadata(**fields)
                writer.create_topic(metadata)
            message = PoseStamped()
            message.header.frame_id = 'world'
            message.header.stamp.sec = 123  # Deliberately unrelated to recorded time.
            message.pose.position.x = 1000.0
            message.pose.position.y = 2000.0
            message.pose.orientation.w = 1.0
            payload = serialize_message(message)
            for index in range(101):
                timestamp = 1_790_000_000_000_000_000 + index * 100_000_000
                writer.write(topics[0], payload, timestamp)
                writer.write(topics[2], payload, timestamp)
                if not 30 <= index < 40:
                    writer.write(topics[1], payload, timestamp)
            if hasattr(writer, 'close'):
                writer.close()
            del writer
            before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in path.rglob('*') if p.is_file()}
            self.assertEqual(discover_bags(root), [path])
            result = analyze_bag(read_bag(path), 0.001)
            after = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in path.rglob('*') if p.is_file()}
            self.assertEqual(before, after, 'Reading must not modify the source bag')
            self.assertEqual(len(result['topics']), 2)
            rows = {row['topic']: row for row in result['topics']}
            self.assertAlmostEqual(rows[topics[1]]['normal_percent'], 90)
            self.assertAlmostEqual(rows[topics[1]]['normal_hz'], 10)
            self.assertEqual(len(result['events']), 1)
            self.assertEqual(result['events'][0]['x_m'], 1)
            self.assertEqual(result['events'][0]['start_s'], 3)

    def test_sqlite3(self):
        self.check_storage('sqlite3')

    def test_mcap(self):
        self.check_storage('mcap')


if __name__ == '__main__':
    unittest.main()
