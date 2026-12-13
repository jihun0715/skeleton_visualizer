"""ROS/PyTorch integration test with local topics and a small generated checkpoint."""

from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import time
import unittest
from uuid import uuid4

import numpy as np


@unittest.skipUnless(all(find_spec(p) for p in ("torch", "rclpy", "scipy")), "needs ROS 2, SciPy and PyTorch")
class NodeTests(unittest.TestCase):
    def test_published_frame_matches_checkpoint_forward(self):
        import rclpy
        import torch
        from geometry_msgs.msg import PoseArray, PoseStamped
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from scipy.spatial.transform import Rotation
        from sensor_msgs.msg import Imu
        from std_msgs.msg import String
        from visualization_msgs.msg import Marker, MarkerArray

        from ..data import IMU_NAMES
        from ..imu import EULER_CONVENTION, INPUT_LAYOUT, input_columns
        from ..labels import TASK_SCHEMA
        from ..model import ModelConfig, PoseEstimator
        from ..runtime import load_checkpoint
        from ..transforms import TARGET_TRANSFORM
        from ..trunk import TRUNK_DEFINITION
        from .config import Settings
        from .node import PostureNode

        prefix = "/posture_test_" + uuid4().hex
        topics = {name: f"{prefix}/{name}" for name in IMU_NAMES}
        model_cfg = ModelConfig(num_segments=4, embedding_size=8, hidden_size=8, num_layers=1, dropout=0)
        schema = dict(window_frames=5, sample_rate_hz=50., imu_names=list(IMU_NAMES), imu_orientation="none",
                      feature_config=dict(imu_acc_scale_to_mps2=1., feature_acc_divisor=30.,
                                          imu_time_offset_seconds=0., time_source="header",
                                          mocap_position_unit="millimeter", mocap_time_offset_seconds=0.),
                      segment_names=["Pelvis", "Trunk", "LThigh", "RThigh"], schema_version=3,
                      stored_input_dim=36, input_dim=24, input_columns=input_columns("none").tolist(),
                      input_layout=INPUT_LAYOUT, imu_euler_convention=EULER_CONVENTION,
                      trunk_definition=TRUNK_DEFINITION, target_transform=TARGET_TRANSFORM)
        reference = PoseEstimator(model_cfg).eval()
        features = np.zeros((5, 4, 6), dtype=np.float32)
        for i in range(5):
            features[i, :, 0] = (i + np.arange(4)) / 30
            features[i, :, 4] = np.arange(4)
        with torch.inference_mode():
            expected = reference(torch.from_numpy(features.reshape(1, 5, 24)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            torch.save(dict(format_version=4, epoch=1, model_config=model_cfg.to_dict(),
                            model_state=reference.state_dict(), schema=schema, task_schema=TASK_SCHEMA,
                            train_config={"imu_orientation": "none"}), path)
            ckpt, model = load_checkpoint(path)
            settings = Settings(path, "cpu", topics, 1, "header", .1, True,
                                prefix + "/pose", prefix + "/heads", markers_topic=prefix + "/markers",
                                gt_group=prefix + "/Body0_dynamic")
        rclpy.init(args=[])
        self.addCleanup(rclpy.shutdown)
        peer = rclpy.create_node("posture_test_peer")
        self.addCleanup(peer.destroy_node)
        node = PostureNode(settings, ckpt["schema"], model.eval(), torch.device("cpu"))
        self.addCleanup(node.destroy_node)
        executor = SingleThreadedExecutor()
        self.addCleanup(executor.shutdown)
        executor.add_node(peer)
        executor.add_node(node)
        poses, heads, displays = [], [], []
        peer.create_subscription(PoseArray, settings.pose_topic, poses.append, 10)
        peer.create_subscription(String, settings.heads_topic, heads.append, 10)
        peer.create_subscription(MarkerArray, settings.markers_topic, displays.append, 10)
        pubs = [peer.create_publisher(Imu, topic, qos_profile_sensor_data) for topic in topics.values()]

        def wait_for(predicate):
            deadline = time.monotonic() + 15
            while not predicate() and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=.02)
            self.assertTrue(predicate())

        wait_for(lambda: all(p.get_subscription_count() for p in [*pubs, node.pose_pub, node.heads_pub, node.display.pub]))
        for i in range(5):
            for sensor, pub in enumerate(pubs):
                msg = Imu()
                msg.header.stamp.sec = 1
                msg.header.stamp.nanosec = i * 20_000_000
                msg.linear_acceleration.x = float(i + sensor)
                msg.angular_velocity.y = float(sensor)
                pub.publish(msg)
                executor.spin_once(timeout_sec=.02)
        wait_for(lambda: bool(poses and heads and displays))
        markers = {(m.ns, m.type): m for m in displays[-1].markers}
        self.assertEqual(len(markers["prediction", Marker.SPHERE_LIST].points), 4)
        self.assertEqual(len(markers["prediction", Marker.LINE_LIST].points), 6)
        self.assertEqual(markers["gt", Marker.LINE_LIST].action, Marker.DELETE)
        pose = poses[0]
        report = json.loads(heads[0].data)
        self.assertEqual(report["window_start_ns"], 1_000_000_000)
        self.assertEqual(report["stamp_ns"], 1_080_000_000)
        self.assertEqual(report["stamp_ns"], pose.header.stamp.sec * 10**9 + pose.header.stamp.nanosec)
        self.assertEqual(report["segment_names"], schema["segment_names"])
        xyz = [[p.position.x, p.position.y, p.position.z] for p in pose.poses]
        quats = [[p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w] for p in pose.poses]
        np.testing.assert_allclose(xyz, expected["pose"][0, -1], atol=1e-5)
        np.testing.assert_allclose(Rotation.from_quat(quats).as_matrix(), expected["orientation"][0, -1], atol=1e-5)
        np.testing.assert_allclose([report["trunk_height_m"], *report["trunk_velocity_body_mps"]],
                                   expected["trunk_motion"][0, -1], atol=1e-5)
        arrow = markers["prediction/velocity", Marker.ARROW]
        trunk_xyz = np.array(xyz[1])
        rotation = expected["orientation"][0, -1, 1].numpy()
        start, end = [[p.x, p.y, p.z] for p in arrow.points]
        np.testing.assert_allclose(start, trunk_xyz)
        np.testing.assert_allclose(end, trunk_xyz + .25 * (rotation @ report["trunk_velocity_body_mps"]), atol=1e-5)
        floor = markers["prediction/floor", Marker.CUBE]
        self.assertAlmostEqual(floor.pose.position.z + floor.scale.z / 2, trunk_xyz[2] - report["trunk_height_m"])
        np.testing.assert_allclose(list(report["balance_probabilities"].values()),
                                   expected["balance_logits"][0].softmax(-1), atol=1e-5)
        self.assertAlmostEqual(report["energy"], expected["energy"].item(), places=4)

        # GT publishers can appear after inference has finished. Match to the displayed timestamp.
        gt_pubs = [peer.create_publisher(PoseStamped, f"{settings.gt_group}_{name}/pose", qos_profile_sensor_data)
                   for name in schema["segment_names"]]
        wait_for(lambda: all(p.get_subscription_count() for p in gt_pubs))
        for pub, xyz_mm in zip(gt_pubs, [(0.,0.,900.), (0.,0.,1300.), (0.,100.,850.), (0.,-100.,850.)]):
            gt = PoseStamped()
            gt.header.stamp = pose.header.stamp
            gt.header.frame_id = "world"
            gt.pose.position.x, gt.pose.position.y, gt.pose.position.z = xyz_mm
            pub.publish(gt)
        wait_for(lambda: any(m.ns == "gt" and m.type == Marker.LINE_LIST and len(m.points) == 6
                             for m in displays[-1].markers))
        gt_markers = {m.ns: m for m in displays[-1].markers}
        self.assertEqual(gt_markers["gt/velocity"].action, Marker.DELETE)
        self.assertAlmostEqual(gt_markers["gt/floor"].pose.position.z, -.9)
        # Keep the same displayed prediction; a late second position gives GT velocity.
        gt = PoseStamped()
        gt.header.frame_id = "world"
        gt.header.stamp.sec, gt.header.stamp.nanosec = 1, 100_000_000
        gt.pose.position.x, gt.pose.position.z = 20., 1300.
        gt_pubs[1].publish(gt)
        wait_for(lambda: any(m.ns == "gt/velocity" and m.action == Marker.ADD for m in displays[-1].markers))
        arrow = next(m for m in displays[-1].markers if m.ns == "gt/velocity")
        self.assertAlmostEqual(arrow.points[1].x - arrow.points[0].x, .25)
        self.assertEqual(len(poses), 1)
