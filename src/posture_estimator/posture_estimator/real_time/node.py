"""ROS 2 subscriber and publisher for the existing multi-head model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Imu
from std_msgs.msg import String
import torch

from ..labels import BALANCE_CLASSES
from ..runtime import load_checkpoint, resolve_device
from .buffer import ImuWindowBuffer, imu_sample
from .config import DEFAULT_CONFIG, load_settings


@torch.inference_mode()
def predict(model, device, window, names):
    x = torch.from_numpy(window.features).unsqueeze(0).to(device)
    out = model(x)
    xyz = out["pose"][0, -1].cpu().numpy()
    rotations = out["orientation"][0, -1].cpu().numpy()
    trunk = out["trunk_motion"][0, -1].cpu().tolist()
    balance = out["balance_logits"][0].softmax(-1).cpu().tolist()
    energy = out["energy"][0].item()
    if not all(np.isfinite(value).all() for value in (xyz, rotations, trunk, balance, energy)):
        raise ValueError("Non-finite prediction from posture_estimator")
    quats = Rotation.from_matrix(rotations).as_quat().tolist()
    poses = PoseArray()
    poses.header.frame_id = "posture_pelvis_yaw_normalized"
    poses.header.stamp.sec, poses.header.stamp.nanosec = divmod(window.end_ns, 10**9)
    for position, quat in zip(xyz.tolist(), quats):
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = position
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = quat
        poses.poses.append(pose)
    heads = {
        "stamp_ns": window.end_ns, "window_start_ns": window.start_ns,
        "segment_names": names, "trunk_height_m": trunk[0], "trunk_velocity_body_mps": trunk[1:],
        "balance": BALANCE_CLASSES[int(np.argmax(balance))],
        "balance_probabilities": dict(zip(BALANCE_CLASSES, balance)), "energy": energy,
    }
    return poses, heads


class PostureNode(Node):
    def __init__(self, settings, schema, model, device):
        super().__init__("posture_estimator_real_time")
        self.settings = settings
        self.buffer = ImuWindowBuffer(schema, settings.stride_frames, settings.max_gap_seconds)
        self.run_model = partial(predict, model, device, names=schema["segment_names"])
        self.pose_pub = self.create_publisher(PoseArray, settings.pose_topic, 10)
        self.heads_pub = self.create_publisher(String, settings.heads_topic, 10)
        self.display = None
        if settings.rviz_mode != "off":
            from .rviz import SkeletonDisplay
            self.display = SkeletonDisplay(self, settings, schema)
        for index, name in enumerate(schema["imu_names"]):
            self.create_subscription(Imu, settings.imu_topics[name], partial(self.receive, index),
                                     qos_profile_sensor_data)
        self.pending = None
        self.running = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        # Publish the final window even after the sensors or bag clock stop.
        self.create_timer(0.01, self.dispatch, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(
            f"Listening for {schema['imu_names']} on {[settings.imu_topics[n] for n in schema['imu_names']]}; "
            f"{schema['window_frames']} frames at {schema['sample_rate_hz']} Hz, "
            f"{schema['imu_orientation']} ({schema['input_dim']} inputs), device={device}, "
            f"clock={settings.timestamp_source} (training={schema['feature_config']['time_source']})"
        )

    def message_stamp_ns(self, msg):
        if self.settings.timestamp_source == "header":
            stamp = msg.header.stamp
            return stamp.sec * 10**9 + stamp.nanosec
        return self.get_clock().now().nanoseconds

    def receive(self, index, msg):
        stamp_ns = self.message_stamp_ns(msg)
        if stamp_ns <= 0:
            self.get_logger().warning("No positive IMU timestamp. Check timestamp_source and /clock.",
                                      throttle_duration_sec=5)
            return
        sample = imu_sample(msg, self.buffer.use_tilt, self.settings.ignore_imu_covariance)
        generation = self.buffer.generation
        window = self.buffer.push(index, stamp_ns, sample)
        if generation != self.buffer.generation:
            self.pending = None
            if self.display is not None:
                self.display.reset()
            self.get_logger().warning("IMU time moved backwards. Rebuilding the input window.",
                                      throttle_duration_sec=5)
        if window is not None:
            self.pending = window
            self.dispatch()

    def dispatch(self):
        if self.running is not None:
            if not self.running.done():
                return
            pose, heads = self.running.result()
            if self.running_generation == self.buffer.generation:
                self.pose_pub.publish(pose)
                self.heads_pub.publish(String(data=json.dumps(heads, allow_nan=False)))
                if self.display is not None:
                    self.display.show(pose, heads["trunk_height_m"], heads["trunk_velocity_body_mps"])
            self.running = None
        if self.pending is not None:
            self.running_generation = self.buffer.generation
            self.running = self.pool.submit(self.run_model, self.pending)
            self.pending = None

    def destroy_node(self):
        self.pool.shutdown(wait=True)
        return super().destroy_node()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    settings = load_settings(parser.parse_args(remove_ros_args()[1:]).config)
    checkpoint, model = load_checkpoint(settings.checkpoint)
    device = resolve_device(settings.device)
    model.to(device).eval()
    rclpy.init()
    node = None
    try:
        node = PostureNode(settings, checkpoint["schema"], model, device)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
