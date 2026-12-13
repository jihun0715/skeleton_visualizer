"""Display predicted and time-matched mocap segment origins in RViz."""

from functools import partial

from geometry_msgs.msg import Point, PoseStamped
from rclpy.clock import Clock, ClockType
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from visualization_msgs.msg import Marker, MarkerArray

from ..skeleton import skeleton_edges
from .ground_truth import find_gt_topics, GroundTruth


COLORS = {"prediction": (1.0, 0.45, 0.05), "gt": (0.15, 0.55, 1.0)}


def skeleton_markers(header, layer, names=(), points=()):
    result = []
    for marker_id, kind in enumerate((Marker.SPHERE_LIST, Marker.LINE_LIST)):
        marker = Marker()
        marker.header = header
        marker.ns, marker.id, marker.type = layer, marker_id, kind
        marker.pose.orientation.w = 1.0
        if not names:
            marker.action = Marker.DELETE
        else:
            marker.action = Marker.ADD
            marker.color.r, marker.color.g, marker.color.b = COLORS[layer]
            marker.color.a = 0.85
            if kind == Marker.SPHERE_LIST:
                diameter = 0.045 if layer == "prediction" else 0.032
                marker.scale.x = marker.scale.y = marker.scale.z = diameter
                marker.points = list(points)
            else:
                marker.scale.x = 0.016 if layer == "prediction" else 0.010
                marker.points = [points[i] for edge in skeleton_edges(names) for i in edge]
        result.append(marker)
    return result


class SkeletonDisplay:
    def __init__(self, node, settings, schema):
        self.node = node
        self.settings = settings
        self.names = schema["segment_names"]
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = node.create_publisher(MarkerArray, settings.markers_topic, qos)
        self.subs = {}
        self.header = None
        self.prediction_markers = []
        self.dirty = False
        self.gt = None
        if settings.rviz_mode == "auto":
            features = schema["feature_config"]
            scale = {"meter": 1., "centimeter": .01, "millimeter": .001}[features["mocap_position_unit"]]
            self.gt = GroundTruth(self.names, round(settings.gt_tolerance_seconds * 1e9), scale)
            self.gt_offset = round(features["mocap_time_offset_seconds"] * 1e9)
            steady = Clock(clock_type=ClockType.STEADY_TIME)
            node.create_timer(0.5, self.discover, clock=steady)
            # Late GT may still complete the displayed pose after IMU playback stops.
            node.create_timer(0.04, self.refresh_gt, clock=steady)
            self.discover()

    def discover(self):
        group, topics = find_gt_topics(self.node.get_topic_names_and_types(), self.names, self.settings.gt_group)
        if topics == {name: topic for name, (topic, _) in self.subs.items()}:
            return
        for _, subscription in self.subs.values():
            self.node.destroy_subscription(subscription)
        self.subs.clear()
        # Keep the last comparable frame visible when bag playback ends.
        if topics:
            self.gt.clear()
        self.dirty = True
        for name, topic in topics.items():
            sub = self.node.create_subscription(PoseStamped, topic, partial(self.receive, name), qos_profile_sensor_data)
            self.subs[name] = topic, sub
        if group:
            self.node.get_logger().info(f"RViz mocap comparison: {group} ({len(topics)} segments)")

    def receive(self, name, msg):
        stamp = self.node.message_stamp_ns(msg)
        if stamp > 0:
            p = msg.pose.position
            self.gt.append(name, stamp + self.gt_offset, msg.header.frame_id, (p.x, p.y, p.z))
            self.dirty = True

    def gt_markers(self):
        self.dirty = False
        stamp = self.header.stamp
        match = self.gt.match(stamp.sec * 10**9 + stamp.nanosec) if self.gt else None
        if match is None:
            return skeleton_markers(self.header, "gt")
        names, xyz = match
        points = [Point(x=x, y=y, z=z) for x, y, z in xyz.tolist()]
        return skeleton_markers(self.header, "gt", names, points)

    def refresh_gt(self):
        if self.dirty and self.header is not None:
            self.publish_frame()

    def publish_frame(self):
        self.pub.publish(MarkerArray(markers=self.prediction_markers + self.gt_markers()))

    def show(self, pose):
        self.header = pose.header
        points = [p.position for p in pose.poses]
        self.prediction_markers = skeleton_markers(self.header, "prediction", self.names, points)
        self.publish_frame()

    def reset(self):
        if self.gt:
            self.gt.clear()
        if self.header is not None:
            markers = skeleton_markers(self.header, "prediction") + skeleton_markers(self.header, "gt")
            self.pub.publish(MarkerArray(markers=markers))
        self.header = None
        self.prediction_markers = []
