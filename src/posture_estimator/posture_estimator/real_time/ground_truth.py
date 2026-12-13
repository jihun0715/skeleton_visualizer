"""Match optional visualization targets to an already predicted frame."""

from collections import deque

import numpy as np

from dataset_forming.topics import parse_topic
from ..transforms import normalize_pose_yaw


ANCHORS = {"Pelvis", "LThigh", "RThigh"}


def find_gt_topics(graph, names, requested_group):
    groups = {}
    for topic, types in sorted(graph):
        if "geometry_msgs/msg/PoseStamped" not in types:
            continue
        parsed = parse_topic(topic)
        if parsed and parsed.segment in names and requested_group in (None, parsed.group):
            groups.setdefault(parsed.group, {}).setdefault(parsed.segment, topic)
    candidates = [group for group, topics in groups.items() if ANCHORS.issubset(topics)]
    if not candidates:
        return None, {}
    group = min(candidates, key=lambda group: (-len(groups[group]), not group.endswith("_dynamic"), group))
    return group, groups[group]


class GroundTruth:
    def __init__(self, names, tolerance_ns, scale):
        self.names = names
        self.tolerance_ns = tolerance_ns
        self.scale = scale
        self.samples = {name: deque(maxlen=256) for name in names}

    def clear(self):
        for stream in self.samples.values():
            stream.clear()

    def append(self, name, stamp, frame, xyz):
        stream = self.samples[name]
        if stream and stamp < stream[-1][0]:
            stream.clear()
        if stream and stamp == stream[-1][0]:
            stream.pop()
        stream.append((stamp, frame, xyz))

    def match(self, stamp):
        nearest = {}
        for name, stream in self.samples.items():
            for item in reversed(stream):
                delta = item[0] - stamp
                if delta < -self.tolerance_ns:
                    break
                if delta <= self.tolerance_ns and (
                    name not in nearest or abs(delta) < abs(nearest[name][0] - stamp)
                ):
                    nearest[name] = item
                if delta <= 0:
                    break
        if not ANCHORS.issubset(nearest):
            return None
        frame = nearest["Pelvis"][1]
        available = [name for name in self.names if name in nearest
                     and nearest[name][1] == frame and np.isfinite(nearest[name][2]).all()]
        if not ANCHORS.issubset(available):
            return None
        points = np.array([nearest[name][2] for name in available], dtype=float) * self.scale
        try:
            return available, normalize_pose_yaw(points[None], available)[0]
        except ValueError:
            # Coincident thigh origins do not define a heading.
            return None
