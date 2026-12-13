"""Match optional visualization targets to an already predicted frame."""

from collections import deque
from bisect import bisect_left
from dataclasses import dataclass

import numpy as np

from dataset_forming.topics import parse_topic
from ..transforms import normalize_pose_yaw


ANCHORS = {"Pelvis", "LThigh", "RThigh"}


@dataclass
class MatchedFrame:
    names: list[str]
    positions: np.ndarray  # pelvis-relative, yaw-normalized (m)
    trunk_height_m: float | None
    trunk_velocity: np.ndarray | None  # yaw-normalized display axes (m/s)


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
    def __init__(self, names, tolerance_ns, scale, max_gap_ns=100_000_000):
        self.names = names
        self.tolerance_ns = tolerance_ns
        self.scale = scale
        self.max_gap_ns = max_gap_ns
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
        frame = self.match_frame(stamp)
        return (frame.names, frame.positions) if frame is not None else None

    def _world_velocity(self, sample):
        """Differentiate world Trunk positions adjacent to the selected mocap sample."""
        stream = self.samples["Trunk"]
        stamp, frame_id, _ = sample
        i = bisect_left(stream, stamp, key=lambda item: item[0])
        times, points = [], []
        for j in range(max(0, i - 1), min(len(stream), i + 2)):
            t, frame, point = stream[j]
            if frame == frame_id and abs(t - stamp) <= self.max_gap_ns and np.isfinite(point).all():
                times.append((t - stamp) * 1e-9)
                points.append(point)
        if len(points) < 2:
            return None
        # Nonuniform central difference with both neighbors; one-sided at a run boundary.
        return np.gradient(np.asarray(points) * self.scale, times, axis=0)[times.index(0.)]

    def match_frame(self, stamp):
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
            positions, yaw = normalize_pose_yaw(points[None], available, return_transform=True)
        except ValueError:
            # Coincident thigh origins do not define a heading.
            return None
        height, velocity = None, None
        if "Trunk" in available:
            trunk = nearest["Trunk"]
            height = trunk[2][2] * self.scale  # mocap floor is world z=0
            world_velocity = self._world_velocity(trunk)
            if world_velocity is not None:
                velocity = yaw[0] @ world_velocity
        return MatchedFrame(available, positions[0], height, velocity)
