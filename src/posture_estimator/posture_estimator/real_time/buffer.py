"""Resample a bounded history of asynchronous IMU messages on the training grid."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from dataset_forming.alignment import interpolate, quaternion_matrix
from ..imu import matrix_to_rpy


@dataclass
class Window:
    start_ns: int
    end_ns: int
    features: np.ndarray


def imu_sample(message, use_tilt, ignore_covariance):
    """One local [acc, gyro, optional normalized xyzw] sensor sample."""
    acc = message.linear_acceleration
    gyro = message.angular_velocity
    values = [acc.x, acc.y, acc.z, gyro.x, gyro.y, gyro.z]
    if not ignore_covariance:
        if message.linear_acceleration_covariance[0] == -1:
            values[:3] = [np.nan] * 3
        if message.angular_velocity_covariance[0] == -1:
            values[3:6] = [np.nan] * 3
    if use_tilt:
        q = message.orientation
        quat = np.array([q.x, q.y, q.z, q.w], dtype=float)
        norm = np.linalg.norm(quat)
        available = ignore_covariance or message.orientation_covariance[0] != -1
        if available and np.isfinite(norm) and norm > 1e-8:
            quat /= norm
        else:
            quat.fill(np.nan)
        values.extend(quat)
    return np.array(values, dtype=float)


class ImuWindowBuffer:
    def __init__(self, schema, stride_frames, max_gap_seconds):
        self.window_frames = schema["window_frames"]
        self.period_ns = 1e9 / schema["sample_rate_hz"]
        self.use_tilt = schema["imu_orientation"] == "no_yaw"
        self.gap_ns = round(max_gap_seconds * 1e9)
        self.stride = stride_frames
        feature_config = schema["feature_config"]
        self.acc_scale = feature_config["imu_acc_scale_to_mps2"]
        self.acc_divisor = feature_config["feature_acc_divisor"]
        self.offset_ns = round(feature_config["imu_time_offset_seconds"] * 1e9)
        self.raw = [deque() for _ in schema["imu_names"]]
        self.frames = deque(maxlen=self.window_frames)
        self.generation = 0
        self.reset()

    def reset(self):
        for samples in self.raw:
            samples.clear()
        self.frames.clear()
        self.generation += 1
        self.origin = None
        self.next_index = 0
        self.valid_count = 0

    def push(self, sensor, stamp_ns, sample):
        """Return the newest due window. Rewinds never mix two passes through a bag."""
        stamp_ns += self.offset_ns
        samples = self.raw[sensor]
        if samples and stamp_ns < samples[-1][0]:
            self.reset()
        if samples and stamp_ns - samples[-1][0] > self.gap_ns:
            # No interpolation across this break, including a seek far into a bag.
            samples.clear()
        if samples and stamp_ns == samples[-1][0]:
            samples.pop()
        samples.append((stamp_ns, sample))
        # Bound raw history even if one subscription never starts or stops transmitting.
        cutoff = stamp_ns - max(2 * self.gap_ns, round(2 * self.period_ns))
        while len(samples) > 1 and samples[1][0] <= cutoff:
            samples.popleft()
        if not all(self.raw):
            return None

        first = max(stream[0][0] for stream in self.raw)
        last = min(stream[-1][0] for stream in self.raw)
        if self.origin is None:
            self.origin = first
        next_ns = self.origin + round(self.next_index * self.period_ns)
        if first > next_ns:
            # Some required history has expired. Start a new contiguous window.
            self.frames.clear()
            self.valid_count = 0
            self.origin = first
            self.next_index = 0
            next_ns = first
        if next_ns > last:
            return None
        stop = int((last - self.origin) / self.period_ns) + 2
        grid = self.origin + np.rint(np.arange(self.next_index, stop) * self.period_ns).astype(np.int64)
        grid = grid[grid <= last]
        self.next_index += len(grid)
        features = []
        for stream in self.raw:
            # Retain the immediate predecessor for the next interpolation.
            while len(stream) > 1 and stream[1][0] <= grid[0]:
                stream.popleft()
            times = np.fromiter((t for t, _ in stream), dtype=np.int64)
            raw = np.stack([v for _, v in stream])
            local, _ = interpolate(times, raw[:, :6], grid, self.gap_ns)
            local[:, :3] *= self.acc_scale
            local[:, :3] /= self.acc_divisor
            if self.use_tilt:
                quat, _ = interpolate(times, raw[:, 6:], grid, self.gap_ns, quaternion=True)
                tilt = matrix_to_rpy(quaternion_matrix(quat))[..., :2]
                local = np.concatenate((local, tilt), axis=1)
            features.append(local)
        newest = None
        for t, row in zip(grid, np.concatenate(features, axis=1).astype(np.float32)):
            if not np.isfinite(row).all():
                self.frames.clear()
                self.valid_count = 0
                newest = None
                continue
            self.frames.append((int(t), row))
            self.valid_count += 1
            if len(self.frames) == self.window_frames and (self.valid_count - self.window_frames) % self.stride == 0:
                newest = Window(self.frames[0][0], int(t), np.stack([v for _, v in self.frames]))
        return newest
