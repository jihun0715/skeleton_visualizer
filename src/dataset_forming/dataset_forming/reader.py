"""Read standard CDR messages directly; no ROS node, playback or source writes."""

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import Config
from .topics import parse_topic


@dataclass
class Stream:
    kind: str
    recorded: list[int] = field(default_factory=list)
    header: list[int] = field(default_factory=list)
    vectors: list = field(default_factory=list)
    quaternions: list = field(default_factory=list)
    gyro: list = field(default_factory=list)
    frames: set[str] = field(default_factory=set)
    invalid_messages: int = 0
    unavailable_orientation_indices: list[int] = field(default_factory=list)
    unavailable_acceleration_indices: list[int] = field(default_factory=list)
    unavailable_gyro_indices: list[int] = field(default_factory=list)

    def append(self, message, recorded_ns: int):
        stamp = message.header.stamp
        self.recorded.append(int(recorded_ns))
        self.header.append(int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec))
        self.frames.add(str(message.header.frame_id))
        if self.kind == 'imu':
            value, quat = message.linear_acceleration, message.orientation
            self.vectors.append([value.x, value.y, value.z])
            self.quaternions.append([quat.x, quat.y, quat.z, quat.w])
            gyro = message.angular_velocity
            self.gyro.append([gyro.x, gyro.y, gyro.z])
            # Keep raw values for diagnostics; apply the covariance policy in arrays().
            index = len(self.recorded) - 1
            if message.orientation_covariance[0] == -1:
                self.unavailable_orientation_indices.append(index)
            if message.linear_acceleration_covariance[0] == -1:
                self.unavailable_acceleration_indices.append(index)
            if message.angular_velocity_covariance[0] == -1:
                self.unavailable_gyro_indices.append(index)
        else:
            value, quat = message.pose.position, message.pose.orientation
            self.vectors.append([value.x, value.y, value.z])
            self.quaternions.append([quat.x, quat.y, quat.z, quat.w])

    def arrays(self, config: Config):
        if len(self.recorded) < 2:
            raise ValueError('유효한 메시지가 2개 미만입니다.')
        if len(self.frames) > 1:
            raise ValueError(f'한 토픽 안에서 frame_id가 변경됩니다: {sorted(self.frames)}')
        times = np.asarray(self.header if config.time_source == 'header' else self.recorded, dtype=np.int64)
        if config.time_source == 'header' and (np.any(times <= 0) or np.any(np.diff(times) < 0)):
            raise ValueError('header timestamp가 0이거나 역행합니다. 시계 동기화를 확인하세요.')
        offset = config.imu_time_offset_seconds if self.kind == 'imu' else config.mocap_time_offset_seconds
        times = times + round(offset * 1e9)
        # Last sample wins for an identical timestamp; retain invalid samples as barriers.
        order = np.argsort(times, kind='stable')
        order = order[np.r_[times[order][1:] != times[order][:-1], True]]
        if len(order) < 2:
            raise ValueError('서로 다른 timestamp가 2개 미만입니다.')
        vectors = np.array(self.vectors, dtype=np.float64)
        quat = np.array(self.quaternions, dtype=np.float64)
        gyro = np.array(self.gyro, dtype=np.float64) if self.kind == 'imu' else None
        if self.kind == 'imu' and not config.ignore_imu_covariance:
            vectors[self.unavailable_acceleration_indices] = np.nan
            quat[self.unavailable_orientation_indices] = np.nan
            gyro[self.unavailable_gyro_indices] = np.nan
        vectors, quat = vectors[order], quat[order]
        norm = np.linalg.norm(quat, axis=1)
        good = np.isfinite(quat).all(axis=1) & (norm > 1e-8)
        quat[good] /= norm[good, None]
        quat[~good] = np.nan
        gyro = gyro[order] if gyro is not None else None
        return times[order], vectors, quat, gyro

    def diagnostics(self):
        times = np.asarray(self.recorded, dtype=np.int64)
        header = np.asarray(self.header, dtype=np.int64)
        dt = np.diff(times) / 1e9
        good = header > 0
        vectors = np.asarray(self.vectors, dtype=float).reshape(-1, 3)
        quats = np.asarray(self.quaternions, dtype=float).reshape(-1, 4)
        invalid_quats = ~np.isfinite(quats).all(axis=1) | (np.linalg.norm(quats, axis=1) <= 1e-8)
        return {
            'messages': len(times), 'invalid_messages': self.invalid_messages,
            'frame_ids': sorted(self.frames),
            'median_rate_hz': float(1 / np.median(dt[dt > 0])) if np.any(dt > 0) else None,
            'max_recorded_gap_seconds': float(dt.max()) if len(dt) else None,
            'zero_header_stamps': int((~good).sum()),
            'header_backward_steps': int((np.diff(header) < 0).sum()),
            'invalid_vector_samples': int((~np.isfinite(vectors).all(axis=1)).sum()),
            'invalid_quaternion_samples': int(invalid_quats.sum()),
            'unavailable_orientation_count': len(self.unavailable_orientation_indices),
            'unavailable_acceleration_count': len(self.unavailable_acceleration_indices),
            'unavailable_gyro_count': len(self.unavailable_gyro_indices),
            'median_recorded_minus_header_seconds': (
                float(np.median((times[good] - header[good]) / 1e9)) if good.any() else None
            ),
        }


@dataclass
class Bag:
    imu: dict[str, Stream]
    groups: dict[str, dict[str, str]]
    poses: dict[str, Stream]
    topic_counts: dict[str, int]
    warnings: list[str]


def read_bag(path: Path, config: Config) -> Bag:
    try:
        from rosbags.highlevel import AnyReader
        from rosbags.typesys import Stores, get_typestore
    except ImportError as error:
        raise RuntimeError('rosbags가 필요합니다. 실행 Python에 pip install "rosbags>=0.10.11,<0.12" 하세요.') from error

    imu, poses, groups, counts = {}, {}, defaultdict(dict), defaultdict(int)
    warnings = []
    # Imu/PoseStamped schemas are shared by Humble and Jazzy. Embedded definitions take priority.
    with AnyReader([path], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as reader:
        wanted = []
        for connection in reader.connections:
            name = connection.topic
            counts[name] += int(connection.msgcount)
            key = parse_topic(name)
            if name in config.imu_topics:
                if connection.msgtype != 'sensor_msgs/msg/Imu':
                    raise ValueError(f'{name}: sensor_msgs/msg/Imu 타입이 아닙니다.')
                imu.setdefault(name, Stream('imu'))
            elif key and key.segment in config.target_segments and connection.msgcount > 0:
                if config.mocap_group and key.group != config.mocap_group:
                    continue
                if connection.msgtype != 'geometry_msgs/msg/PoseStamped':
                    continue
                prior = groups[key.group].get(key.segment)
                if prior is not None and prior != name:
                    raise ValueError(f'{key.group}: {key.segment}에 여러 토픽이 매칭됩니다: {prior}, {name}')
                groups[key.group][key.segment] = name
                poses.setdefault(name, Stream('pose'))
            else:
                continue
            wanted.append(connection)
        missing = [name for name in config.imu_topics if counts[name] == 0]
        if missing:
            raise ValueError(f'필수 IMU 메시지가 없습니다: {missing}')
        if not groups:
            raise ValueError('메시지가 있는 BodyN_static/dynamic mocap 그룹이 없습니다.')
        seen = defaultdict(int)
        for connection, recorded_ns, payload in reader.messages(connections=wanted):
            seen[connection.topic] += 1
            stream = imu.get(connection.topic) or poses[connection.topic]
            try:
                message = reader.deserialize(payload, connection.msgtype)
            except Exception as error:
                # Malformed bytes may hide short failures from the interpolator: reject this bag.
                raise ValueError(f'{connection.topic}: 메시지 역직렬화 실패') from error
            stream.append(message, recorded_ns)
        for name in set(imu) | set(poses):
            if seen[name] != counts[name]:
                raise ValueError(f'{name}: metadata {counts[name]}개, 실제 {seen[name]}개. split 파일을 확인하세요.')
    return Bag(imu, dict(groups), poses, dict(counts), warnings)
