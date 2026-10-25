"""Explicit dataset conventions; configuration contains no executable expressions."""

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path

import numpy as np


SEGMENTS = (
    'Pelvis', 'Trunk', 'HeadNeck',
    'LUpperArm', 'LForearm', 'LHand', 'RUpperArm', 'RForearm', 'RHand',
    'LThigh', 'LShank', 'LFoot', 'RThigh', 'RShank', 'RFoot',
)
IMU_NAMES = ('LThigh', 'RThigh', 'LShank', 'RShank')


@dataclass
class Config:
    sample_rate_hz: float = 50.0
    window_seconds: float = 1.0
    stride_frames: int = 1
    max_gap_seconds: float = 0.1
    time_source: str = 'recorded'
    imu_time_offset_seconds: float = 0.0
    mocap_time_offset_seconds: float = 0.0
    mocap_position_unit: str = 'millimeter'
    imu_acc_scale_to_mps2: float = 1.0
    ignore_imu_covariance: bool = True
    feature_acc_divisor: float = 30.0
    imu_topics: list[str] = field(default_factory=lambda: [
        f'/ebimu/imu_{i}/data' for i in (1, 2, 3, 4)
    ])
    target_segments: list[str] = field(default_factory=lambda: list(SEGMENTS))
    # None preserves the IMU reference frame; identity is NOT claimed calibration.
    imu_reference_to_mocap: list | None = None
    # Add this vector AFTER rotation, only when measurements are specific force.
    gravity_vector: list[float] | None = None
    mocap_group: str | None = None
    prefer_humble: bool = True

    def validate(self):
        for name in ('sample_rate_hz', 'window_seconds', 'max_gap_seconds',
                     'imu_acc_scale_to_mps2', 'feature_acc_divisor'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not (
                math.isfinite(value) and value > 0
            ):
                raise ValueError(f'{name}: 유한한 양수가 필요합니다.')
        for name in ('imu_time_offset_seconds', 'mocap_time_offset_seconds'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'{name}: 유한한 수가 필요합니다.')
        frames = self.sample_rate_hz * self.window_seconds
        if frames < 2 or not math.isclose(frames, round(frames), abs_tol=1e-8):
            raise ValueError('sample_rate_hz * window_seconds는 2 이상의 정수여야 합니다.')
        if self.sample_rate_hz > 10000:
            raise ValueError('sample_rate_hz는 10000 이하이어야 합니다.')
        if isinstance(self.stride_frames, bool) or not isinstance(self.stride_frames, int) or self.stride_frames < 1:
            raise ValueError('stride_frames는 1 이상의 정수여야 합니다.')
        if self.time_source not in ('recorded', 'header'):
            raise ValueError('time_source: recorded 또는 header')
        if self.mocap_position_unit not in ('meter', 'millimeter', 'centimeter'):
            raise ValueError('mocap_position_unit: meter, millimeter 또는 centimeter')
        if not isinstance(self.imu_topics, list) or len(self.imu_topics) != 4 or any(
            not isinstance(t, str) or not t.startswith('/') for t in self.imu_topics
        ) or len(set(self.imu_topics)) != 4:
            raise ValueError('imu_topics에는 고정된 순서의 서로 다른 4개 절대 토픽이 필요합니다.')
        if not isinstance(self.target_segments, list) or not self.target_segments or any(
            s not in SEGMENTS for s in self.target_segments
        ) or len(set(self.target_segments)) != len(self.target_segments) or 'Pelvis' not in self.target_segments:
            raise ValueError('target_segments는 중복 없는 기본 segment 부분집합이며 Pelvis를 포함해야 합니다.')
        if self.mocap_group is not None and not isinstance(self.mocap_group, str):
            raise ValueError('mocap_group은 문자열 또는 null이어야 합니다.')
        if not isinstance(self.prefer_humble, bool):
            raise ValueError('prefer_humble은 bool이어야 합니다.')
        if not isinstance(self.ignore_imu_covariance, bool):
            raise ValueError('ignore_imu_covariance는 bool이어야 합니다.')
        if self.imu_reference_to_mocap is not None:
            matrix = np.asarray(self.imu_reference_to_mocap, dtype=float)
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not (
                np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6)
                and np.isclose(np.linalg.det(matrix), 1, atol=1e-6)
            ):
                raise ValueError('imu_reference_to_mocap은 유효한 3x3 회전행렬이어야 합니다.')
        if self.gravity_vector is not None:
            vector = np.asarray(self.gravity_vector, dtype=float)
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError('gravity_vector는 유한한 3차원 벡터여야 합니다.')
        return self

    @property
    def window_frames(self):
        return round(self.sample_rate_hz * self.window_seconds)

    @property
    def position_scale(self):
        return {'meter': 1.0, 'millimeter': 0.001, 'centimeter': 0.01}[self.mocap_position_unit]

    def to_dict(self):
        return asdict(self)


def load_config(path: Path | None) -> Config:
    if path is None:
        return Config().validate()
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('설정 파일은 JSON object여야 합니다.')
    unknown = set(data) - set(Config.__dataclass_fields__)
    if unknown:
        raise ValueError(f'알 수 없는 설정: {sorted(unknown)}')
    return Config(**data).validate()
