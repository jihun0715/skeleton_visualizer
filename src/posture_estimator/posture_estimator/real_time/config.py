"""Runtime-only settings. Model and feature dimensions come from the checkpoint."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

from ..data import IMU_NAMES


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "real_time.json"


@dataclass(frozen=True)
class Settings:
    checkpoint: Path
    device: str
    imu_topics: dict[str, str]
    stride_frames: int
    timestamp_source: str
    max_gap_seconds: float
    ignore_imu_covariance: bool
    pose_topic: str
    heads_topic: str
    rviz_mode: str = "auto"
    markers_topic: str = "/posture_estimator/skeletons"
    gt_group: str | None = None
    gt_tolerance_seconds: float = 0.04


def load_settings(path):
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    data["checkpoint"] = (path.parent / Path(data["checkpoint"]).expanduser()).resolve()
    settings = Settings(**data)
    if not isinstance(settings.imu_topics, dict) or set(settings.imu_topics) != set(IMU_NAMES):
        raise ValueError(f"imu_topics must map each of {IMU_NAMES} to its topic")
    topics = [*settings.imu_topics.values(), settings.pose_topic, settings.heads_topic, settings.markers_topic]
    if any(not isinstance(topic, str) or not topic.strip() for topic in topics) or len(set(topics)) != len(topics):
        raise ValueError("Configure a distinct non-empty topic for each input and output")
    if settings.timestamp_source not in ("header", "receipt"):
        raise ValueError("timestamp_source must be header or receipt")
    if type(settings.stride_frames) is not int or settings.stride_frames < 1:
        raise ValueError("stride_frames must be a positive integer")
    gap = settings.max_gap_seconds
    if type(gap) not in (float, int) or not math.isfinite(gap) or gap <= 0:
        raise ValueError("max_gap_seconds must be finite and positive")
    if type(settings.ignore_imu_covariance) is not bool:
        raise ValueError("ignore_imu_covariance must be a JSON boolean")
    if settings.rviz_mode not in ("auto", "prediction_only", "off"):
        raise ValueError("rviz_mode must be auto, prediction_only or off")
    if settings.gt_group is not None and (not isinstance(settings.gt_group, str) or not settings.gt_group.startswith("/")):
        raise ValueError("gt_group must be null or an absolute mocap group")
    tolerance = settings.gt_tolerance_seconds
    if type(tolerance) not in (float, int) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("gt_tolerance_seconds must be finite and nonnegative")
    return settings
