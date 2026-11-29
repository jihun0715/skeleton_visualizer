"""Continuous trial format and coordinate conventions shared by all stages."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SCHEMA = "dataset_interpolate.trial.v1"
MISSING, OBSERVED, ALIGNED, FILLED = range(4)
SEGMENTS = (
    "Pelvis", "Trunk", "HeadNeck", "LUpperArm", "LForearm", "LHand",
    "RUpperArm", "RForearm", "RHand", "LThigh", "LShank", "LFoot",
    "RThigh", "RShank", "RFoot",
)


def metadata(data):
    return json.loads(str(np.asarray(data["metadata_json"]).item()))


def heading_matrix(left_thigh, right_thigh):
    """Return canonical-to-world yaw rotation; columns are forward, left, up."""
    left = np.asarray(left_thigh, dtype=np.float64) - np.asarray(right_thigh)
    left[..., 2] = 0.
    length = np.linalg.norm(left, axis=-1, keepdims=True)
    left = np.divide(left, length, out=np.full_like(left, np.nan), where=length > 1e-5)
    up = np.zeros_like(left)
    up[..., 2] = 1.
    matrix = np.stack((np.cross(left, up), left, up), axis=-1)
    return np.where(np.isfinite(left).all(axis=-1)[..., None, None], matrix, np.nan)


def trunk_targets(data, *, include_filled=False):
    """Differentiate only contiguous runs; z supervision is independent of orientation."""
    allowed = (OBSERVED, ALIGNED, FILLED) if include_filled else (OBSERVED, ALIGNED)
    index = list(data["segment_names"]).index("Trunk")
    pos = data["mocap_pos"][:, index]
    quat = data["mocap_quat"][:, index]
    t = np.asarray(data["time_ns"], dtype=np.int64)
    target = np.full((len(t), 4), np.nan, dtype=np.float32)
    valid = np.zeros(target.shape, dtype=bool)
    valid[:, 0] = np.isin(data["pos_source"][:, index], allowed) & np.isfinite(pos).all(axis=1)
    target[valid[:, 0], 0] = pos[valid[:, 0], 2]
    runs = np.flatnonzero(np.diff(np.r_[False, valid[:, 0], False])).reshape(-1, 2)
    for start, stop in runs:
        if stop - start < 2:
            continue
        seconds = (t[start:stop] - t[start]) * 1e-9
        world_v = np.gradient(pos[start:stop], seconds, axis=0)
        selected = (np.isin(data["rot_source"][start:stop, index], allowed)
                    & np.isfinite(quat[start:stop]).all(axis=1)
                    & (np.linalg.norm(quat[start:stop], axis=1) > 1e-8))
        rows = start + np.flatnonzero(selected)
        if len(rows):
            target[rows, 1:] = Rotation.from_quat(quat[rows]).inv().apply(world_v[selected])
            valid[rows, 1:] = True
    return target, valid


def validate_trial(data):
    meta = metadata(data)
    if meta.get("schema") != SCHEMA or not meta.get("bag_id"):
        raise ValueError(f"Expected {SCHEMA} and an original bag ID")
    t = np.asarray(data["time_ns"])
    if t.ndim != 1 or t.dtype.kind != "i" or not len(t) or np.any(np.diff(t) <= 0):
        raise ValueError("time_ns must be a nonempty, strictly increasing integer timeline")
    rate = float(data["sample_rate_hz"])
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid sample_rate_hz")
    if len(t) > 1 and not np.allclose(np.diff(t), 1e9 / rate, rtol=1e-6, atol=1.1):
        raise ValueError("time_ns and sample_rate_hz disagree")
    names = list(data["imu_names"])
    topics = meta.get("imu_topics", [])
    if len(names) != 9 or len(set(names)) != 9 or len(topics) != 9 or len(set(topics)) != 9:
        raise ValueError("Expected nine distinct IMU names and ordered topics")
    segments = list(data["segment_names"])
    if len(segments) != len(SEGMENTS) or set(segments) != set(SEGMENTS):
        raise ValueError("Expected 15 distinct canonical segment names")
    n, j = len(t), len(segments)
    shapes = {"acc_sensor": (n,9,3), "gyro": (n,9,3), "imu_quat": (n,9,4),
              "acc_valid": (n,9), "gyro_valid": (n,9), "imu_orientation_valid": (n,9),
              "mocap_pos": (n,j,3), "mocap_quat": (n,j,4), "pos_source": (n,j),
              "rot_source": (n,j), "trunk_motion": (n,4), "trunk_motion_valid": (n,4)}
    for key, shape in shapes.items():
        if key not in data or data[key].shape != shape:
            raise ValueError(f"{key}: expected shape {shape}")
    for key in ("pos_source", "rot_source"):
        if not np.isin(data[key], [MISSING, OBSERVED, ALIGNED]).all():
            raise ValueError(f"{key}: original observations must have source 0, 1 or 2")


def read_trial(path):
    with np.load(Path(path), allow_pickle=False) as archive:
        if "metadata_json" not in archive:
            raise ValueError(f"{path}: this is not a continuous nine-IMU trial")
        data = {key: archive[key] for key in archive.files}
    validate_trial(data)
    return data


def save_trial(path, data):
    validate_trial(data)
    with Path(path).open("xb") as file:
        np.savez_compressed(file, **data)
