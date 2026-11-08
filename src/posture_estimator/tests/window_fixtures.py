"""Small synthetic NPZ windows shared by NumPy and PyTorch tests."""

import json

import numpy as np

from posture_estimator.data import IMU_NAMES, SEGMENT_NAMES
from posture_estimator.imu import INPUT_LAYOUT, EULER_CONVENTION
from posture_estimator.trunk import TRUNK_DEFINITION


def window_payload(segments=SEGMENT_NAMES, frames=4, rate=50.0, schema_version=3):
    config = {
        "sample_rate_hz": rate, "window_seconds": frames / rate,
        "stride_frames": 1, "max_gap_seconds": 0.1, "time_source": "recorded",
        "imu_time_offset_seconds": 0.0, "mocap_time_offset_seconds": 0.0,
        "mocap_position_unit": "millimeter", "imu_acc_scale_to_mps2": 1.0,
        "feature_acc_divisor": 30.0, "imu_reference_to_mocap": None,
        "gravity_vector": None, "target_segments": list(segments),
    }
    time_ns = np.int64(1_750_000_000_000_000_000) + np.rint(np.arange(frames) * 1e9 / rate).astype(np.int64)
    metadata = {
        "schema_version": schema_version, "start_ns": int(time_ns[0]), "config": config,
        "target_definition": "mocap segment origins minus Pelvis origin; NOT anatomical joint centers",
        "orientation_frame": "imu_reference", "source_bag": "/private/example/bag",
        "input_layout": INPUT_LAYOUT, "imu_euler_convention": EULER_CONVENTION,
        "trunk_definition": TRUNK_DEFINITION,
    }
    acc = np.arange(frames * 12, dtype=np.float32).reshape(frames, 4, 3)
    ori = np.broadcast_to(np.eye(3, dtype=np.float32), (frames, 4, 3, 3)).copy()
    gyro = np.arange(frames * 12, dtype=np.float32).reshape(frames, 4, 3) / 10.0
    blocks = [acc.reshape(frames, 12) / 30.0]
    if schema_version == 2:
        blocks.append(gyro.reshape(frames, 12))
    blocks.append(ori.reshape(frames, 36))
    x = np.concatenate(blocks, axis=1)
    if schema_version == 3:
        x = np.concatenate((acc / 30, gyro, np.zeros_like(acc)), axis=-1).reshape(frames, 36)
    mocap_quat = np.broadcast_to(np.array([0, 0, 0, 1], dtype=np.float32), (frames, len(segments), 4)).copy()
    pose = np.arange(frames * len(segments) * 3, dtype=np.float32).reshape(frames, len(segments), 3) / 100.0
    pose[:, segments.index("Pelvis")] = 0.0
    mocap_pos = pose.copy()
    mocap_pos[..., 2] += 1.0
    trunk = np.zeros((frames, 4), dtype=np.float32)
    trunk_valid = np.zeros((frames, 4), dtype=bool)
    if "Trunk" in segments:
        trunk[:, 0] = mocap_pos[:, segments.index("Trunk"), 2]
        trunk[:, 1:] = np.gradient(mocap_pos[:, segments.index("Trunk")], 1 / rate, axis=0)
        trunk_valid[:] = True
    return {
        "x": x, "y": pose.reshape(frames, -1), "pose": pose,
        "acc": acc, "ori": ori, "time_ns": time_ns,
        "acc_sensor": acc, "imu_rpy": np.zeros_like(acc),
        "imu_quat": np.broadcast_to(np.array([0, 0, 0, 1], dtype=np.float32), (frames, 4, 4)).copy(),
        "imu_orientation_valid": np.ones((frames, 4), dtype=bool),
        "mocap_pos": mocap_pos, "root_pos": mocap_pos[:, segments.index("Pelvis")],
        "trunk_motion": trunk, "trunk_motion_valid": trunk_valid,
        "gyro": gyro, "gyro_valid": np.ones((frames, 4), dtype=bool),
        "mocap_quat": mocap_quat, "mocap_orientation_valid": np.ones((frames, len(segments)), dtype=bool),
        "imu_names": np.asarray(IMU_NAMES), "segment_names": np.asarray(segments),
        "sample_rate_hz": np.asarray(rate), "metadata_json": np.asarray(json.dumps(metadata)),
        "imu_valid": np.ones((frames, 4), dtype=bool),
        "mocap_valid": np.ones((frames, len(segments)), dtype=bool),
    }


def save_window(path, payload=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **(window_payload() if payload is None else payload))
    return path


def edit_metadata(payload, key, value):
    metadata = json.loads(payload["metadata_json"].item())
    metadata["config"][key] = value
    payload["metadata_json"] = np.asarray(json.dumps(metadata))
