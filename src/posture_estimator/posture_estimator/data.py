"""Read dataset_forming windows and normalize mocap target heading."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Sequence
import zipfile

import numpy as np

from .transforms import TARGET_TRANSFORM, normalize_pose_yaw
from .labels import label_from_path, summarize_labels
from .rotations import quaternion_matrices


IMU_NAMES = ("LThigh", "RThigh", "LShank", "RShank")
SEGMENT_NAMES = (
    "Pelvis", "Trunk", "HeadNeck", "LUpperArm", "LForearm", "LHand",
    "RUpperArm", "RForearm", "RHand", "LThigh", "LShank", "LFoot",
    "RThigh", "RShank", "RFoot",
)
_FEATURE_CONFIG_KEYS = (
    "mocap_position_unit", "imu_acc_scale_to_mps2", "feature_acc_divisor",
    "imu_reference_to_mocap", "gravity_vector", "time_source",
    "imu_time_offset_seconds", "mocap_time_offset_seconds",
)


def discover_windows(roots: Sequence[str | Path]) -> list[Path]:
    """Recursively find NPZ windows in explicitly selected roots, without splitting."""
    if not roots:
        raise ValueError("Specify at least one dataset directory or .npz file.")
    paths: set[Path] = set()
    for root in roots:
        path = Path(root).expanduser().resolve()
        if not path.exists():
            raise ValueError(f"{path}: dataset path does not exist.")
        if path.is_dir():
            found = [item.resolve() for item in path.rglob("*.npz") if item.is_file()]
            if not found:
                raise ValueError(f"{path}: no .npz windows found recursively.")
            paths.update(found)
        elif path.is_file() and path.suffix == ".npz":
            paths.add(path)
        else:
            raise ValueError(f"{path}: expected a dataset directory or .npz file.")
    return sorted(paths, key=str)


def _positive_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number.")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive number.")
    return number


def _names(array: np.ndarray, name: str) -> list[str]:
    if array.ndim != 1 or array.dtype.kind != "U":
        raise ValueError(f"{name} must be a one-dimensional Unicode string array.")
    names = array.tolist()
    if len(set(names)) != len(names):
        raise ValueError(f"{name} contains duplicate names.")
    return names


def _finite_float(array: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    if array.shape != shape or array.dtype.kind != "f":
        raise ValueError(f"{name} must be a floating array with shape {shape}; got {array.shape}, {array.dtype}.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or Inf; regenerate this window with dataset_forming.")
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.array(array, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains values outside the float32 range.")
    return result


def _reject_json_constant(value: str):
    raise ValueError(f"metadata_json contains non-finite JSON value {value}.")


def _feature_config(metadata: dict, config: dict) -> dict:
    missing = [key for key in _FEATURE_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"metadata_json.config is missing {missing}; regenerate with the current dataset_forming.")
    features = {key: copy.deepcopy(config[key]) for key in _FEATURE_CONFIG_KEYS}
    for key in ("imu_acc_scale_to_mps2", "feature_acc_divisor"):
        features[key] = _positive_number(features[key], f"config.{key}")
    if features["mocap_position_unit"] not in ("meter", "millimeter", "centimeter"):
        raise ValueError("config.mocap_position_unit must be meter, millimeter or centimeter.")
    if features["time_source"] not in ("recorded", "header"):
        raise ValueError("config.time_source must be recorded or header.")
    for key in ("imu_time_offset_seconds", "mocap_time_offset_seconds"):
        value = features[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"config.{key} must be a finite number.")
        features[key] = float(value)
    rotation = features["imu_reference_to_mocap"]
    if rotation is not None:
        matrix = np.asarray(rotation, dtype=float)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not (
            np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6)
            and np.isclose(np.linalg.det(matrix), 1.0, atol=1e-6)
        ):
            raise ValueError("config.imu_reference_to_mocap must be null or a 3x3 rotation matrix.")
        features["imu_reference_to_mocap"] = matrix.tolist()
    gravity = features["gravity_vector"]
    if gravity is not None:
        vector = np.asarray(gravity, dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError("config.gravity_vector must be null or a finite 3-vector.")
        features["gravity_vector"] = vector.tolist()
    expected_frame = "mocap" if rotation is not None else "imu_reference"
    if metadata.get("orientation_frame") != expected_frame:
        raise ValueError(f"orientation_frame must be {expected_frame!r} for the recorded calibration.")
    definition = metadata.get("target_definition")
    if not isinstance(definition, str) or not definition:
        raise ValueError("metadata_json.target_definition must describe the position targets.")
    features["orientation_frame"] = expected_frame
    features["target_definition"] = definition
    return features


def _load_window(path: Path) -> tuple[dict, dict]:
    try:
        with np.load(path, allow_pickle=False) as data:
            required = {"x", "y", "time_ns", "imu_names", "segment_names", "sample_rate_hz", "metadata_json",
                        "gyro", "gyro_valid", "mocap_quat", "mocap_orientation_valid"}
            missing = required - set(data.files)
            if missing:
                raise ValueError(f"missing NPZ fields {sorted(missing)}; regenerate with dataset_forming.")
            raw_metadata = data["metadata_json"]
            if raw_metadata.shape != () or raw_metadata.dtype.kind != "U":
                raise ValueError("metadata_json must be a Unicode scalar containing a JSON object.")
            metadata = json.loads(raw_metadata.item(), parse_constant=_reject_json_constant)
            if not isinstance(metadata, dict) or not isinstance(metadata.get("config"), dict):
                raise ValueError("metadata_json and metadata_json.config must be JSON objects.")
            if type(metadata.get("schema_version")) is not int or metadata["schema_version"] not in (1, 2):
                raise ValueError("unsupported dataset schema_version; expected dataset_forming schema 1 or 2.")
            config = metadata["config"]
            imu_names = _names(data["imu_names"], "imu_names")
            if imu_names != list(IMU_NAMES):
                raise ValueError(f"imu_names must be {list(IMU_NAMES)} in that order; got {imu_names}.")
            segments = _names(data["segment_names"], "segment_names")
            if len(segments) < 2 or "Pelvis" not in segments or any(name not in SEGMENT_NAMES for name in segments):
                raise ValueError("segment_names must contain Pelvis and at least one other known dataset_forming segment.")
            if config.get("target_segments") != segments:
                raise ValueError("segment_names and metadata_json.config.target_segments disagree in names or order.")
            raw_rate = data["sample_rate_hz"]
            if raw_rate.shape != ():
                raise ValueError("sample_rate_hz must be a scalar.")
            rate = _positive_number(raw_rate.item(), "sample_rate_hz")
            config_rate = _positive_number(config.get("sample_rate_hz"), "config.sample_rate_hz")
            if rate != config_rate:
                raise ValueError("sample_rate_hz disagrees with metadata_json.config.sample_rate_hz.")
            window_seconds = _positive_number(config.get("window_seconds"), "config.window_seconds")
            frames_float = rate * window_seconds
            frames = round(frames_float)
            if frames < 2 or not math.isclose(frames_float, frames, rel_tol=0.0, abs_tol=1e-8):
                raise ValueError("sample_rate_hz * window_seconds must be an integer of at least 2 frames.")
            stored_dim = 48 if metadata["schema_version"] == 1 else 60
            x = _finite_float(data["x"], (frames, stored_dim), "x")
            gyro = _finite_float(data["gyro"], (frames, 4, 3), "gyro").reshape(frames, 12)
            if stored_dim == 48:
                x = np.concatenate((x[:, :12], gyro, x[:, 12:]), axis=1)
            elif not np.allclose(x[:, 12:24], gyro, rtol=1e-6, atol=1e-7):
                raise ValueError("x gyro channels disagree with sensor-frame gyro in rad/s")
            y = _finite_float(data["y"], (frames, len(segments) * 3), "y").reshape(frames, len(segments), 3)
            root_index = segments.index("Pelvis")
            if not np.allclose(y[:, root_index], 0.0, rtol=0.0, atol=1e-6):
                raise ValueError("Pelvis targets must be zero: expected pelvis-relative positions in meters.")
            if "pose" in data:
                pose = _finite_float(data["pose"], y.shape, "pose")
                if not np.allclose(pose, y, rtol=1e-6, atol=1e-7):
                    raise ValueError("y and pose disagree; y must be pose flattened in segment_names order.")
            time_ns = data["time_ns"]
            if time_ns.shape != (frames,) or time_ns.dtype != np.dtype("int64"):
                raise ValueError(f"time_ns must be an int64 array with shape ({frames},).")
            # Python integer subtraction preserves nanosecond precision at epoch scale.
            intervals = [int(right) - int(left) for left, right in zip(time_ns[:-1], time_ns[1:])]
            if any(delta <= 0 or abs(delta - 1e9 / rate) > 1.01 for delta in intervals):
                raise ValueError("time_ns is not strictly increasing at sample_rate_hz (1 ns rounding tolerance).")
            if "start_ns" in metadata and (
                type(metadata["start_ns"]) is not int or metadata["start_ns"] != int(time_ns[0])
            ):
                raise ValueError("metadata_json.start_ns does not match time_ns[0].")
            for key, count, required_valid in (
                ("imu_valid", 4, True), ("mocap_valid", len(segments), True),
                ("gyro_valid", 4, True), ("mocap_orientation_valid", len(segments), False),
            ):
                if key in data:
                    mask = data[key]
                    if mask.dtype != np.dtype("bool") or mask.shape != (frames, count):
                        raise ValueError(f"{key} must be a boolean array with shape ({frames}, {count}).")
                    if required_valid and not mask.all():
                        raise ValueError(f"{key} contains invalid frames; regenerate with the current dataset_forming.")
            orientation_valid = data["mocap_orientation_valid"].copy()
            quaternion = data["mocap_quat"]
            if quaternion.shape != (frames, len(segments), 4) or quaternion.dtype.kind != "f":
                raise ValueError("mocap_quat must be floating [T,J,4] xyzw")
            orientation = quaternion_matrices(quaternion, orientation_valid)
            schema = {
                "schema_version": 2, "input_dim": 60,
                "input_layout": "reference_acceleration[12]/acc_divisor,sensor_gyro_rad_s[12],orientation_matrix[36]",
                "orientation_target": "segment-to-normalized-frame rotation matrices; quaternion source xyzw",
                "imu_names": imu_names, "segment_names": segments,
                "sample_rate_hz": rate, "window_frames": frames,
                "root_index": root_index, "feature_config": _feature_config(metadata, config),
                "target_transform": copy.deepcopy(TARGET_TRANSFORM),
            }
            y, yaw = normalize_pose_yaw(y, segments, return_transform=True)
            orientation = np.einsum('tij,tsjk->tsik', yaw, orientation).astype(np.float32)
            orientation[~orientation_valid] = np.eye(3, dtype=np.float32)
            return {"x": x, "y": y, "orientation": orientation,
                    "orientation_valid": orientation_valid,
                    "time_ns": time_ns.copy(), "metadata": metadata}, schema
    except (OSError, ValueError, KeyError, TypeError, OverflowError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(f"{path}: {error}") from error


def _check_schema(actual: dict, expected: dict, path: Path) -> None:
    for key, value in actual.items():
        if key not in expected or expected[key] != value:
            raise ValueError(
                f"{path}: dataset schema mismatch for {key}: expected {expected.get(key)!r}, got {value!r}. "
                "Use windows with the same segment order, rate, window length and preprocessing as training."
            )


class WindowDataset:
    """Lazily validate and read windows, checking only the first file at startup."""

    def __init__(self, paths: Sequence[Path], expected_schema: dict | None = None):
        self.paths = [Path(path).expanduser().resolve() for path in paths]
        if not self.paths:
            raise ValueError("WindowDataset needs at least one NPZ window.")
        self.labels = [label_from_path(path) for path in self.paths]
        self.label_summary = summarize_labels(self.labels)
        _, self.schema = _load_window(self.paths[0])
        if expected_schema is not None:
            if not isinstance(expected_schema, dict):
                raise ValueError("expected_schema must be a checkpoint dataset schema dictionary.")
            _check_schema(self.schema, expected_schema, self.paths[0])

    def __len__(self) -> int:
        return len(self.paths)

    def read_window(self, index: int) -> dict:
        """Return NumPy features, positions, rotations/mask, timestamps and metadata."""
        window, schema = _load_window(self.paths[index])
        _check_schema(schema, self.schema, self.paths[index])
        return window

    def __getitem__(self, index: int) -> dict:
        import torch

        window = self.read_window(index)
        label = self.labels[index]
        return {
            "x": torch.from_numpy(window["x"]),
            "y": torch.from_numpy(window["y"]),
            "orientation": torch.from_numpy(window["orientation"]),
            "orientation_valid": torch.from_numpy(window["orientation_valid"]),
            "time_ns": torch.from_numpy(window["time_ns"]),
            "index": index,
            "task": label.task,
            "balance_target": torch.tensor(label.balance_target, dtype=torch.long),
            "energy_target": torch.tensor(label.energy_target, dtype=torch.float32),
            "energy_mask": torch.tensor(label.energy_mask, dtype=torch.bool),
        }
