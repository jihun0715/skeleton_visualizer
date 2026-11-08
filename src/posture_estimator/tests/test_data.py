"""Dataset contract tests using small, generated windows rather than private data."""

import json

import numpy as np
import pytest
import torch

from posture_estimator.data import SEGMENT_NAMES, WindowDataset, discover_windows
from posture_estimator.transforms import TARGET_TRANSFORM, normalize_pose_yaw
from posture_estimator.imu import input_columns
from window_fixtures import window_payload, save_window, edit_metadata


def test_discovery_recursive_deterministic_and_deduplicated(tmp_path):
    later = save_window(tmp_path / "b" / "window.npz")
    earlier = save_window(tmp_path / "a" / "window.npz")
    (tmp_path / "manifest.json").write_text("{}")
    assert discover_windows([tmp_path, earlier, tmp_path / "b"]) == [earlier, later]


def test_discovery_reports_missing_or_empty_selected_root(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        discover_windows([tmp_path / "missing"])
    with pytest.raises(ValueError, match="no .npz"):
        discover_windows([tmp_path])
    with pytest.raises(ValueError, match="at least one"):
        discover_windows([])


def test_inputs_preserved_and_targets_yaw_normalized_without_rewriting_npz(tmp_path):
    payload = window_payload()
    dataset = WindowDataset([save_window(tmp_path / "sample.npz", payload)])
    item = dataset[0]
    assert item["x"].dtype == torch.float32
    assert item["y"].dtype == torch.float32
    assert item["time_ns"].dtype == torch.int64
    np.testing.assert_array_equal(item["x"].numpy(), payload["x"][:, input_columns('none')])
    np.testing.assert_array_equal(item["x"].numpy().reshape(4, 4, 6)[..., :3], payload["acc_sensor"] / 30)
    np.testing.assert_array_equal(item["x"].numpy().reshape(4, 4, 6)[..., 3:6], payload["gyro"])
    np.testing.assert_array_equal(item["y"].numpy(), normalize_pose_yaw(payload["pose"], SEGMENT_NAMES))
    assert not np.allclose(item["y"].numpy(), payload["pose"])
    with np.load(dataset.paths[0], allow_pickle=False) as original:
        np.testing.assert_array_equal(original["pose"], payload["pose"])
    assert item["index"] == 0
    assert dataset.schema["input_dim"] == 24
    assert dataset.schema["window_frames"] == 4
    assert dataset.schema["root_index"] == 0
    assert dataset.schema["target_transform"] == TARGET_TRANSFORM
    assert json.loads(json.dumps(dataset.schema)) == dataset.schema
    assert dataset.read_window(0)["metadata"]["source_bag"] == "/private/example/bag"


def test_subset_with_nonzero_pelvis_index_is_supported(tmp_path):
    segments = ("LThigh", "Pelvis", "LShank", "RThigh")
    dataset = WindowDataset([save_window(tmp_path / "sample.npz", window_payload(segments))])
    assert dataset.schema["root_index"] == 1
    assert dataset.schema["segment_names"] == list(segments)
    assert dataset[0]["y"].shape == (4, 4, 3)


def test_yaw_normalization_requires_both_thighs_and_reports_source_path(tmp_path):
    segments = ("LThigh", "Pelvis", "LShank")
    path = save_window(tmp_path / "missing_thigh.npz", window_payload(segments))
    with pytest.raises(ValueError, match="missing_thigh.npz.*RThigh"):
        WindowDataset([path])


def test_yaw_normalization_rejects_undefined_heading(tmp_path):
    payload = window_payload()
    payload["pose"][:, SEGMENT_NAMES.index("LThigh")] = payload["pose"][:, SEGMENT_NAMES.index("RThigh")]
    path = save_window(tmp_path / "degenerate.npz", payload)
    with pytest.raises(ValueError, match="degenerate.npz.*Cannot determine yaw"):
        WindowDataset([path])


def test_only_first_window_is_read_on_initialization(tmp_path):
    valid = save_window(tmp_path / "good.npz")
    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"not a numpy archive")
    dataset = WindowDataset([valid, corrupt])
    assert len(dataset) == 2
    with pytest.raises(ValueError, match="corrupt.npz"):
        dataset[1]


@pytest.mark.parametrize("field", ["feature_acc_divisor", "imu_time_offset_seconds"])
def test_changed_preprocessing_rejected_lazily(tmp_path, field):
    first = save_window(tmp_path / "first.npz")
    changed = window_payload()
    edit_metadata(changed, field, {"feature_acc_divisor": 20.0, "imu_time_offset_seconds": 0.01, "gravity_vector": [0, 0, -9.81]}[field])
    second = save_window(tmp_path / "different.npz", changed)
    dataset = WindowDataset([first, second])
    with pytest.raises(ValueError, match="different.npz.*feature_config"):
        dataset[1]


def test_expected_checkpoint_schema_checked_on_first_window(tmp_path):
    path = save_window(tmp_path / "sample.npz")
    schema = WindowDataset([path]).schema
    assert len(WindowDataset([path], expected_schema=schema)) == 1
    schema["window_frames"] += 1
    with pytest.raises(ValueError, match="window_frames"):
        WindowDataset([path], expected_schema=schema)


def test_stride_and_bag_identity_are_not_feature_schema(tmp_path):
    first = save_window(tmp_path / "first.npz")
    payload = window_payload()
    edit_metadata(payload, "stride_frames", 5)
    metadata = json.loads(payload["metadata_json"].item())
    metadata["source_bag"] = "/other/bag"
    metadata["group"] = "Body1_static"
    payload["metadata_json"] = np.asarray(json.dumps(metadata))
    dataset = WindowDataset([first, save_window(tmp_path / "second.npz", payload)])
    assert dataset[1]["x"].shape == (4, 24)


def test_segment_order_must_match_across_windows(tmp_path):
    first = save_window(tmp_path / "first.npz")
    segments = list(SEGMENT_NAMES)
    segments[1], segments[2] = segments[2], segments[1]
    second = save_window(tmp_path / "second.npz", window_payload(segments))
    dataset = WindowDataset([first, second])
    with pytest.raises(ValueError, match="segment_names"):
        dataset[1]


@pytest.mark.parametrize("kind", ["nan_x", "inf_y", "bad_x_shape", "bad_y_shape", "root_nonzero", "wrong_imu_order", "duplicate_segment", "bad_time", "time_dtype", "invalid_imu", "invalid_mocap", "mask_dtype", "rate_metadata", "missing_field", "pose_mismatch"])
def test_corrupt_required_values_report_path(tmp_path, kind):
    payload = window_payload()
    if kind == "nan_x":
        payload["x"][0, 0] = np.nan
    elif kind == "inf_y":
        payload["y"][0, 3] = np.inf
    elif kind == "bad_x_shape":
        payload["x"] = payload["x"][:, :35]
    elif kind == "bad_y_shape":
        payload["y"] = payload["pose"]
    elif kind == "root_nonzero":
        payload["y"][0, 0] = 1
    elif kind == "wrong_imu_order":
        payload["imu_names"] = payload["imu_names"][[1, 0, 2, 3]]
    elif kind == "duplicate_segment":
        payload["segment_names"][1] = "Pelvis"
    elif kind == "bad_time":
        payload["time_ns"][2] += 1000
    elif kind == "time_dtype":
        payload["time_ns"] = payload["time_ns"].astype(np.float64)
    elif kind == "invalid_imu":
        payload["imu_valid"][0, 0] = False
    elif kind == "invalid_mocap":
        payload["mocap_valid"][0, 0] = False
    elif kind == "mask_dtype":
        payload["imu_valid"] = payload["imu_valid"].astype(np.int8)
    elif kind == "rate_metadata":
        payload["sample_rate_hz"] = np.asarray(100.0)
    elif kind == "missing_field":
        del payload["x"]
    elif kind == "pose_mismatch":
        payload["pose"] = payload["pose"].copy()
        payload["pose"][0, 1, 0] += 1
    with pytest.raises(ValueError, match="broken.npz"):
        WindowDataset([save_window(tmp_path / "broken.npz", payload)])


def test_invalid_orientation_is_masked_but_invalid_gyro_is_rejected(tmp_path):
    payload = window_payload()
    payload["gyro"] = np.full((4, 4, 3), np.nan, dtype=np.float32)
    payload["mocap_quat"] = np.full((4, 15, 4), np.nan, dtype=np.float32)
    payload["gyro_valid"] = np.zeros((4, 4), dtype=bool)
    payload["mocap_orientation_valid"] = np.zeros((4, 15), dtype=bool)
    with pytest.raises(ValueError, match="gyro"):
        WindowDataset([save_window(tmp_path / "invalid_gyro.npz", payload)])
    payload["gyro"] = window_payload()["gyro"]
    payload["gyro_valid"][:] = True
    dataset = WindowDataset([save_window(tmp_path / "sample.npz", payload)])
    assert not dataset[0]["orientation_valid"].any()
    assert torch.isfinite(dataset[0]["orientation"]).all()


def test_non_integer_nanosecond_period_accepts_converter_rounding(tmp_path):
    payload = window_payload(frames=6, rate=60.0)
    dataset = WindowDataset([save_window(tmp_path / "sample.npz", payload)])
    assert dataset[0]["time_ns"].shape == (6,)


def test_pickle_objects_are_not_loaded(tmp_path):
    payload = window_payload()
    payload["metadata_json"] = np.asarray({"unsafe": True}, dtype=object)
    with pytest.raises(ValueError, match="allow_pickle=False"):
        WindowDataset([save_window(tmp_path / "sample.npz", payload)])
