import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dataset_interpolate import evaluation
from dataset_interpolate.alignment import regrid_mocap
from dataset_interpolate.repair import repair_trial
from dataset_interpolate.schema import MISSING, SCHEMA, SEGMENTS, save_trial


STEP = 20_000_000
BASE = 1_700_000_000_000_000_000


def off_grid_trial(n=70):
    t = BASE + np.arange(n, dtype=np.int64) * STEP
    info = {"schema": SCHEMA, "bag_id": "test-run", "imu_topics": [f"/imu/{i}" for i in range(9)]}
    data = dict(time_ns=t, sample_rate_hz=np.array(50.), segment_names=np.array(SEGMENTS),
                imu_names=np.array([f"I{i}" for i in range(9)]), metadata_json=np.array(json.dumps(info)),
                acc_sensor=np.zeros((n, 9, 3)), gyro=np.zeros((n, 9, 3)),
                imu_quat=np.tile([0., 0., 0., 1.], (n, 9, 1)), acc_valid=np.ones((n, 9), bool),
                gyro_valid=np.ones((n, 9), bool), imu_orientation_valid=np.ones((n, 9), bool))
    for j, name in enumerate(SEGMENTS):
        phase = np.arange(n) * .09
        pos = np.zeros((n, 3))
        pos[:, 0] = np.arange(n) * .02
        pos[:, 1] = {"LThigh": .2, "RThigh": -.2}.get(name, 0.)
        pos[:, 2] = 1. + (.4 if name == "Trunk" else 0.)
        if name == "LFoot":
            pos[:, 2] = np.sin(phase)
        data[f"raw_time_{j}"] = t + 7_000_000
        data[f"raw_pos_{j}"] = pos
        data[f"raw_quat_{j}"] = Rotation.from_euler("z", phase[:, None]).as_quat()
    regrid_mocap(data)
    return data


def predictions(data):
    n, j = len(data["time_ns"]), len(SEGMENTS)
    return {"pose": np.zeros((n, j, 3)), "rotation": np.tile(np.eye(3), (n, j, 1, 1)),
            "trunk": np.ones((n, 4)), "valid": np.ones(n, bool)}


def test_raw_mask_recomputes_labels_and_scores_hidden_packet_clock():
    data = off_grid_trial()
    foot, trunk = SEGMENTS.index("LFoot"), SEGMENTS.index("Trunk")
    left, right = data["time_ns"][[10, 30]]
    raw_t = data[f"raw_time_{foot}"]
    hidden = (raw_t > left) & (raw_t < right)
    masked = evaluation.mask_observations(data, [foot, trunk], left, right)
    assert np.all(np.isnan(masked[f"raw_pos_{trunk}"][hidden]))
    assert np.all(masked["pos_source"][11:30, trunk] == MISSING)
    assert not masked["trunk_motion_valid"][11:30].any()
    assert data["trunk_motion_valid"][11:30].all()
    pred = predictions(data)
    restored, events = repair_trial(masked, method="A")
    # Fill raw timestamps with a known 2 cm / 15 degree error. A grid-based score would differ.
    restored[f"raw_filled_pos_{foot}"][hidden] = data[f"raw_pos_{foot}"][hidden] + [.02, 0., 0.]
    truth = Rotation.from_quat(data[f"raw_quat_{foot}"][hidden])
    restored[f"raw_filled_quat_{foot}"][hidden] = -(Rotation.from_euler("x", 15., degrees=True) * truth).as_quat()
    metrics = evaluation.score(data, restored, pred, [foot], left, right, events=events)
    assert metrics["raw_target_count"] == {"position": 20, "rotation": 20}
    assert metrics["position_mm"]["mean"] == pytest.approx(20.)
    assert metrics["rotation_deg"]["mean"] == pytest.approx(15.)
    assert metrics["boundary_velocity_error_mps"]["mean"] == pytest.approx(1.)
    assert metrics["boundary_angular_velocity_error_degps"]["mean"] == pytest.approx(750.)
    assert metrics["by_segment"]["LFoot"]["rotation"]["decisions"] == {"filled": 1}


def test_eval_requires_target_packets_and_accepts_gaps_up_to_100_ms():
    grid = BASE + np.arange(9, dtype=np.int64) * STEP
    # One interior measurement, bracketed by real packets. The last gap is exactly 100 ms.
    data = dict(time_ns=grid, raw_time_0=grid[[0, 2, 7]].copy(), raw_pos_0=np.zeros((3, 3)),
                raw_quat_0=np.tile([0., 0., 0., 1.], (3, 1)))
    starts = np.array([0])
    np.testing.assert_array_equal(evaluation.raw_clean_intervals(data, [0], starts, 6), starts)
    assert not len(evaluation.raw_clean_intervals(data, [0], starts, 2))  # no interior packet
    assert not len(evaluation.raw_clean_intervals(data, [0], starts, 8))  # no right anchor
    data['raw_time_0'][-1] += 1
    assert not len(evaluation.raw_clean_intervals(data, [0], starts, 6))


def test_foot_evaluation_with_unrelated_missing_hand_and_sparse_raw_truth(tmp_path, monkeypatch):
    data = off_grid_trial(n=12)
    hand, foot = SEGMENTS.index("RHand"), SEGMENTS.index("LFoot")
    data[f"raw_quat_{hand}"][:] = np.nan
    # Remove four packets at 50 Hz. The 100 ms gap is eligible, but the missing packets
    # contribute no position or rotation samples to the reported error.
    for field in ("time", "pos", "quat"):
        key = f"raw_{field}_{foot}"
        data[key] = np.delete(data[key], np.s_[3:7], axis=0)
    regrid_mocap(data)
    path = tmp_path / "trial.npz"
    save_trial(path, data)
    splits = {"train_bag_ids": [], "val_bag_ids": []}
    monkeypatch.setattr(evaluation, "load_evaluation_checkpoint", lambda _: (None, splits))
    monkeypatch.setattr(evaluation, "predict_trial", lambda data, *a, **kw: predictions(data))
    monkeypatch.setattr(evaluation, "plot_case", lambda *a: None)
    report = evaluation.evaluate([path], None, tmp_path, durations=[.2], patterns=["foot", "all"],
                                 samples=1, seed=1, device="cpu", batch_size=1, num_workers=0)
    assert [row["pattern"] for row in report["skipped"]] == ["all"]
    case, = report["cases"]
    assert case["pattern"] == "foot"
    assert case["methods"]["A"]["raw_target_count"] == {"position": 6, "rotation": 6}


def test_report_counts_deferrals_and_rejects_data_seen_during_fit(tmp_path, monkeypatch):
    data = off_grid_trial()
    path = tmp_path / "trial.npz"
    save_trial(path, data)
    splits = {"train_bag_ids": ["train"], "val_bag_ids": ["validation"],
              "train_subject_ids": ["x"], "val_subject_ids": ["y"]}
    with pytest.raises(ValueError, match="held out"):
        evaluation.assert_held_out({"bag_id": "validation"}, splits, "test")
    with pytest.raises(ValueError, match="Subject"):
        evaluation.assert_held_out({"bag_id": "other", "subject_id": "x"}, splits, "validation")
    evaluation.assert_held_out({"bag_id": "validation", "subject_id": "y"}, splits, "validation")
    monkeypatch.setattr(evaluation, "load_evaluation_checkpoint", lambda _: (None, splits))
    pred = predictions(data)
    pred["valid"][:] = False
    pred["pose"][:] = np.nan
    monkeypatch.setattr(evaluation, "predict_trial", lambda *a, **kw: pred)
    result = evaluation.evaluate([path], None, tmp_path, durations=[.2, 1.], patterns=["foot", "all"],
                                 samples=2, seed=7, device="cpu", batch_size=4, num_workers=0)
    assert len(result["cases"]) == 8
    scores = {(r["pattern"], r["seconds"], r["method"], r["segment"], r["component"]): r
              for r in result["summary"]}
    a = scores["foot", .2, "A", "LFoot", "position"]
    d = scores["foot", .2, "D", "LFoot", "position"]
    assert a["cases"] == d["cases"] == 2 and a["raw_targets"] == d["raw_targets"] == 20
    assert a["coverage"] == 1. and d["coverage"] == 0.
    assert d["decisions"] == {"imu_or_model_coverage": 2} and d["error_mm"]["mean"] is None
    assert ("all", 1., "D-linear-root", "Trunk", "rotation") in scores
    assert result["trajectory_case"]["seconds"] == 1. and result["trajectory_case"]["pattern"] == "foot"
    assert (tmp_path / "trajectory.png").stat().st_size > 100
    assert json.loads((tmp_path / "evaluation.json").read_text())["summary"] == result["summary"]
