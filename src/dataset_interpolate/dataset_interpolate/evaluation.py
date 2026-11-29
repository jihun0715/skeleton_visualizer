"""Held-out raw-packet masking, world-space method comparisons and trajectory plots."""
from collections import Counter
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .alignment import packet_period, regrid_mocap, valid_rows
from .learning import checkpoint_splits, predict_trial
from .repair import repair_trial
from .schema import ALIGNED, FILLED, OBSERVED, metadata, read_trial
from .storage import write_json

PATTERNS = {
    "foot": ("LFoot",),
    "leg": ("LThigh", "LShank", "LFoot"),
    "mixed": ("LFoot", "RForearm"),
    "pelvis": ("Pelvis", "LThigh", "LFoot"),
    "all": None,
}
PARENTS = {"Trunk": "Pelvis", "HeadNeck": "Trunk",
           "LUpperArm": "Trunk", "LForearm": "LUpperArm", "LHand": "LForearm",
           "RUpperArm": "Trunk", "RForearm": "RUpperArm", "RHand": "RForearm",
           "LThigh": "Pelvis", "LShank": "LThigh", "LFoot": "LShank",
           "RThigh": "Pelvis", "RShank": "RThigh", "RFoot": "RShank"}


def assert_held_out(meta, splits, split):
    if split not in ("validation", "test"):
        raise ValueError("split must be validation or test")
    banned = ["train"] if split == "validation" else ["train", "val"]
    for name in banned:
        if meta["bag_id"] in splits[f"{name}_bag_ids"]:
            raise ValueError(f"{meta['bag_id']} already used for {name}; not held out for {split}")
        subject = meta.get("subject_id")
        if subject and str(subject) in splits.get(f"{name}_subject_ids", []):
            raise ValueError(f"Subject {subject} already used for {name}")


def clean_starts(mask, steps):
    if steps < 2 or steps + 1 > len(mask):
        return np.empty(0, dtype=int)
    invalid = np.r_[0, np.cumsum(~mask)]
    return np.flatnonzero(invalid[steps + 1:] == invalid[:-(steps + 1)])


def raw_clean_intervals(data, segments, starts, steps):
    """Require measured targets and two real anchors on each target's own clock."""
    grid = data["time_ns"]
    good = np.ones(len(starts), dtype=bool)
    for j in segments:
        t = data[f"raw_time_{j}"]
        period, _ = packet_period(t)
        if period is None:
            return starts[:0]
        lo = np.searchsorted(t, grid[starts], side="right") - 1
        hi = np.searchsorted(t, grid[starts + steps], side="left")
        good &= (lo >= 0) & (hi < len(t)) & (hi - lo >= 2)
        lo, hi = np.clip(lo, 0, len(t) - 1), np.clip(hi, 0, len(t) - 1)
        valid = valid_rows(data[f"raw_pos_{j}"]) & valid_rows(data[f"raw_quat_{j}"], quaternion=True)
        bad = np.r_[0, np.cumsum(~valid)]
        gaps = np.r_[0, np.cumsum(np.diff(t) > 1.5 * period)]
        good &= (bad[hi + 1] == bad[lo]) & (gaps[hi] == gaps[lo])
    return starts[good]


def mask_observations(data, segments, left, right):
    """Replace actual held-out packets before alignment and all mocap-derived labels."""
    masked = data.copy()
    for j in segments:
        times = data[f"raw_time_{j}"]
        hide = (times > left) & (times < right)
        for category in ("raw_pos", "raw_quat"):
            key = f"{category}_{j}"
            masked[key] = data[key].copy()
            masked[key][hide] = np.nan
    regrid_mocap(masked)
    return masked


def distribution(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0, "mean": None, "p95": None}
    return {"n": len(values), "mean": float(values.mean()), "p95": float(np.percentile(values, 95))}


def angular_error(quaternions, target):
    a = quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)
    b = target / np.linalg.norm(target, axis=1, keepdims=True)
    return np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(a * b, axis=1)), 0, 1)))


def _component_samples(data, restored, j, left, right, rotation, decisions):
    component = "quat" if rotation else "pos"
    kind = "rot" if rotation else "pos"
    times = data[f"raw_time_{j}"]
    truth = data[f"raw_{component}_{j}"]
    guess = restored[f"raw_filled_{component}_{j}"]
    inside = (times > left) & (times < right)
    expected = inside & valid_rows(truth, rotation)
    covered = (expected & (restored[f"raw_filled_{kind}_source_{j}"] == FILLED)
               & valid_rows(guess, rotation))
    if rotation:
        errors = angular_error(guess[covered], truth[covered])
    else:
        errors = 1000 * np.linalg.norm(guess[covered] - truth[covered], axis=1)

    boundary_step, boundary_speed = [], []
    ids = np.flatnonzero(inside)
    if len(ids):
        pairs = [(ids[0] - 1, ids[0], ids[0]), (ids[-1], ids[-1] + 1, ids[-1])]
        for a, b, hidden in pairs:
            if a < 0 or b >= len(times) or not covered[hidden]:
                continue
            pair = [a, b]
            if not valid_rows(truth[pair], rotation).all() or not valid_rows(guess[pair], rotation).all():
                continue
            dt = float(times[b] - times[a]) * 1e-9
            if dt <= 0:
                continue
            if rotation:
                qa, qb = Rotation.from_quat(guess[pair])
                ta, tb = Rotation.from_quat(truth[pair])
                delta = np.degrees(((qb * qa.inv()).inv() * (tb * ta.inv())).magnitude())
                boundary_step.append(delta)
            else:
                delta = np.linalg.norm((guess[b] - guess[a]) - (truth[b] - truth[a]))
                boundary_step.append(1000 * delta)
            boundary_speed.append(delta / dt)

    gap_ids = np.unique(restored[f"raw_{kind}_gap_id_{j}"][expected])
    counts = Counter(decisions[int(i)] for i in gap_ids if int(i) in decisions)
    return dict(errors=errors, expected=int(np.count_nonzero(expected)), decisions=counts,
                boundary_step=boundary_step, boundary_speed=boundary_speed)


def _combined(records, key):
    return np.concatenate([np.asarray(row[key], dtype=float) for row in records]) if records else np.empty(0)


def _summarize(records, rotation):
    errors = _combined(records, "errors")
    targets = sum(row["expected"] for row in records)
    decisions = Counter()
    for row in records:
        decisions.update(row["decisions"])
    unit = "deg" if rotation else "mm"
    speed_unit = "degps" if rotation else "mps"
    return {"cases": len(records), "raw_targets": targets, "filled": len(errors),
            "coverage": len(errors) / targets if targets else None, "decisions": dict(decisions),
            f"error_{unit}": distribution(errors),
            f"boundary_step_error_{unit}": distribution(_combined(records, "boundary_step")),
            f"boundary_velocity_error_{speed_unit}": distribution(_combined(records, "boundary_speed"))}


def score(data, restored, predictions, segments, left, right, *, events=(), pooled=None, group=()):
    """Measure only withheld original packets for raw errors, coverage and boundary metrics."""
    names = list(data["segment_names"])
    components = {"position": [], "rotation": []}
    by_segment = {}
    peak_z, peak_time, edges = [], [], []
    decisions = {event["gap_id"]: event.get("reason") or event["status"] for event in events}
    for j in segments:
        name = str(names[j])
        by_segment[name] = {}
        for kind in components:
            rotation = kind == "rotation"
            row = _component_samples(data, restored, j, left, right, rotation, decisions)
            components[kind].append(row)
            by_segment[name][kind] = _summarize([row], rotation)
            if pooled is not None:
                pooled[(*group, name, kind)].append(row)
        if name in ("LFoot", "RFoot"):
            t = data[f"raw_time_{j}"]
            ids = np.flatnonzero((t > left) & (t < right))
            # Include both anchors in the peak search. They can contain the true maximum.
            if (len(ids) and ids[0] > 0 and ids[-1] < len(t) - 1
                    and len(components["position"][-1]["errors"]) == len(ids)):
                near = np.arange(ids[0] - 1, ids[-1] + 2)
                gt, guess = data[f"raw_pos_{j}"], restored[f"raw_filled_pos_{j}"]
                if valid_rows(gt[near]).all() and valid_rows(guess[near]).all():
                    i, k = near[np.argmax(guess[near, 2])], near[np.argmax(gt[near, 2])]
                    peak_z.append(abs(guess[i, 2] - gt[k, 2]) * 1000.)
                    peak_time.append(abs(int(t[i]) - int(t[k])) / 1e6)

    pos = _summarize(components["position"], False)
    rot = _summarize(components["rotation"], True)
    inside = (data["time_ns"] > left) & (data["time_ns"] < right)
    root, trunk = names.index("Pelvis"), names.index("Trunk")
    truth = data["mocap_pos"][inside]
    estimate = restored["filled_pos"][inside]
    relative = (estimate[:, segments] - estimate[:, root, None]) - (truth[:, segments] - truth[:, root, None])
    for j in segments:
        parent = PARENTS.get(names[j])
        if parent:
            k = names.index(parent)
            d_est = np.linalg.norm(estimate[:, j] - estimate[:, k], axis=1)
            d_gt = np.linalg.norm(truth[:, j] - truth[:, k], axis=1)
            edges.extend(1000 * np.abs(d_est - d_gt))
    metrics = {
        "by_segment": by_segment, "position_mm": pos["error_mm"], "rotation_deg": rot["error_deg"],
        "position_coverage": pos["coverage"], "rotation_coverage": rot["coverage"],
        "raw_target_count": {"position": pos["raw_targets"], "rotation": rot["raw_targets"]},
        "decisions": dict(Counter(pos["decisions"]) + Counter(rot["decisions"])),
        "boundary_displacement_error_mm": pos["boundary_step_error_mm"],
        "boundary_velocity_error_mps": pos["boundary_velocity_error_mps"],
        "boundary_rotation_error_deg": rot["boundary_step_error_deg"],
        "boundary_angular_velocity_error_degps": rot["boundary_velocity_error_degps"],
        "pelvis_relative_mm": distribution(1000 * np.linalg.norm(relative, axis=-1)),
        "adjacent_distance_mm": distribution(edges), "foot_peak_height_error_mm": distribution(peak_z),
        "foot_peak_time_error_ms": distribution(peak_time),
    }
    for name, j in (("pelvis", root), ("trunk", trunk)):
        if j in segments:
            metrics[f"{name}_world_mm"] = distribution(1000 * np.linalg.norm(estimate[:, j] - truth[:, j], axis=1))
    if trunk in segments:
        gt_motion = data["trunk_motion"][inside]
        motion = np.where(data["trunk_motion_valid"][inside], np.abs(predictions["trunk"][inside] - gt_motion), np.nan)
        metrics["head_height_m"] = distribution(motion[:, 0])
        metrics["head_velocity_mps"] = distribution(motion[:, 1:])
    return metrics


def plot_case(path, data, j, left, right, curves):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    t = data[f"raw_time_{j}"]
    near = (t >= left-100_000_000) & (t <= right+100_000_000)
    x = (t[near]-left) * 1e-9
    fig = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 1, sharex=True)
    for axis, ax in enumerate(axes):
        ax.plot(x, data[f"raw_pos_{j}"][near, axis], color="black", label="observed ground truth")
        for method, values in curves.items():
            ax.plot(x, values[near, axis], "--", label=method)
        ax.axvspan(0, (right-left)*1e-9, color="gray", alpha=.12)
        ax.set_ylabel("XYZ"[axis] + " [m]")
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel("Time from mask start [s]")
    fig.suptitle(str(data["segment_names"][j]))
    fig.savefig(path, dpi=125)


def evaluate(paths, checkpoint, dest, *, durations, patterns, samples, seed, device,
             batch_size, split="test", hermite=False):
    rng = np.random.default_rng(seed)
    splits = checkpoint_splits(checkpoint)
    report = {"split": split, "seed": seed, "durations_seconds": durations,
              "patterns": patterns, "cases": [], "skipped": [], "trajectory_case": None}
    if samples < 1 or not durations or any(not np.isfinite(d) or d <= 0 for d in durations):
        raise ValueError("Evaluation requires positive durations and samples")
    if not patterns or any(pattern not in PATTERNS for pattern in patterns):
        raise ValueError(f"Choose evaluation patterns from {list(PATTERNS)}")
    pooled = defaultdict(list)
    seen_bags = set()
    plotted_foot_second = False
    for path in paths:
        data = read_trial(path)
        meta = metadata(data)
        assert_held_out(meta, splits, split)
        if meta["bag_id"] in seen_bags:
            raise ValueError(f"Duplicate original evaluation bag: {meta['bag_id']}")
        seen_bags.add(meta["bag_id"])
        names = list(data["segment_names"])
        # predict_trial consumes only IMU and schema. Reuse precisely the same predictions across masks.
        predictions = predict_trial(data, checkpoint, device=device, batch_size=batch_size)
        # Sample based on reference availability alone. Missing IMUs must count as deferrals.
        clean = (np.isin(data["pos_source"], (OBSERVED, ALIGNED)).all(axis=1)
                 & np.isin(data["rot_source"], (OBSERVED, ALIGNED)).all(axis=1))
        rate = float(data["sample_rate_hz"])
        for duration in durations:
            steps = round(duration * rate)
            grid_starts = clean_starts(clean, steps)
            for pattern in patterns:
                segments = [names.index(n) for n in (PATTERNS[pattern] or names)]
                candidates = raw_clean_intervals(data, segments, grid_starts, steps)
                if not len(candidates):
                    report["skipped"].append({"trial": meta["bag_id"], "pattern": pattern, "seconds": duration,
                                              "reason": "no continuous measured interval with interior raw targets"})
                    continue
                for start in rng.choice(candidates, min(samples, len(candidates)), replace=False):
                    left, right = map(int, data["time_ns"][[start, start + steps]])
                    masked = mask_observations(data, segments, left, right)
                    case = {"trial": meta["bag_id"], "relative_bag": meta.get("relative_bag"),
                            "pattern": pattern, "seconds": duration, "start_ns": left,
                            "end_ns": right, "methods": {}}
                    curves = {}
                    for label in (["A", "B", "C", "D"] + (["D-linear-root"] if pattern == "all" else [])):
                        options = {"method": label[0], "hermite": hermite and label.startswith("D"),
                                   "use_trunk": label != "D-linear-root",
                                   "max_gap_seconds": (int(data["time_ns"][-1])-int(data["time_ns"][0]))*1e-9 + 1.}
                        restored, events = repair_trial(masked, predictions, **options)
                        case["methods"][label] = score(data, restored, predictions, segments, left, right,
                                                       events=events, pooled=pooled, group=(pattern, duration, label))
                        curves[label] = restored[f"raw_filled_pos_{segments[0]}"]
                    prefer = pattern == "foot" and abs(duration - 1.) < 1e-8
                    if not report["cases"] or (prefer and not plotted_foot_second):
                        plot_case(Path(dest) / "trajectory.png", data, segments[0], left, right, curves)
                        report["trajectory_case"] = {key: case[key] for key in ("trial", "pattern", "seconds", "start_ns")}
                        plotted_foot_second = prefer
                    report["cases"].append(case)
    report["summary"] = [
        {"pattern": pattern, "seconds": seconds, "method": method, "segment": name, "component": component,
         **_summarize(rows, component == "rotation")}
        for (pattern, seconds, method, name, component), rows in sorted(pooled.items())
    ]
    write_json(Path(dest) / "evaluation.json", report)
    return report
