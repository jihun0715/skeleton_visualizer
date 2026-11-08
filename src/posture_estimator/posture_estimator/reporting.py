"""Headless PNG diagnostics and multi-bag visualization exports."""

import json
from pathlib import Path
import re

import numpy as np

from .visualization import GT_COLOR, PREDICTION_COLOR, visualize_sequence
from .rotations import angular_error_degrees
from .labels import BALANCE_CLASSES


def _figure(size):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(figure)
    return figure


def _save(figure, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    figure.clear()
    return path


def _normalized(name):
    return "".join(character.lower() for character in name if character.isalnum())


def sequence_errors(target, prediction, names, root_index):
    """Errors in mm for unique clip timestamps, after prediction averaging."""
    distances = np.linalg.norm(np.asarray(prediction) - np.asarray(target), axis=-1) * 1000
    nonroot = [index for index in range(len(names)) if index != root_index]
    lower = [index for index in nonroot if _normalized(names[index]) in {
        "lthigh", "rthigh", "lshank", "rshank", "lfoot", "rfoot",
    }]
    return {
        "full_body": distances[:, nonroot].mean(axis=1) if nonroot else np.zeros(len(distances)),
        "lower_body": distances[:, lower].mean(axis=1) if lower else None,
        "per_segment": dict(zip(names, distances.mean(axis=0).tolist())),
    }


def plot_segment_errors(values, path, *, title, root_name, caption):
    names = [name for name in values if name != root_name]
    figure = _figure((10, max(4, len(names) * 0.3 + 1.5)))
    axes = figure.subplots()
    errors = [values[name] for name in names]
    colors = ["#0d9488" if _normalized(name) in {
        "lthigh", "rthigh", "lshank", "rshank", "lfoot", "rfoot",
    } else "#64748b" for name in names]
    bars = axes.barh(names, errors, color=colors)
    axes.invert_yaxis()
    axes.bar_label(bars, fmt="%.1f", padding=4, fontsize=9)
    axes.set_xlim(0, max(max(errors, default=0) * 1.2, 1))
    axes.set_xlabel("Mean segment-origin error (mm); pelvis excluded")
    axes.set_title(f"{title}\n{caption}", fontsize=11)
    axes.grid(axis="x", alpha=0.2)
    axes.set_axisbelow(True)
    return _save(figure, path)


def plot_clip_diagnostics(target, prediction, names, times, root_index, directory, title):
    directory = Path(directory)
    errors = sequence_errors(target, prediction, names, root_index)
    relative_time = np.asarray(times) - times[0]
    caption = "Unique clip timestamps; overlapping predictions averaged; clean GT"
    figure = _figure((12, 4))
    axes = figure.subplots()
    axes.plot(relative_time, errors["full_body"], color="#475569", label="Full body (excluding pelvis)")
    if errors["lower_body"] is not None:
        axes.plot(relative_time, errors["lower_body"], color="#0d9488", label="Lower body")
    axes.set(xlabel="Time in clip (s)", ylabel="Mean origin error (mm)", ylim=(0, None))
    axes.set_title(f"{title} — error over time\n{caption}", fontsize=11)
    axes.grid(alpha=0.2)
    axes.legend()
    files = {"error_over_time": str(_save(figure, directory / "error_over_time.png"))}
    files["per_segment_error"] = str(plot_segment_errors(
        errors["per_segment"], directory / "per_segment_error.png", title=f"{title} — error by segment",
        root_name=names[root_index], caption=caption,
    ))

    foot_indices = {_normalized(name): index for index, name in enumerate(names)}
    figure = _figure((12, 8))
    axes = figure.subplots(3, 2, squeeze=False, sharex=True)
    for column, (foot, label) in enumerate((("lfoot", "Left foot"), ("rfoot", "Right foot"))):
        index = foot_indices.get(foot)
        for coordinate, axis_name in enumerate("XYZ"):
            axis = axes[coordinate, column]
            axis.set_ylabel(f"{axis_name} (m)")
            axis.grid(alpha=0.2)
            if coordinate == 0:
                axis.set_title(label)
            if coordinate == 2:
                axis.set_xlabel("Time in clip (s)")
            if index is None:
                axis.text(0.5, 0.5, f"{label} absent from target schema", ha="center", transform=axis.transAxes)
                continue
            axis.plot(relative_time, target[:, index, coordinate], color=GT_COLOR, label="GT mocap")
            axis.plot(relative_time, prediction[:, index, coordinate], color=PREDICTION_COLOR,
                      linestyle="--", label="IMU prediction")
            if coordinate == 0:
                axis.legend()
    figure.suptitle(f"{title} — foot XYZ trajectories\nPelvis-relative, yaw-normalized segment origins", fontsize=13)
    files["foot_xyz"] = str(_save(figure, directory / "foot_xyz.png"))
    return files


def plot_training_history(history, path, *, title="Training history"):
    """Plot only recorded epochs/splits; never invent a validation curve."""
    if not history:
        return None
    series = [
        ("loss_total", "Total loss"), ("mpjpe_mm", "Full-body MPJPE (mm)"),
        ("lower_body_mpjpe_mm", "Lower-body MPJPE (mm)"),
    ]
    if any("loss_pose" in (entry.get("train") or {}) for entry in history):
        series.extend((("loss_pose", "Pose loss"), ("balance_accuracy", "Balance accuracy (0–1)"),
                       ("energy_mae", "Energy MAE (points)")))
    if any("orientation_error_deg" in (entry.get("train") or {}) for entry in history):
        series.extend((("orientation_error_deg", "Orientation error (deg)"),
                       ("lower_body_orientation_error_deg", "Lower-body orientation (deg)"),
                       ("loss_orientation", "Orientation chordal loss")))
    if any("trunk_height_m_mae" in (entry.get("train") or {}) for entry in history):
        series.extend((("trunk_height_m_mae", "Trunk height MAE (m)"),
                       ("trunk_velocity_mps_mae", "Body velocity coordinate MAE (m/s)"),
                       ("loss_trunk", "Trunk height + velocity MSE")))
    rows = (len(series) + 2) // 3
    figure = _figure((15, 4.5 * rows))
    axes = figure.subplots(rows, 3, squeeze=False).reshape(-1)
    for axis, (key, label) in zip(axes, series):
        for split, color in (("train", GT_COLOR), ("validation", PREDICTION_COLOR)):
            epochs = [entry["epoch"] for entry in history]
            values = [(entry.get(split) or {}).get(key) for entry in history]
            values = np.asarray([np.nan if value is None else value for value in values], dtype=float)
            if np.isfinite(values).any():
                axis.plot(epochs, values, marker="o", markersize=3, color=color, label=split.capitalize())
        axis.set(xlabel="Epoch", ylabel=label, ylim=(0, None))
        if key == "balance_accuracy":
            axis.set_ylim(0, 1)
        axis.grid(alpha=0.2)
        if axis.lines:
            axis.legend()
        else:
            axis.text(0.5, 0.5, "Not recorded", ha="center", transform=axis.transAxes)
    figure.suptitle(f"{title}\nTraining may use augmentation/dropout; validation uses clean inputs/targets", fontsize=12)
    return _save(figure, path)


def plot_orientation_diagnostics(rotations, names, times, directory, title):
    errors = angular_error_degrees(rotations["prediction_orientation"], rotations["target_orientation"])
    valid = rotations["orientation_valid"]
    counts = valid.sum(axis=1)
    per_frame = np.divide(np.where(valid, errors, 0).sum(axis=1), counts,
                          out=np.full(len(times), np.nan), where=counts > 0)
    segment_counts = valid.sum(axis=0)
    per_segment = np.divide(np.where(valid, errors, 0).sum(axis=0), segment_counts,
                            out=np.full(len(names), np.nan), where=segment_counts > 0)
    figure = _figure((14, 5))
    time_axis, segment_axis = figure.subplots(1, 2)
    time_axis.plot(times, per_frame, color=PREDICTION_COLOR)
    time_axis.set(xlabel="Time (s)", ylabel="Mean rotation error (deg)", ylim=(0, 180))
    segment_axis.barh(names, per_segment, color=PREDICTION_COLOR)
    segment_axis.set(xlabel="Mean rotation error (deg)", xlim=(0, 180))
    figure.suptitle(f"{title} — orientation error (valid GT only; includes pelvis)")
    return _save(figure, Path(directory) / "orientation_error.png")


def plot_trunk_diagnostics(motion, times, directory, title):
    figure = _figure((12, 7))
    axes = figure.subplots(2, 2).reshape(-1)
    for component, (axis, label) in enumerate(zip(axes, ("Height above world Z=0 (m)",
                                                        "Body vx (m/s)", "Body vy (m/s)", "Body vz (m/s)"))):
        valid = motion["trunk_motion_valid"][:, component]
        axis.plot(times, np.where(valid, motion["target_trunk_motion"][:, component], np.nan),
                  color=GT_COLOR, label="GT")
        axis.plot(times, motion["prediction_trunk_motion"][:, component],
                  color=PREDICTION_COLOR, linestyle="--", label="Prediction")
        axis.set(xlabel="Time in clip (s)", ylabel=label)
        axis.legend()
        axis.grid(alpha=0.2)
    figure.suptitle(f"{title} — trunk motion; overlapping predictions averaged")
    return _save(figure, Path(directory) / "trunk_motion.png")


def export_visualizations(collector, schema, output, visualization_output, up_axis, metrics, history, epoch, *,
                          show_orientation=True, orientation_arrow_length_m=0.06):
    """Save every clip/report before the caller opens a blocking GUI window."""
    output = Path(output)
    report_root = output / "visualizations"
    report_root.mkdir(parents=True, exist_ok=True)
    summary = plot_segment_errors(
        metrics["per_segment_mm"], report_root / "per_segment_error_all_test.png",
        title="All test windows — error by segment", root_name=schema["segment_names"][schema["root_index"]],
        caption="Window-frame weighted; overlapping timestamps counted per window; clean GT",
    )
    training = plot_training_history(history, report_root / "training_curves.png",
                                     title=f"History stored in evaluated checkpoint (epoch {epoch})")
    manifest = {
        "selection": "First distinct source bags in sorted test-file order; one directory/group per bag",
        "max_sequences": collector.max_sequences, "max_frames_per_sequence": collector.max_frames,
        "clip_aggregation": "Unique timestamps; predictions averaged across overlapping windows; clean GT",
        "head_aggregation": "Window balance probabilities and energy averaged at each covered timestamp",
        "orientation_aggregation": "Matrix means projected onto SO(3); invalid GT excluded from angular metrics/arrows",
        "orientation_arrows": {"enabled": show_orientation, "length_m": orientation_arrow_length_m,
                               "axes": "local X/Y/Z with lengths 1.0/0.8/0.6; blue GT, orange prediction"},
        "target_transform": schema["target_transform"],
        "trunk_definition": schema.get("trunk_definition"),
        "all_test_per_segment_error": str(summary),
        "training_curves": str(training) if training else None,
        "checkpoint_epoch": epoch, "clips": [],
    }
    for number, clip in enumerate(collector.clips.values(), 1):
        target, prediction, times = clip.arrays()
        heads = clip.head_arrays()
        rotations = clip.orientation_arrays()
        motion = clip.trunk_arrays()
        label = Path(clip.source[0]).name if clip.source[0] else clip.directory.name
        print(f"Export visualization {number}/{len(collector.clips)}: {label}", flush=True)
        safe_label = re.sub(r"[^\w.-]+", "_", label)[:80] or "bag"
        directory = report_root / f"{number:02d}_{safe_label}"
        files = plot_clip_diagnostics(target, prediction, schema["segment_names"], times,
                                      schema["root_index"], directory, label)
        if rotations:
            files["orientation_error"] = str(plot_orientation_diagnostics(
                rotations, schema["segment_names"], times, directory, label))
        if motion:
            files["trunk_motion"] = str(plot_trunk_diagnostics(motion, times, directory, label))
        preview_path = output / ("preview.npz" if number == 1 else f"preview_{number:02d}.npz")
        np.savez_compressed(
            preview_path, target_pose=target, pred_pose=prediction, time=times,
            time_ns=np.asarray(sorted(clip.frames), dtype=np.int64),
            segment_names=np.asarray(schema["segment_names"]),
            target_transform_json=np.asarray(json.dumps(schema["target_transform"])),
            source_json=np.asarray(json.dumps(clip.metadata)),
            **({"pred_trunk_motion": motion["prediction_trunk_motion"],
                "target_trunk_motion": motion["target_trunk_motion"],
                "trunk_motion_valid": motion["trunk_motion_valid"],
                "trunk_definition_json": np.asarray(json.dumps(schema["trunk_definition"]))} if motion else {}),
            **({"balance_probabilities": heads["balance_probabilities"],
                "balance_classes": np.asarray(BALANCE_CLASSES), "pred_energy": heads["energy"]} if heads else {}),
            **({"pred_orientation": rotations["prediction_orientation"],
                "target_orientation": rotations["target_orientation"],
                "orientation_valid": rotations["orientation_valid"]} if rotations else {}),
        )
        files["preview"] = str(preview_path)
        if visualization_output is not None:
            base = Path(visualization_output)
            destination = base if number == 1 else base.with_name(f"{base.stem}_{number:02d}{base.suffix}")
            figure, _ = visualize_sequence(
                target, prediction, schema["segment_names"], times=times,
                **heads, **rotations, **motion, show_orientation=show_orientation,
                orientation_arrow_length_m=orientation_arrow_length_m,
                sample_rate_hz=schema["sample_rate_hz"], up_axis=up_axis,
                title=f"{label}: pelvis-relative, yaw-normalized pose", output=destination, show=False,
            )
            figure.clear()
            files["overlay"] = str(destination)
        manifest["clips"].append({
            "number": number, "source_bag": clip.source[0], "source_fingerprint": clip.source[1],
            "group": clip.source[2], "directory": str(clip.directory),
            "frames": len(times), "duration_seconds": float(times[-1] - times[0]),
            "first_time_ns": min(clip.frames), "last_time_ns": max(clip.frames), "files": files,
        })
    (report_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
