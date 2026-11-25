"""Ground-truth/prediction overlays for sequences of mocap segment origins."""

from collections.abc import Sequence
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

from .skeleton import skeleton_edges
from .labels import BALANCE_CLASSES
from .rotations import angular_error_degrees


GT_COLOR = "#2563eb"
PREDICTION_COLOR = "#f97316"
BALANCE_COLORS = {"left": "#7c3aed", "right": "#be185d", "balanced": "#047857"}


def predicted_ground_z(prediction, segment_names, trunk_motion):
    """Pelvis-relative floor: drawn trunk Z minus world height (GT or predicted)."""
    if "Trunk" not in segment_names:
        raise ValueError("Drawing the floor requires the Trunk segment")
    return prediction[:, list(segment_names).index("Trunk"), 2] - trunk_motion[:, 0]


def orientation_arrows(positions, rotations, valid, length):
    """Thin line-arrow geometry for all three local axes; lengths X > Y > Z."""
    positions, rotations = positions[valid], rotations[valid]
    if not len(positions):
        return np.empty((0, 2, 3))
    axes = rotations.swapaxes(-1, -2)
    lengths = length * np.array([1., 0.8, 0.6])
    vectors = axes * lengths[None, :, None]
    starts = np.broadcast_to(positions[:, None, :], vectors.shape)
    tips = starts + vectors
    side = np.roll(axes, 1, axis=1) * lengths[None, :, None] * 0.10
    wings = tips - vectors * 0.23
    return np.stack((np.stack((starts, tips), axis=-2),
                     np.stack((tips, wings + side), axis=-2),
                     np.stack((tips, wings - side), axis=-2)), axis=-3).reshape(-1, 2, 3)


def _validate_sequences(
    target: np.ndarray,
    prediction: np.ndarray,
    segment_names: Sequence[str],
    times: np.ndarray | None,
    sample_rate_hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    target = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if target.ndim != 3 or target.shape[-1] != 3:
        raise ValueError("target must have shape [frames, segments, 3].")
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape.")
    if target.shape[0] == 0 or target.shape[1] == 0:
        raise ValueError("At least one frame and one segment are required.")
    if len(segment_names) != target.shape[1]:
        raise ValueError("segment_names must match the number of segments.")
    if not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise ValueError("Pose coordinates must all be finite.")
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be finite and greater than zero.")
    if times is None:
        times = np.arange(target.shape[0], dtype=np.float64) / sample_rate_hz
    else:
        times = np.asarray(times, dtype=np.float64)
        if times.shape != (target.shape[0],) or not np.isfinite(times).all():
            raise ValueError("times must contain one finite timestamp per frame.")
        if len(times) > 1 and np.any(np.diff(times) <= 0):
            raise ValueError("times must be strictly increasing.")
    interval_seconds = (
        float(np.median(np.diff(times))) if len(times) > 1 else 1.0 / sample_rate_hz
    )
    return target, prediction, times, interval_seconds


def _make_figure(show: bool) -> Any:
    if not show:
        # No pyplot import or backend mutation: exports also work inside a
        # headless container and in an application that already uses pyplot.
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(14, 10))
        FigureCanvasAgg(figure)
        return figure

    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        raise RuntimeError(
            "Interactive visualization needs a display. Enable X11/Wayland "
            "forwarding, or export PNG/GIF/MP4 with show=False."
        )
    from matplotlib import pyplot as plt

    backend = str(plt.get_backend()).lower()
    if backend in {"agg", "pdf", "pgf", "ps", "svg", "template", "cairo"}:
        raise RuntimeError(
            f"Matplotlib backend {backend!r} cannot open an interactive window. "
            "Select a GUI backend (for example TkAgg), or export with show=False."
        )
    return plt.figure(figsize=(14, 10))


def visualize_sequence(
    target: np.ndarray,
    prediction: np.ndarray,
    segment_names: Sequence[str],
    *,
    times: np.ndarray | None = None,
    sample_rate_hz: float = 50,
    up_axis: str = "z",
    title: str = "Mocap and IMU posture estimate",
    output: Path | None = None,
    show: bool = True,
    balance_probabilities: np.ndarray | None = None,
    energy: np.ndarray | None = None,
    target_orientation: np.ndarray | None = None,
    prediction_orientation: np.ndarray | None = None,
    orientation_valid: np.ndarray | None = None,
    show_orientation: bool = True,
    orientation_arrow_length_m: float = 0.06,
    prediction_trunk_motion: np.ndarray | None = None,
    target_trunk_motion: np.ndarray | None = None,
    trunk_motion_valid: np.ndarray | None = None,
) -> tuple[Any, Any | None]:
    """Overlay blue GT and orange predictions in 3D/front/side/top views.

    Coordinates must be meters. Both arrays have shape ``[frames, segments, 3]``.
    Axes cover both complete sequences and keep an equal scale during playback.
    ``up_axis`` changes only the camera orientation, never the supplied data.
    ``times`` controls displayed timestamps and median playback interval; exports
    use that constant interval even if the original timestamps are irregular.

    PNG exports the first frame; GIF requires Pillow; MP4 requires ffmpeg on
    PATH. ``show=False`` never requires a display. The interactive viewer has
    play/pause and frame controls. Return figure and animation handles, which
    the figure also retains to prevent premature animation collection.
    """
    target, prediction, times, interval = _validate_sequences(
        target, prediction, segment_names, times, sample_rate_hz
    )
    supplied = [value is not None for value in (target_orientation, prediction_orientation, orientation_valid)]
    if any(supplied) and not all(supplied):
        raise ValueError("Supply predicted/target orientations and their validity mask together")
    if not np.isfinite(orientation_arrow_length_m) or orientation_arrow_length_m <= 0:
        raise ValueError("orientation_arrow_length_m must be positive")
    rotations_present = all(supplied)
    if rotations_present:
        target_orientation, prediction_orientation = np.asarray(target_orientation), np.asarray(prediction_orientation)
        orientation_valid = np.asarray(orientation_valid)
        shape = (*target.shape[:-1], 3, 3)
        if (target_orientation.shape != shape or prediction_orientation.shape != shape
                or orientation_valid.shape != target.shape[:-1] or orientation_valid.dtype != np.bool_):
            raise ValueError("Orientations need [T,J,3,3] and a boolean [T,J] validity mask")
        for rotations in (target_orientation[orientation_valid], prediction_orientation.reshape(-1, 3, 3)):
            gram = np.einsum('...ji,...jk->...ik', rotations, rotations)
            if (not np.isfinite(rotations).all() or not np.allclose(gram, np.eye(3), atol=1e-4)
                    or not np.allclose(np.linalg.det(rotations), 1, atol=1e-4)):
                raise ValueError("Visualization orientations must be proper rotation matrices")
    draw_orientation = rotations_present and show_orientation
    ground_z = target_ground_z = None
    if prediction_trunk_motion is not None:
        prediction_trunk_motion = np.asarray(prediction_trunk_motion, dtype=float)
        if prediction_trunk_motion.shape != (len(target), 4) or not np.isfinite(prediction_trunk_motion).all():
            raise ValueError("Trunk predictions must be finite [T,4]: height(m), body vx/vy/vz(m/s)")
        ground_z = predicted_ground_z(prediction, segment_names, prediction_trunk_motion)
    if (target_trunk_motion is None) != (trunk_motion_valid is None):
        raise ValueError("Supply trunk target and validity together")
    if target_trunk_motion is not None:
        target_trunk_motion, trunk_motion_valid = np.asarray(target_trunk_motion), np.asarray(trunk_motion_valid)
        if (target_trunk_motion.shape != (len(target), 4) or trunk_motion_valid.shape != (len(target), 4)
                or trunk_motion_valid.dtype != np.bool_ or not np.isfinite(target_trunk_motion[trunk_motion_valid]).all()):
            raise ValueError("Trunk targets/masks must have shape [T,4]")
        target_ground_z = np.full(len(target), np.nan)
        height_valid = trunk_motion_valid[:, 0]
        if height_valid.any():
            target_ground_z[height_valid] = predicted_ground_z(
                target[height_valid], segment_names, target_trunk_motion[height_valid],
            )
    show_trunk = prediction_trunk_motion is not None or target_trunk_motion is not None
    floor_series = [
        (label, color, style, values)
        for label, color, style, values in (
            ("GT floor", GT_COLOR, "-", target_ground_z),
            ("Predicted floor", PREDICTION_COLOR, "--", ground_z),
        ) if values is not None and np.isfinite(values).any()
    ]
    if (balance_probabilities is None) != (energy is None):
        raise ValueError("Supply both balance_probabilities and energy for the head overlay.")
    if balance_probabilities is not None:
        balance_probabilities = np.asarray(balance_probabilities, dtype=float)
        energy = np.asarray(energy, dtype=float)
        if (balance_probabilities.shape != (len(target), len(BALANCE_CLASSES))
                or not np.isfinite(balance_probabilities).all()
                or np.any(balance_probabilities < 0) or np.any(balance_probabilities > 1)
                or not np.allclose(balance_probabilities.sum(axis=1), 1, atol=1e-5)
                or energy.shape != (len(target),) or not np.isfinite(energy).all()
                or np.any(energy < 0) or np.any(energy > 100)):
            raise ValueError("Head overlay needs per-frame balance probabilities and energy in [0, 100].")
    if up_axis not in {"y", "z"}:
        raise ValueError("up_axis must be 'y' or 'z'.")
    edges = skeleton_edges(segment_names)
    output = Path(output) if output is not None else None
    if output is not None and output.suffix.lower() not in {".png", ".gif", ".mp4"}:
        raise ValueError("Visualization output must end in .png, .gif, or .mp4.")

    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter, writers
    from matplotlib.collections import LineCollection
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    if output is not None and output.suffix.lower() == ".mp4" and not writers.is_available("ffmpeg"):
        raise RuntimeError("MP4 export requires ffmpeg on PATH; use .gif or .png otherwise.")

    figure = _make_figure(show)
    axes = figure.add_subplot(221, projection="3d")
    figure.subplots_adjust(left=0.07, right=0.96, bottom=0.18 if show else 0.10,
                           top=(0.70 if energy is not None else 0.76) if show_trunk
                           else (0.79 if energy is not None else 0.85), hspace=0.42, wspace=0.22)
    heading = figure.suptitle(title, fontsize=14)
    badges = []
    if energy is not None:
        for x in (0.30, 0.73):
            badges.append(figure.text(
                x, 0.88, "", ha="center", va="center", fontsize=16, fontweight="bold", color="white",
                bbox={"boxstyle": "round,pad=0.6", "facecolor": "#334155", "edgecolor": "none"},
            ))
        figure.text(0.5, 0.835, "Window predictions; overlapping windows averaged",
                    ha="center", fontsize=9, color="#64748b")
    trunk_captions = []
    if show_trunk:
        for row, color in enumerate((GT_COLOR, PREDICTION_COLOR)):
            trunk_captions.append(figure.text(
                0.5, (0.795 if energy is not None else 0.86) - row * 0.028, "",
                ha="center", va="center", fontsize=12, color=color, family="monospace",
            ))
    axes.set_title("3D")
    points = np.concatenate((target.reshape(-1, 3), prediction.reshape(-1, 3)))
    lower, upper = points.min(axis=0), points.max(axis=0)
    for _, _, _, values in floor_series:
        valid_values = values[np.isfinite(values)]
        lower[2], upper[2] = min(lower[2], valid_values.min()), max(upper[2], valid_values.max())
    center = (lower + upper) / 2
    half_width = max(float((upper - lower).max()) * 0.55, 0.05)
    if draw_orientation:
        half_width += orientation_arrow_length_m
    for index, setter in enumerate((axes.set_xlim3d, axes.set_ylim3d, axes.set_zlim3d)):
        setter(center[index] - half_width, center[index] + half_width)
    axes.set_box_aspect((1, 1, 1))
    axes.set_xlabel("X (m)")
    axes.set_ylabel("Y (m)")
    axes.set_zlabel("Z (m)")
    for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
        axis.set_major_locator(MaxNLocator(nbins=4))
    axes.view_init(elev=18, azim=-60, vertical_axis=up_axis)
    gt_points, = axes.plot([], [], [], linestyle="", marker="o", markersize=5,
                           color=GT_COLOR, label="GT mocap")
    predicted_points, = axes.plot([], [], [], linestyle="", marker="o", markersize=4,
                                  color=PREDICTION_COLOR, label="IMU prediction")
    gt_lines = Line3DCollection([], colors=GT_COLOR, linewidths=2.0, alpha=0.85)
    predicted_lines = Line3DCollection([], colors=PREDICTION_COLOR, linewidths=2.0, alpha=0.85)
    # Already-3D collections need no conversion; disabling autolim also allows
    # subsets without any edges and preserves the shared sequence-wide limits.
    axes.add_collection(gt_lines, autolim=False)
    axes.add_collection(predicted_lines, autolim=False)
    floors = []
    floor_lines = []
    for label, color, style, values in floor_series:
        floor = Poly3DCollection([], facecolors=color, edgecolors=color, linewidths=0.8,
                                 linestyles=style, alpha=0.16, label=label)
        axes.add_collection(floor, autolim=False)
        floors.append((values, floor))
    orientation_lines = []
    if draw_orientation:
        for color in (GT_COLOR, PREDICTION_COLOR):
            arrows = Line3DCollection([], colors=color, linewidths=0.65, alpha=0.95)
            axes.add_collection(arrows, autolim=False)
            orientation_lines.append(arrows)
    if not floors:
        axes.legend(loc="upper left")
    else:
        axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8, frameon=False)
    # X is forward; the remaining horizontal axis is lateral. Projection only:
    # neither the 3D camera option nor these views transforms pose coordinates.
    vertical = 2 if up_axis == "z" else 1
    lateral = 1 if up_axis == "z" else 2
    projections = []
    for subplot, (view_name, dimensions) in enumerate((
        ("Front", (lateral, vertical)), ("Side", (0, vertical)), ("Top", (lateral, 0)),
    ), start=2):
        view = figure.add_subplot(2, 2, subplot)
        view.set_title(view_name)
        view.set_xlabel(f"{'XYZ'[dimensions[0]]} (m)")
        view.set_ylabel(f"{'XYZ'[dimensions[1]]} (m)")
        view.set_xlim(center[dimensions[0]] - half_width, center[dimensions[0]] + half_width)
        view.set_ylim(center[dimensions[1]] - half_width, center[dimensions[1]] + half_width)
        view.set_aspect("equal", adjustable="box")
        view.grid(alpha=0.2)
        gt_dots, = view.plot([], [], "o", markersize=4, color=GT_COLOR)
        pred_dots, = view.plot([], [], "o", markersize=3, color=PREDICTION_COLOR)
        gt_edges = LineCollection([], colors=GT_COLOR, linewidths=2, alpha=0.85)
        pred_edges = LineCollection([], colors=PREDICTION_COLOR, linewidths=2, alpha=0.85)
        view.add_collection(gt_edges, autolim=False)
        view.add_collection(pred_edges, autolim=False)
        projections.append((dimensions, gt_dots, pred_dots, gt_edges, pred_edges))
        if 2 in dimensions:
            for label, color, style, values in floor_series:
                draw_line = view.axhline if dimensions[1] == 2 else view.axvline
                line = draw_line(0, color=color, linestyle=style, linewidth=1, label=label)
                floor_lines.append((values, dimensions[1] == 2, line))
        if draw_orientation:
            for color in (GT_COLOR, PREDICTION_COLOR):
                arrows = LineCollection([], colors=color, linewidths=0.65, alpha=0.95)
                view.add_collection(arrows, autolim=False)
                orientation_lines.append(arrows)
    figure.text(
        0.5, 0.025,
        "Connected points: mocap segment origins." + (
            "  Thin arrows: local X/Y/Z (long/medium/short); blue GT, orange prediction."
            if draw_orientation else " Not anatomical joint centers."),
        ha="center", fontsize=9, color="#4b5563",
    )
    frame_count = len(target)
    edge_indices = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    error_indices = [
        index for index, name in enumerate(segment_names)
        if "".join(character.lower() for character in name if character.isalnum()) != "pelvis"
    ]

    def render(frame: int) -> tuple[Any, ...]:
        frame = int(frame)
        gt_points.set_data_3d(*target[frame].T)
        predicted_points.set_data_3d(*prediction[frame].T)
        gt_lines.set_segments(target[frame][edge_indices])
        predicted_lines.set_segments(prediction[frame][edge_indices])
        artists = [gt_points, predicted_points, gt_lines, predicted_lines, heading]
        for values, floor in floors:
            z = values[frame]
            floor.set_visible(np.isfinite(z))
            x0, x1 = center[0] - half_width * .8, center[0] + half_width * .8
            y0, y1 = center[1] - half_width * .8, center[1] + half_width * .8
            if np.isfinite(z):
                floor.set_verts([[(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]])
            artists.append(floor)
        for values, horizontal, line in floor_lines:
            z = values[frame]
            line.set_visible(np.isfinite(z))
            if np.isfinite(z):
                (line.set_ydata if horizontal else line.set_xdata)([z, z])
            artists.append(line)
        if trunk_captions:
            for caption, label, motion, valid in (
                (trunk_captions[0], "GT", target_trunk_motion, trunk_motion_valid),
                (trunk_captions[1], "PRED", prediction_trunk_motion, None),
            ):
                values = [
                    (f"{motion[frame, i]:.3f}" if i == 0 else f"{motion[frame, i]:+.3f}")
                    if motion is not None and (valid is None or valid[frame, i]) else "N/A"
                    for i in range(4)
                ]
                caption.set_text(
                    f"TRUNK {label:4s} | height {values[0]:>6s} m | BODY velocity (m/s): "
                    f"vx {values[1]:>6s}  vy {values[2]:>6s}  vz {values[3]:>6s}"
                )
            artists.extend(trunk_captions)
        if draw_orientation:
            gt_arrows = orientation_arrows(target[frame], target_orientation[frame],
                                           orientation_valid[frame], orientation_arrow_length_m)
            pred_arrows = orientation_arrows(prediction[frame], prediction_orientation[frame],
                                             np.ones(len(segment_names), dtype=bool), orientation_arrow_length_m)
            orientation_lines[0].set_segments(gt_arrows)
            orientation_lines[1].set_segments(pred_arrows)
            for i, (dimensions, *_) in enumerate(projections):
                orientation_lines[2 + i*2].set_segments(gt_arrows[..., list(dimensions)])
                orientation_lines[3 + i*2].set_segments(pred_arrows[..., list(dimensions)])
            artists.extend(orientation_lines)
        if badges:
            probabilities = balance_probabilities[frame]
            choice = int(probabilities.argmax())
            label = BALANCE_CLASSES[choice]
            badges[0].set_text(f"BALANCE: {label.upper()}  |  {probabilities[choice]:.0%}")
            badges[0].get_bbox_patch().set_facecolor(BALANCE_COLORS[label])
            badges[1].set_text(f"ENERGY: {energy[frame]:.1f} / 100")
            badges[1].get_bbox_patch().set_facecolor("#b45309")
            artists.extend(badges)
        for dimensions, gt_dots, pred_dots, gt_edges, pred_edges in projections:
            gt_xy = target[frame][:, dimensions]
            pred_xy = prediction[frame][:, dimensions]
            gt_dots.set_data(*gt_xy.T)
            pred_dots.set_data(*pred_xy.T)
            gt_edges.set_segments(gt_xy[edge_indices])
            pred_edges.set_segments(pred_xy[edge_indices])
            artists.extend((gt_dots, pred_dots, gt_edges, pred_edges))
        # Pelvis is a fixed zero root in the learning target, so including it
        # would dilute the error compared with the evaluator's non-root MPJPE.
        mean_error_mm = (
            np.linalg.norm(target[frame, error_indices] - prediction[frame, error_indices], axis=-1).mean() * 1000
            if error_indices else 0.0
        )
        rotation_caption = ""
        if rotations_present and orientation_valid[frame].any():
            angle = angular_error_degrees(prediction_orientation[frame], target_orientation[frame])
            rotation_caption = f" | Rotation error {angle[orientation_valid[frame]].mean():.1f} deg"
        heading.set_text(
            f"{title}\nFrame {frame + 1}/{frame_count} | t={times[frame] - times[0]:.3f} s | "
            f"Mean origin error {mean_error_mm:.1f} mm{rotation_caption}",
        )
        return tuple(artists)

    render(0)
    animation = None
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.suffix.lower() == ".png":
            figure.savefig(output, dpi=150)
        else:
            animation = FuncAnimation(
                figure, render, frames=range(frame_count), interval=interval * 1000,
                blit=False, repeat=False,
            )
            writer = (
                PillowWriter(fps=1.0 / interval) if output.suffix.lower() == ".gif"
                else FFMpegWriter(fps=1.0 / interval, codec="libx264")
            )
            animation.save(str(output), writer=writer, dpi=100)
            render(0)

    if show and frame_count > 1:
        from matplotlib.widgets import Button, Slider

        slider = Slider(figure.add_axes((0.24, 0.085, 0.64, 0.025)), "Frame", 0,
                        frame_count - 1, valinit=0, valstep=1, valfmt="%d")
        button = Button(figure.add_axes((0.10, 0.075, 0.09, 0.045)), "Pause")
        state = {"frame": 0, "playing": True}

        def seek(value: float) -> None:
            state["frame"] = int(value)
            render(state["frame"])
            figure.canvas.draw_idle()

        def tick(_: int) -> tuple[Any, ...]:
            if state["playing"]:
                state["frame"] = (state["frame"] + 1) % frame_count
                slider.set_val(state["frame"])
            return render(state["frame"])

        def toggle(_: Any) -> None:
            state["playing"] = not state["playing"]
            button.label.set_text("Pause" if state["playing"] else "Play")
            figure.canvas.draw_idle()

        slider.on_changed(seek)
        button.on_clicked(toggle)
        animation = FuncAnimation(
            figure, tick, init_func=lambda: render(0), frames=range(frame_count),
            interval=interval * 1000, blit=False, repeat=True, cache_frame_data=False,
        )
        figure._posture_widgets = (slider, button)

    figure._posture_animation = animation
    if show:
        from matplotlib import pyplot as plt

        plt.show()
    return figure, animation
