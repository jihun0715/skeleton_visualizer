"""Ground-truth/prediction overlays for sequences of mocap segment origins."""

from collections.abc import Sequence
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

from .skeleton import skeleton_edges


GT_COLOR = "#2563eb"
PREDICTION_COLOR = "#f97316"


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

        figure = Figure(figsize=(10, 8))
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
    return plt.figure(figsize=(10, 8))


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
) -> tuple[Any, Any | None]:
    """Plot blue GT and orange predictions in their shared coordinate frame.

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
    if up_axis not in {"y", "z"}:
        raise ValueError("up_axis must be 'y' or 'z'.")
    edges = skeleton_edges(segment_names)
    output = Path(output) if output is not None else None
    if output is not None and output.suffix.lower() not in {".png", ".gif", ".mp4"}:
        raise ValueError("Visualization output must end in .png, .gif, or .mp4.")

    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter, writers
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    if output is not None and output.suffix.lower() == ".mp4" and not writers.is_available("ffmpeg"):
        raise RuntimeError("MP4 export requires ffmpeg on PATH; use .gif or .png otherwise.")

    figure = _make_figure(show)
    axes = figure.add_subplot(111, projection="3d")
    figure.subplots_adjust(bottom=0.16 if show else 0.08, top=0.88)
    points = np.concatenate((target.reshape(-1, 3), prediction.reshape(-1, 3)))
    lower, upper = points.min(axis=0), points.max(axis=0)
    center = (lower + upper) / 2
    half_width = max(float((upper - lower).max()) * 0.55, 0.05)
    for index, setter in enumerate((axes.set_xlim3d, axes.set_ylim3d, axes.set_zlim3d)):
        setter(center[index] - half_width, center[index] + half_width)
    axes.set_box_aspect((1, 1, 1))
    axes.set_xlabel("X (m)")
    axes.set_ylabel("Y (m)")
    axes.set_zlabel("Z (m)")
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
    axes.legend(loc="upper left")
    figure.text(
        0.5, 0.025,
        "Connected points are mocap segment origins, not anatomical joint centers.",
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
        # Pelvis is a fixed zero root in the learning target, so including it
        # would dilute the error compared with the evaluator's non-root MPJPE.
        mean_error_mm = (
            np.linalg.norm(target[frame, error_indices] - prediction[frame, error_indices], axis=-1).mean() * 1000
            if error_indices else 0.0
        )
        axes.set_title(
            f"{title}\nFrame {frame + 1}/{frame_count} | t={times[frame] - times[0]:.3f} s | "
            f"Mean origin error {mean_error_mm:.1f} mm",
            fontsize=12,
        )
        return gt_points, predicted_points, gt_lines, predicted_lines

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
