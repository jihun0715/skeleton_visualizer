"""Window-level supervision inferred from the current dataset directory tree."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re


BALANCE_CLASSES = ("left", "right", "balanced")
TASK_SCHEMA = {
    "balance_classes": list(BALANCE_CLASSES),
    "energy_range": [0.0, 100.0],
    "auxiliary_scope": "one prediction per window; temporal mean pooling",
    "path_label_version": 1,
}


@dataclass(frozen=True)
class WindowLabel:
    task: str = "pose"
    balance_target: int = -1
    energy_target: float = 0.0
    energy_mask: bool = False


def _parse_directory(directory: Path) -> WindowLabel | None:
    name = directory.name.lower()
    if name in BALANCE_CLASSES:
        return WindowLabel(task="balance", balance_target=BALANCE_CLASSES.index(name))
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", name):
        value = float(name)
        if not 0 <= value <= 100:
            raise ValueError(f"{directory}: energy directory label must be in [0, 100]")
        return WindowLabel(task="energy", energy_target=value, energy_mask=True)
    return None


def label_from_path(path: str | Path) -> WindowLabel:
    """Read <action>/<label>/rosbag2_.../*.npz, without consulting old metadata.

    The label is immediately above the bag. For exports with custom bag names,
    also accept <label>/<bag>/*.npz or <label>/*.npz. Higher numeric directories
    (subject IDs, dates, etc.) and labels embedded in filenames are not scanned.
    Unlabelled paths retain pose supervision only.
    """
    path = Path(path)
    for directory in path.parents:
        if directory.name.lower().startswith(("rosbag2_", "rosbag_")):
            return _parse_directory(directory.parent) or WindowLabel()
    return _parse_directory(path.parent) or _parse_directory(path.parent.parent) or WindowLabel()


def summarize_labels(labels):
    tasks = Counter(label.task for label in labels)
    classes = Counter(BALANCE_CLASSES[label.balance_target] for label in labels if label.task == "balance")
    return {
        "windows": len(labels), "pose_windows": len(labels),
        "balance_windows": tasks["balance"], "energy_windows": tasks["energy"],
        "pose_only_windows": tasks["pose"],
        "balance_classes": {name: classes[name] for name in BALANCE_CLASSES},
        "energy_values": sorted({label.energy_target for label in labels if label.energy_mask}),
    }
