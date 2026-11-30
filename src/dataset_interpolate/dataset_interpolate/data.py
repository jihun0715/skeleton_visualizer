"""Present clean windows of continuous nine-IMU trials to the posture training loop."""
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from .alignment import MODEL_MAX_GAP_NS
from .imu import INPUT_LAYOUT, EULER_CONVENTION, input_columns
from .schema import SCHEMA, metadata, read_trial
from .storage import trial_paths
from .transforms import TARGET_TRANSFORM
from .trunk import TRUNK_DEFINITION
from .windows import ACC_DIVISOR, CHANNELS, contract, features, labels, window_starts


def discover_windows(roots):
    return sorted(set(trial_paths(roots)))


class WindowDataset:
    def __init__(self, paths, expected_schema=None, *, imu_orientation=None, stride=1,
                 window_frames=None):
        mode = imu_orientation or (expected_schema or {}).get("imu_orientation", "none")
        self.schema = expected_schema
        self.trials = []
        self.starts = []
        self.paths = []
        self.bag_counts = {}
        self.subjects = set()
        for path in tqdm(paths, desc="Preparing continuous trials", unit="bag"):
            data = read_trial(path)
            layout = contract(data)
            width = window_frames or round(layout["sample_rate_hz"])
            schema = {**layout, "trial_schema": SCHEMA, "imu_orientation": mode, "input_dim": 9 * CHANNELS[mode],
                      "input_layout": INPUT_LAYOUT, "input_columns": input_columns(mode).tolist(),
                      "imu_euler_convention": EULER_CONVENTION,
                      "window_frames": width, "root_index": layout["segment_names"].index("Pelvis"),
                      "target_transform": TARGET_TRANSFORM, "trunk_definition": TRUNK_DEFINITION,
                      "feature_config": {"feature_acc_divisor": ACC_DIVISOR},
                      "alignment_max_gap_ms": MODEL_MAX_GAP_NS / 1e6}
            if self.schema is not None and schema != self.schema:
                raise ValueError(f"{path}: incompatible sensor layout, sample rate, targets or window length")
            self.schema = schema
            info = metadata(data)
            bag = info["bag_id"]
            if bag in self.bag_counts:
                raise ValueError(f"Duplicate original bag: {bag}")
            if info.get("subject_id"):
                self.subjects.add(str(info["subject_id"]))
            x, usable = features(data, mode)
            targets, pose_valid = labels(data, layout["segment_names"])
            # Rotation and trunk masks select individual targets in the loss.
            starts = window_starts(usable & pose_valid, width, stride)
            self.bag_counts[bag] = len(starts)
            self.starts.append(starts)
            self.paths.extend([Path(path)] * len(starts))
            self.trials.append((dict(x=x, y=targets["pose"], orientation=targets["rotation"],
                                     orientation_valid=targets["rot_ok"], trunk_motion=targets["trunk"],
                                     trunk_motion_valid=targets["trunk_ok"], time_ns=data["time_ns"]),
                                dict(source_bag=info.get("source_bag", str(path)),
                                     source_fingerprint=bag, group=info.get("group"))))
        self.ends = np.cumsum([len(s) for s in self.starts])
        if not len(self):
            raise ValueError(f"No clean windows in {len(paths)} trials (first: {paths[0] if paths else 'none'})")

    def __len__(self):
        return len(self.paths)

    def read_window(self, index):
        trial = int(np.searchsorted(self.ends, index, side="right"))
        previous = self.ends[trial - 1] if trial else 0
        start = self.starts[trial][index - previous]
        arrays, info = self.trials[trial]
        take = slice(start, start + self.schema["window_frames"])
        return {**{key: values[take] for key, values in arrays.items()}, "metadata": info}

    def __getitem__(self, index):
        window = self.read_window(index)
        del window["metadata"]
        return {**window, "index": index}
