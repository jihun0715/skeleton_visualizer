"""Offline, overlapping-window inference for the nine-IMU pose/trunk estimator."""
import numpy as np
import torch
from tqdm.auto import tqdm

from .model import ModelConfig, PoseEstimator
from .rotations import project_to_so3
from .runtime import decode_checkpoint
from .trunk import TRUNK_DEFINITION
from .windows import ACC_DIVISOR, CHANNELS, contract, features, window_starts

LEGACY_FORMAT = "dataset_interpolate.9imu_pose_trunk.v1"


def _read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a nine-IMU pose/trunk checkpoint")
    if checkpoint.get("format") == LEGACY_FORMAT:
        mode = checkpoint.get("mode")
        if mode not in CHANNELS or checkpoint.get("acc_divisor") != ACC_DIVISOR:
            raise ValueError("Unsupported v1 checkpoint input preprocessing")
        arch, segments = checkpoint["architecture"], checkpoint["layout"]["segment_names"]
        if (arch["input_dim"] != 9 * CHANNELS[mode] or arch["segment_count"] != len(segments)
                or arch["pelvis_index"] != segments.index("Pelvis") or checkpoint["window_frames"] < 2
                or len(checkpoint["rotation_supervised"]) != len(segments) or len(checkpoint["trunk_supervised"]) != 4):
            raise ValueError("Inconsistent v1 checkpoint architecture or supervision masks")
    elif checkpoint.get("format") != "dataset_interpolate.pose_trunk.v2":
        raise ValueError("Expected a nine-IMU pose/trunk checkpoint")
    return checkpoint


def checkpoint_splits(path):
    checkpoint = _read_checkpoint(path)
    if checkpoint["format"] == LEGACY_FORMAT:
        return {key: checkpoint[key] for key in
                ("train_bag_ids", "val_bag_ids", "train_subject_ids", "val_subject_ids")}
    return checkpoint["splits"]


def load_evaluation_checkpoint(path):
    """Load the estimator and split manifest once for the entire evaluation."""
    checkpoint = _read_checkpoint(path)
    if checkpoint.get("format") == LEGACY_FORMAT:
        # v1 stored the same FC and LSTM parameters under flat module names.
        arch = dict(checkpoint["architecture"])
        config = ModelConfig(num_segments=arch.pop("segment_count"), root_index=arch.pop("pelvis_index"), **arch)
        model = PoseEstimator(config)
        renames = {"projection": "backbone.input_projection", "encoder": "backbone.temporal_encoder",
                   "nonroot": "nonroot_indices"}
        state = {}
        for name, value in checkpoint["model"].items():
            base, dot, suffix = name.partition(".")
            state[renames.get(base, base) + dot + suffix] = value
        model.load_state_dict(state)
        splits = {key: checkpoint[key] for key in
                  ("train_bag_ids", "val_bag_ids", "train_subject_ids", "val_subject_ids")}
        return (checkpoint, model), splits
    saved, model = decode_checkpoint(checkpoint)
    return prepared_prediction(saved, model), saved["splits"]


def prepared_prediction(saved, model):
    """Prepare trial inference from an already decoded pose/trunk v2 checkpoint."""
    schema = saved["schema"]
    config = saved["train_config"]
    layout = {key: schema[key] for key in ("imu_names", "imu_topics", "segment_names", "sample_rate_hz")}
    # A partially labelled training set may contain no GT for a particular output.
    epochs = [entry["train"] for entry in saved["history"]]
    rotation_supervised = [
        config["orientation_weight"] > 0 and any(e["per_segment_orientation_count"][name] > 0 for e in epochs)
        for name in schema["segment_names"]
    ]
    trunk_supervised = [
        config["trunk_weight"] > 0 and any(e[f"trunk_{component}_mae"] is not None for e in epochs)
        for component in TRUNK_DEFINITION["components"]
    ]
    return dict(layout=layout, mode=schema["imu_orientation"], window_frames=schema["window_frames"],
                rotation_supervised=rotation_supervised, trunk_supervised=trunk_supervised), model


def predict_trial(data, checkpoint, *, device='cpu', batch_size=64, progress=False, prepared=None):
    """IMU-only inference at every covered timestamp, without any pose/trunk target access."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    if prepared is None:
        prepared, _ = load_evaluation_checkpoint(checkpoint)
    saved, model = prepared
    layout = contract(data)
    for key, value in saved['layout'].items():
        if layout.get(key) != value:
            raise ValueError(f'Incompatible {key} in prediction trial')
    x, good = features(data, saved['mode'])
    width = saved['window_frames']
    starts = window_starts(good, width)
    n, j = len(x), len(layout['segment_names'])
    totals = {key: np.zeros(shape, dtype=np.float64) for key, shape in
              [('pose', (n, j, 3)), ('rotation', (n, j, 3, 3)), ('trunk', (n, 4))]}
    count = np.zeros(n, dtype=np.int64)
    model.to(device)
    model.eval()
    batches = range(0, len(starts), batch_size)
    with torch.inference_mode(), tqdm(batches, desc="Predicting IMU windows", unit="batch",
                                      disable=not progress, leave=False, dynamic_ncols=True) as bar:
        for first in bar:
            batch = starts[first:first + batch_size]
            inputs = np.stack([x[i:i + width] for i in batch])
            out = model(torch.from_numpy(inputs).to(device))
            result = {key: out[field].cpu().numpy() for key, field in
                      (("pose", "pose"), ("rotation", "orientation"), ("trunk", "trunk_motion"))}
            if any(not np.isfinite(value).all() for value in result.values()):
                raise ValueError('Checkpoint produced a non-finite prediction on valid IMUs')
            for row, start in enumerate(batch):
                span = slice(start, start + width)
                count[span] += 1
                for key in totals:
                    totals[key][span] += result[key][row]
    covered = count > 0
    for key, values in totals.items():
        divisor = count[covered].reshape((-1,) + (1,) * (values.ndim - 1))
        values[covered] /= divisor
        values[~covered] = np.nan
    if covered.any():
        totals['rotation'][covered] = project_to_so3(totals['rotation'][covered])
    totals['rotation'][:, ~np.asarray(saved['rotation_supervised'])] = np.nan
    totals['trunk'][:, ~np.asarray(saved['trunk_supervised'])] = np.nan
    return {**{k: v.astype(np.float32) for k, v in totals.items()},
            'imu_valid': good, 'valid': covered, 'window_count': count}
