"""Read and validate train/test JSON settings without loading ML dependencies."""

import argparse
import json
import math
from pathlib import Path
import re


NOISE_DEFAULTS = {
    "mocap_noise": False,
    "imu_noise": False,
    "mocap_noise_std_mm": 1.0,
    "imu_lin_noise_std_mps2": 0.01,
    "imu_rot_noise_std_degrees": 0.1,
}

MULTITASK_DEFAULTS = {
    "orientation_weight": 0.01,
    "pose_weight": 1.0,
    "balance_weight": 0.01,
    "energy_weight": 0.1,
    "energy_noise": True,
    "energy_noise_std": 10.0,
}

TRAIN_DEFAULTS = {
    **NOISE_DEFAULTS,
    **MULTITASK_DEFAULTS,
    "val_dir": [],
    "output": "runs/posture",
    "epochs": 100,
    "batch_size": 64,
    "num_workers": 4,
    "device": "auto",
    "learning_rate": 3e-4,
    "weight_decay": 0.0,
    "embedding_size": 512,
    "hidden_size": 512,
    "num_layers": 2,
    "dropout": 0.2,
    "velocity_weight": 0.0,
    "grad_clip": 1.0,
    "seed": 42,
    "rotation_randomize": True,
    "rotation_max_degrees": 20.0,
    "resume": None,
}

TEST_DEFAULTS = {
    **NOISE_DEFAULTS,
    "output": "runs/test",
    "batch_size": 64,
    "num_workers": 4,
    "device": "auto",
    "save_predictions": False,
    "visualize": False,
    "visualization_output": None,
    "visualize_max_frames": 500,
    "visualize_max_sequences": 5,
    "visualize_orientation": True,
    "orientation_arrow_length_m": 0.06,
    "up_axis": "z",
    "rotation_randomize": False,
    "rotation_max_degrees": 20.0,
    "seed": 42,
}


def config_parser(mode: str, description: str):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config", type=Path, default=Path("config") / f"{mode}.json",
        help=f"JSON settings file (default: config/{mode}.json); paths inside are relative to this file",
    )
    return parser


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate config key: {key}")
        result[key] = value
    return result


def _path(value, key, directory):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty path string")
    path = Path(value).expanduser()
    return (directory / path).resolve()


def load_config(path: str | Path, mode: str) -> argparse.Namespace:
    """Resolve config paths against its directory, rejecting typos and bad types."""
    if mode == "train":
        defaults, required = TRAIN_DEFAULTS, {"train_dir"}
    elif mode == "test":
        defaults, required = TEST_DEFAULTS, {"test_dir", "checkpoint"}
    else:
        raise ValueError(f"Unknown config mode: {mode}")
    source = Path(path).expanduser().resolve()
    try:
        with source.open(encoding="utf-8") as handle:
            supplied = json.load(handle, object_pairs_hook=_unique_keys)
    except (ValueError, OSError) as error:
        raise ValueError(f"Cannot read config {source}: {error}") from error
    if not isinstance(supplied, dict):
        raise ValueError(f"Config must contain a JSON object: {source}")
    unknown = supplied.keys() - (defaults.keys() | required)
    missing = required - supplied.keys()
    if unknown:
        raise ValueError(f"Unknown {mode} config keys: {', '.join(sorted(unknown))}")
    if missing:
        raise ValueError(f"Missing {mode} config keys: {', '.join(sorted(missing))}")
    settings = {**defaults, **supplied}

    for key in ("train_dir", "val_dir", "test_dir"):
        if key not in settings:
            continue
        values = settings[key]
        if key == "val_dir" and values is None:
            values = []
        if not isinstance(values, list) or (key != "val_dir" and not values):
            raise ValueError(f"{key} must be {'a' if key == 'val_dir' else 'a nonempty'} list of paths")
        settings[key] = [_path(value, f"{key}[{index}]", source.parent)
                         for index, value in enumerate(values)]
    for key in ("output", "checkpoint", "resume", "visualization_output"):
        if key not in settings:
            continue
        if settings[key] is None and key in ("resume", "visualization_output"):
            continue
        settings[key] = _path(settings[key], key, source.parent)

    for key in ("epochs", "batch_size", "num_workers", "embedding_size", "hidden_size",
                "num_layers", "seed", "visualize_max_frames", "visualize_max_sequences"):
        if key not in settings:
            continue
        minimum = 0 if key in ("num_workers", "seed") else 1
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    for key in ("learning_rate", "weight_decay", "dropout", "velocity_weight", "grad_clip",
                "rotation_max_degrees", "mocap_noise_std_mm", "imu_lin_noise_std_mps2",
                "imu_rot_noise_std_degrees", "pose_weight", "balance_weight", "energy_weight",
                "energy_noise_std", "orientation_weight", "orientation_arrow_length_m"):
        if key not in settings:
            continue
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a finite nonnegative number")
        if key in ("learning_rate", "pose_weight", "orientation_arrow_length_m") and value == 0:
            raise ValueError(f"{key} must be positive")
        if key == "dropout" and value >= 1:
            raise ValueError("dropout must be in [0, 1)")
        if key == "rotation_max_degrees" and value > 180:
            raise ValueError("rotation_max_degrees must be in [0, 180]")
    for key in ("save_predictions", "visualize", "rotation_randomize", "mocap_noise", "imu_noise", "energy_noise", "visualize_orientation"):
        if key in settings and type(settings[key]) is not bool:
            raise ValueError(f"{key} must be true or false")
    device = settings["device"]
    if not isinstance(device, str) or not re.fullmatch(r"auto|cpu|mps|cuda(?::[0-9]+)?", device):
        raise ValueError("device must be auto, cpu, cuda, cuda:N or mps")
    if "up_axis" in settings and settings["up_axis"] not in ("y", "z"):
        raise ValueError("up_axis must be y or z")
    if settings.get("visualization_output") is not None:
        if settings["visualization_output"].suffix.lower() not in (".png", ".gif", ".mp4"):
            raise ValueError("visualization_output must end in .png, .gif or .mp4")
    return argparse.Namespace(**settings)
