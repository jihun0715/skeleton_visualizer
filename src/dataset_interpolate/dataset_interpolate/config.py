"""Read JSON settings and explicit CLI overrides without loading ML dependencies."""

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

HEAD_DEFAULTS = {
    "trunk_weight": 0.01,
    "orientation_weight": 0.01,
    "pose_weight": 1.0,
}

TRAIN_DEFAULTS = {
    "imu_orientation": "none",
    **NOISE_DEFAULTS,
    **HEAD_DEFAULTS,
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
    "train_stride": 1,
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


def _config_spec(mode):
    if mode == "train":
        return TRAIN_DEFAULTS, {"train_dir"}
    if mode == "test":
        return TEST_DEFAULTS, {"test_dir", "checkpoint"}
    raise ValueError(f"Unknown config mode: {mode}")


def _cli_bool(value):
    if value.lower() not in ("true", "false"):
        raise argparse.ArgumentTypeError("expected true or false")
    return value.lower() == "true"


def _cli_optional_path(value):
    return None if value.lower() == "null" else value


def default_config(mode):
    import sysconfig
    local = Path(__file__).resolve().parents[1] / "config" / f"{mode}.json"
    if local.is_file():
        return local
    return Path(sysconfig.get_path("data")) / "share/dataset_interpolate/config" / f"{mode}.json"


def config_parser(mode: str, description: str, subparsers=None):
    defaults, required = _config_spec(mode)
    options = dict(
        description=description, allow_abbrev=False,
        epilog="Only explicitly supplied options override JSON settings. JSON paths are relative to the "
               "config file; command-line paths are relative to the current working directory.",
    )
    parser = argparse.ArgumentParser(**options) if subparsers is None else subparsers.add_parser(mode, **options)
    parser.add_argument(
        "--config", type=Path, default=default_config(mode),
        help=f"JSON settings file (default: config/{mode}.json); paths inside are relative to this file",
    )
    group = parser.add_argument_group("Override individual JSON settings")
    aliases = {"train_dir": "--train", "val_dir": "--val", "imu_orientation": "--mode",
               "rotation_max_degrees": "--mount-degrees", "imu_lin_noise_std_mps2": "--acc-noise"}
    for key in sorted(defaults.keys() | required):
        name = key.replace("_", "-")
        flags = [f"--{name}"] + ([f"--{key}"] if name != key else [])
        if key in aliases:
            flags.append(aliases[key])
        options = {"dest": key, "default": argparse.SUPPRESS, "help": f"Override JSON {key}"}
        default = defaults.get(key)
        if key in ("train_dir", "val_dir", "test_dir"):
            options.update(nargs="*" if key == "val_dir" else "+", metavar="PATH")
            if key == "val_dir":
                options["help"] += "; no paths clears validation"
        elif key in ("resume", "visualization_output"):
            options.update(type=_cli_optional_path, metavar="PATH_OR_NULL")
        elif isinstance(default, bool):
            options.update(type=_cli_bool, nargs="?", const=True, metavar="{true,false}")
            group.add_argument(f"--no-{name}", dest=key, action="store_false",
                               default=argparse.SUPPRESS, help=f"Set {key} to false")
        elif isinstance(default, (int, float)):
            options["type"] = type(default)
        group.add_argument(*flags, **options)
    return parser


def load_cli_config(cli: argparse.Namespace, mode: str) -> argparse.Namespace:
    """Merge the parser's explicitly provided options with its selected JSON file."""
    overrides = vars(cli).copy()
    return load_config(overrides.pop("config"), mode, overrides=overrides)


def check_resume_overrides(args: argparse.Namespace, checkpoint: dict):
    """Prevent explicit CLI changes from being silently replaced by saved settings."""
    saved = {**checkpoint["model_config"], **NOISE_DEFAULTS, **HEAD_DEFAULTS,
             **checkpoint["train_config"]}
    changed = [key for key in getattr(args, "_cli_override_keys", ())
               if key in saved and getattr(args, key) != saved[key]]
    if changed:
        flags = ", ".join(f"--{key.replace('_', '-')}" for key in sorted(changed))
        raise ValueError(
            f"Cannot change {flags} while resuming: model/optimizer/loss/augmentation settings "
            "are restored from the checkpoint. Use --resume null with a new --output for a new run. "
            "Resume allows run options such as --epochs, --batch-size, --num-workers and --device."
        )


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


def load_config(path: str | Path, mode: str, *, overrides: dict | None = None) -> argparse.Namespace:
    """CLI > JSON > defaults; validate the merged values using one shared schema.

    JSON paths resolve against the config directory, CLI paths against cwd.
    Neither the source file nor the caller's override dictionary is modified.
    """
    defaults, required = _config_spec(mode)
    overrides = {} if overrides is None else overrides.copy()
    source = Path(path).expanduser().resolve()
    try:
        with source.open(encoding="utf-8") as handle:
            supplied = json.load(handle, object_pairs_hook=_unique_keys)
    except (ValueError, OSError) as error:
        raise ValueError(f"Cannot read config {source}: {error}") from error
    if not isinstance(supplied, dict):
        raise ValueError(f"Config must contain a JSON object: {source}")
    unknown = supplied.keys() - (defaults.keys() | required)
    if unknown:
        raise ValueError(f"Unknown {mode} config keys: {', '.join(sorted(unknown))}")
    unknown = overrides.keys() - (defaults.keys() | required)
    if unknown:
        raise ValueError(f"Unknown {mode} override keys: {', '.join(sorted(unknown))}")
    missing = required - (supplied.keys() | overrides.keys())
    if missing:
        raise ValueError(f"Missing {mode} config keys: {', '.join(sorted(missing))}")
    settings = {**defaults, **supplied, **overrides}

    for key in ("train_dir", "val_dir", "test_dir"):
        if key not in settings:
            continue
        values = settings[key]
        if key == "val_dir" and values is None:
            values = []
        if not isinstance(values, list) or (key != "val_dir" and not values):
            raise ValueError(f"{key} must be {'a' if key == 'val_dir' else 'a nonempty'} list of paths")
        directory = Path.cwd() if key in overrides else source.parent
        settings[key] = [_path(value, f"{key}[{index}]", directory)
                         for index, value in enumerate(values)]
    for key in ("output", "checkpoint", "resume", "visualization_output"):
        if key not in settings:
            continue
        if settings[key] is None and key in ("resume", "visualization_output"):
            continue
        settings[key] = _path(settings[key], key, Path.cwd() if key in overrides else source.parent)

    for key in ("epochs", "batch_size", "num_workers", "embedding_size", "hidden_size",
                "train_stride", "num_layers", "seed", "visualize_max_frames", "visualize_max_sequences"):
        if key not in settings:
            continue
        minimum = 0 if key in ("num_workers", "seed") else 1
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    for key in ("learning_rate", "weight_decay", "dropout", "velocity_weight", "grad_clip",
                "rotation_max_degrees", "mocap_noise_std_mm", "imu_lin_noise_std_mps2",
                "imu_rot_noise_std_degrees", "pose_weight",
                "orientation_weight", "orientation_arrow_length_m", "trunk_weight"):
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
    for key in ("save_predictions", "visualize", "rotation_randomize", "mocap_noise", "imu_noise", "visualize_orientation"):
        if key in settings and type(settings[key]) is not bool:
            raise ValueError(f"{key} must be true or false")
    device = settings["device"]
    if not isinstance(device, str) or not re.fullmatch(r"auto|cpu|mps|cuda(?::[0-9]+)?", device):
        raise ValueError("device must be auto, cpu, cuda, cuda:N or mps")
    if "up_axis" in settings and settings["up_axis"] not in ("y", "z"):
        raise ValueError("up_axis must be y or z")
    if "imu_orientation" in settings and settings["imu_orientation"] not in ("no_yaw", "none"):
        raise ValueError("imu_orientation must be no_yaw (72 columns) or none (54 columns)")
    if settings.get("visualization_output") is not None:
        if settings["visualization_output"].suffix.lower() not in (".png", ".gif", ".mp4"):
            raise ValueError("visualization_output must end in .png, .gif or .mp4")
    return argparse.Namespace(**settings, _cli_override_keys=tuple(overrides))
