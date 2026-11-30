"""Train a posture regressor on explicitly selected NPZ directories."""

import json
import math
from pathlib import Path

import torch

from .data import WindowDataset, discover_windows
from .config import HEAD_DEFAULTS, NOISE_DEFAULTS, check_resume_overrides, config_parser, load_cli_config
from .storage import protect_sources
from .losses import PoseTrunkLoss
from .model import ModelConfig, PoseEstimator
from .noise import NoiseConfig
from .runtime import (
    load_checkpoint, make_loader, resolve_device, run_epoch, save_checkpoint,
    seed_everything, write_json,
)


def build_parser():
    return config_parser("train", __doc__)


def train(args):
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    for key in ("learning_rate", "weight_decay", "grad_clip", "velocity_weight"):
        value = getattr(args, key)
        if not math.isfinite(value) or value < 0 or (key == "learning_rate" and value == 0):
            raise ValueError(f"Invalid {key}")
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers nonnegative")
    device = resolve_device(args.device)
    train_paths = discover_windows(args.train_dir)
    val_paths = discover_windows(args.val_dir) if args.val_dir else []
    protect_sources(args.output, [*args.train_dir, *(args.val_dir or [])])
    overlap = set(train_paths).intersection(val_paths)
    if overlap:
        raise ValueError(f"Train/validation contain the same NPZ: {next(iter(overlap))}. Choose separate trial/bag paths.")

    checkpoint, restored_model = load_checkpoint(args.resume) if args.resume else (None, None)
    if checkpoint:
        check_resume_overrides(args, checkpoint)
    mode = checkpoint["schema"]["imu_orientation"] if checkpoint else args.imu_orientation
    settings = {key: getattr(args, key) for key in (
        "learning_rate", "weight_decay", "velocity_weight", "grad_clip", "seed", "train_stride",
        "rotation_randomize", "rotation_max_degrees", "imu_orientation",
        *NOISE_DEFAULTS,
        *HEAD_DEFAULTS,
    )}
    if checkpoint:
        settings = {**NOISE_DEFAULTS, **HEAD_DEFAULTS, **checkpoint["train_config"]}
    training_data = WindowDataset(train_paths, expected_schema=checkpoint["schema"] if checkpoint else None,
                                  stride=settings["train_stride"], imu_orientation=mode)
    schema = training_data.schema
    validation_data = WindowDataset(val_paths, expected_schema=schema) if val_paths else None
    if validation_data and (training_data.bag_counts.keys() & validation_data.bag_counts.keys()
                            or training_data.subjects & validation_data.subjects):
        raise ValueError("Train/validation overlap in bags or subjects")
    splits = {"train_bag_ids": sorted(training_data.bag_counts), "train_subject_ids": sorted(training_data.subjects),
              "val_bag_ids": sorted(validation_data.bag_counts) if validation_data else [],
              "val_subject_ids": sorted(validation_data.subjects) if validation_data else []}
    if checkpoint and checkpoint["splits"] != splits:
        raise ValueError("Resume requires the same train/validation split")
    if settings["trunk_weight"] and "Trunk" not in schema["segment_names"]:
        raise ValueError("trunk_weight > 0 requires Trunk in dataset target_segments")
    noise_config = NoiseConfig.from_settings(settings)
    seed_everything(settings["seed"])
    config = ModelConfig(
        input_dim=schema["input_dim"], num_segments=len(schema["segment_names"]),
        root_index=schema["root_index"], embedding_size=args.embedding_size,
        hidden_size=args.hidden_size, num_layers=args.num_layers, dropout=args.dropout,
    )
    model = restored_model if checkpoint else PoseEstimator(config)
    model.to(device)
    criterion = PoseTrunkLoss(schema["root_index"], schema["sample_rate_hz"], settings["velocity_weight"],
                              **{key: settings[key] for key in ("pose_weight", "orientation_weight", "trunk_weight")})
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    start_epoch, history, best, best_epoch = 0, [], None, None
    selection = "val_mpjpe_mm" if validation_data else "train_loss_pose"
    if checkpoint:
        if checkpoint.get("selection") != selection:
            raise ValueError("Resume must preserve whether validation is used, to keep best-checkpoint selection consistent")
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"]
        history = checkpoint["history"]
        best = checkpoint["best_metric"]
        best_epoch = checkpoint["best_epoch"]
        torch.set_rng_state(checkpoint["rng_state"])
        if device.type == "cuda" and checkpoint.get("cuda_rng_states"):
            if len(checkpoint["cuda_rng_states"]) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
    if start_epoch >= args.epochs:
        raise ValueError(f"Checkpoint already completed {start_epoch} epochs; increase epochs in the train config")
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        if not checkpoint or (output / "last.pt").resolve() != args.resume.expanduser().resolve():
            raise ValueError(f"Output directory is not empty: {output}. Change output in the train config, or set resume to this run's last.pt.")
    if checkpoint and not (output / "best.pt").exists():
        best = None
        print("No best.pt in the output directory: selecting a new best from the resumed epochs.")
    output.mkdir(parents=True, exist_ok=True)
    for name, paths in (("train", train_paths), ("val", val_paths)):
        (output / f"{name}_files.txt").write_text("".join(f"{path}\n" for path in paths), encoding="utf-8")
    write_json(output / "config.json", {
        "model": model.config.to_dict(), "training": settings, "schema": schema,
        "train_dirs": [str(Path(p).resolve()) for p in args.train_dir],
        "val_dirs": [str(Path(p).resolve()) for p in (args.val_dir or [])],
        "epochs": args.epochs, "batch_size": args.batch_size, "device": str(device),
        "selection": selection, "resume": str(args.resume) if args.resume else None,
        "splits": splits,
    })
    print(f"Device: {device} | train: {len(training_data)} windows | val: {len(validation_data) if validation_data else 0} windows")
    print(f"Input: {schema['window_frames']} x {schema['input_dim']} | target: {len(schema['segment_names'])} segment positions + orientations")
    print(f"Orientation loss weight: {settings['orientation_weight']} | masked SO(3) chordal MSE")
    print(f"IMU orientation mode: {mode} | network input: {schema['input_dim']} columns")
    print(f"Trunk loss weight: {settings['trunk_weight']} | world-Z height (ground=0), body-frame vx/vy/vz")
    print("Target frame: pelvis-centered, per-frame thigh yaw normalized (+X forward, +Y left, +Z up).")
    print(f"Mounting augmentation: {settings['rotation_randomize']} | max angle: {settings['rotation_max_degrees']} deg | validation: off")
    print(f"Gaussian noise: {noise_config.metadata(settings['seed'])} | validation: off | metrics: clean GT")
    print("Split paths are user-selected. Distinct NPZ filenames do not rule out overlapping time windows.")
    if not validation_data:
        print("No validation set: best.pt is selected by training pose loss, not held-out accuracy.")
    generator = torch.Generator()
    train_loader = make_loader(training_data, batch_size=args.batch_size, workers=args.num_workers,
                               shuffle=True, device=device, generator=generator)
    val_loader = make_loader(validation_data, batch_size=args.batch_size, workers=args.num_workers,
                             shuffle=False, device=device,
                             generator=torch.Generator().manual_seed(settings["seed"])) if validation_data else None
    for epoch in range(start_epoch + 1, args.epochs + 1):
        generator.manual_seed(settings["seed"] + epoch)
        train_result = run_epoch(model, train_loader, criterion, device, optimizer=optimizer,
                                 grad_clip=settings["grad_clip"], description=f"Train {epoch}/{args.epochs}",
                                 rotation_randomize=settings["rotation_randomize"],
                                 rotation_max_degrees=settings["rotation_max_degrees"],
                                 rotation_seed=settings["seed"] + epoch,
                                 noise_config=noise_config, noise_seed=settings["seed"] + epoch)
        val_result = run_epoch(model, val_loader, criterion, device, description=f"Val {epoch}/{args.epochs}") if val_loader else None
        current = val_result["mpjpe_mm"] if val_result else train_result["loss_pose"]
        improved = best is None or current < best
        if improved:
            best = current
            best_epoch = epoch
        history.append({"epoch": epoch, "train": train_result, "validation": val_result})
        state = {
            "format_version": 2, "format": "dataset_interpolate.pose_trunk.v2", "epoch": epoch, "model_config": model.config.to_dict(),
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "schema": schema, "train_config": settings, "best_metric": best, "best_epoch": best_epoch,
            "selection": selection, "history": history, "rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "torch_version": str(torch.__version__),
            "splits": splits,
        }
        save_checkpoint(output / "last.pt", state)
        if improved:
            save_checkpoint(output / "best.pt", state)
        write_json(output / "history.json", history)
        print(json.dumps({"epoch": epoch, "train_mpjpe_mm": train_result["mpjpe_mm"],
                          "train_orientation_error_deg": train_result["orientation_error_deg"],
                          "val_orientation_error_deg": val_result["orientation_error_deg"] if val_result else None,
                          "val_mpjpe_mm": val_result["mpjpe_mm"] if val_result else None,
                          "train_trunk_height_m_mae": train_result["trunk_height_m_mae"],
                          "train_trunk_velocity_mps_mae": train_result["trunk_velocity_mps_mae"],
                          "best": best, "selection": selection}))
    from .reporting import plot_training_history

    plot_training_history(history, output / "training_curves.png")
    print(f"Saved checkpoints, history and training curves: {output}")
    stats = {
        "epochs": len(history), "best_epoch": best_epoch, "best_metric": best, "selection": selection,
        "history": history, "settings": {**model.config.to_dict(), **settings, "batch_size": args.batch_size,
                                         "num_workers": args.num_workers, "device": str(device)},
        "train_windows": len(training_data), "val_windows": len(validation_data) if validation_data else 0,
        "windows_by_bag": {**training_data.bag_counts, **(validation_data.bag_counts if validation_data else {})},
        "checkpoint": "best.pt", **splits,
    }
    write_json(output / "training.json", stats)
    return stats


def main(argv=None):
    parser = build_parser()
    cli = parser.parse_args(argv)
    try:
        args = load_cli_config(cli, "train")
        train(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
