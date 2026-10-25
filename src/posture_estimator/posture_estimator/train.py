"""Train a posture regressor on explicitly selected NPZ directories."""

import argparse
import json
import math
from pathlib import Path

import torch

from .data import WindowDataset, discover_windows
from .losses import PoseLoss
from .model import ModelConfig, PoseEstimator
from .runtime import (
    load_checkpoint, make_loader, resolve_device, run_epoch, save_checkpoint,
    seed_everything, write_json,
)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", nargs="+", required=True, help="Recursively searched training directories or NPZ files")
    parser.add_argument("--val-dir", nargs="+", help="Optional, separately selected validation paths; no automatic split")
    parser.add_argument("--output", type=Path, default=Path("runs/posture"))
    parser.add_argument("--epochs", type=int, default=100, help="Total epochs, also when resuming")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--embedding-size", type=int, default=512)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--velocity-weight", type=float, default=0.0,
                        help="Optional supervised velocity MSE weight; default position-only MSE")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient norm limit; 0 disables")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, help="Restore model, optimizer, RNG and history; architecture/loss/optimizer settings come from checkpoint")
    return parser


def train(args):
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    for key in ("learning_rate", "weight_decay", "grad_clip", "velocity_weight"):
        value = getattr(args, key)
        if not math.isfinite(value) or value < 0 or (key == "learning_rate" and value == 0):
            raise ValueError(f"Invalid {key}")
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("batch-size must be positive and num-workers nonnegative")
    device = resolve_device(args.device)
    train_paths = discover_windows(args.train_dir)
    val_paths = discover_windows(args.val_dir) if args.val_dir else []
    overlap = set(train_paths).intersection(val_paths)
    if overlap:
        raise ValueError(f"Train/validation contain the same NPZ: {next(iter(overlap))}. Choose separate trial/bag paths.")

    checkpoint, restored_model = load_checkpoint(args.resume) if args.resume else (None, None)
    training_data = WindowDataset(train_paths, expected_schema=checkpoint["schema"] if checkpoint else None)
    validation_data = WindowDataset(val_paths, expected_schema=training_data.schema) if val_paths else None
    schema = training_data.schema
    settings = {key: getattr(args, key) for key in (
        "learning_rate", "weight_decay", "velocity_weight", "grad_clip", "seed"
    )}
    if checkpoint:
        settings = checkpoint["train_config"]
    seed_everything(settings["seed"])
    config = ModelConfig(
        input_dim=schema["input_dim"], num_segments=len(schema["segment_names"]),
        root_index=schema["root_index"], embedding_size=args.embedding_size,
        hidden_size=args.hidden_size, num_layers=args.num_layers, dropout=args.dropout,
    )
    model = restored_model if checkpoint else PoseEstimator(config)
    model.to(device)
    criterion = PoseLoss(schema["root_index"], schema["sample_rate_hz"], settings["velocity_weight"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    start_epoch, history, best = 0, [], None
    selection = "val_mpjpe_mm" if validation_data else "train_loss_total"
    if checkpoint:
        if checkpoint.get("selection") != selection:
            raise ValueError("Resume must preserve whether validation is used, to keep best-checkpoint selection consistent")
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"]
        history = checkpoint["history"]
        best = checkpoint["best_metric"]
        torch.set_rng_state(checkpoint["rng_state"])
        if device.type == "cuda" and checkpoint.get("cuda_rng_states"):
            if len(checkpoint["cuda_rng_states"]) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
    if start_epoch >= args.epochs:
        raise ValueError(f"Checkpoint already completed {start_epoch} epochs; increase --epochs")
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        if not checkpoint or (output / "last.pt").resolve() != args.resume.expanduser().resolve():
            raise ValueError(f"Output directory is not empty: {output}. Use a new --output, or resume this run's last.pt.")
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
    })
    print(f"Device: {device} | train: {len(training_data)} windows | val: {len(val_paths)} windows")
    print(f"Input: {schema['window_frames']} x {schema['input_dim']} | target: {len(schema['segment_names'])} segment origins")
    print("Split paths are user-selected. Distinct NPZ filenames do not rule out overlapping time windows.")
    if not validation_data:
        print("No validation set: best.pt is selected by training loss, not held-out accuracy.")
    generator = torch.Generator()
    train_loader = make_loader(training_data, batch_size=args.batch_size, workers=args.num_workers,
                               shuffle=True, device=device, generator=generator)
    val_loader = make_loader(validation_data, batch_size=args.batch_size, workers=args.num_workers,
                             shuffle=False, device=device,
                             generator=torch.Generator().manual_seed(settings["seed"])) if validation_data else None
    for epoch in range(start_epoch + 1, args.epochs + 1):
        generator.manual_seed(settings["seed"] + epoch)
        train_result = run_epoch(model, train_loader, criterion, device, optimizer=optimizer,
                                 grad_clip=settings["grad_clip"], description=f"Train {epoch}/{args.epochs}")
        val_result = run_epoch(model, val_loader, criterion, device, description=f"Val {epoch}/{args.epochs}") if val_loader else None
        current = val_result["mpjpe_mm"] if val_result else train_result["loss_total"]
        improved = best is None or current < best
        if improved:
            best = current
        history.append({"epoch": epoch, "train": train_result, "validation": val_result})
        state = {
            "format_version": 1, "epoch": epoch, "model_config": model.config.to_dict(),
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "schema": schema, "train_config": settings, "best_metric": best,
            "selection": selection, "history": history, "rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "torch_version": str(torch.__version__),
        }
        save_checkpoint(output / "last.pt", state)
        if improved:
            save_checkpoint(output / "best.pt", state)
        write_json(output / "history.json", history)
        print(json.dumps({"epoch": epoch, "train_mpjpe_mm": train_result["mpjpe_mm"],
                          "val_mpjpe_mm": val_result["mpjpe_mm"] if val_result else None,
                          "best": best, "selection": selection}))
    print(f"Saved checkpoints and history: {output}")
    return history


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        train(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
