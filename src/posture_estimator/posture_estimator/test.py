"""Evaluate specified NPZ paths and optionally overlay GT/predicted skeletons."""

import json
import csv
from pathlib import Path

import numpy as np

from .data import WindowDataset, discover_windows
from .config import config_parser, load_cli_config
from .labels import BALANCE_CLASSES
from .losses import MultiTaskLoss
from .noise import NoiseConfig
from .preview import MultiPreviewCollector
from .runtime import load_checkpoint, make_loader, resolve_device, run_epoch, write_json


def build_parser():
    return config_parser("test", __doc__)


def evaluate(args):
    if args.visualize_max_frames < 1:
        raise ValueError("visualize_max_frames must be positive")
    device = resolve_device(args.device)
    checkpoint, model = load_checkpoint(args.checkpoint)
    dataset = WindowDataset(discover_windows(args.test_dir), expected_schema=checkpoint["schema"])
    loader = make_loader(dataset, batch_size=args.batch_size, workers=args.num_workers,
                         shuffle=False, device=device)
    model.to(device)
    schema = dataset.schema
    criterion = MultiTaskLoss(schema["root_index"], schema["sample_rate_hz"],
                             checkpoint["train_config"]["velocity_weight"],
                             **{key: checkpoint["train_config"][key]
                                for key in ("pose_weight", "balance_weight", "energy_weight", "orientation_weight", "trunk_weight")})
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}. Change output in the test config.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "test_files.txt").write_text("".join(f"{path}\n" for path in dataset.paths), encoding="utf-8")
    preview = (MultiPreviewCollector(dataset, args.visualize_max_frames, args.visualize_max_sequences)
               if (args.visualize or args.visualization_output) else None)
    if args.save_predictions:
        (output / "predictions").mkdir()

    def on_batch(batch, predictions):
        indices = batch["index"].tolist()
        targets = batch["y"].numpy()
        timestamps = batch["time_ns"].numpy()
        heads = batch["head_predictions"]
        rotations = {"prediction_orientation": batch["pred_orientation"],
                     "target_orientation": batch["orientation"].numpy(),
                     "orientation_valid": batch["orientation_valid"].numpy()}
        motion = {"prediction_trunk_motion": batch["pred_trunk_motion"],
                  "target_trunk_motion": batch["trunk_motion"].numpy(),
                  "trunk_motion_valid": batch["trunk_motion_valid"].numpy()}
        for row, index in enumerate(indices):
            label = dataset.labels[index]
            probabilities = heads["balance_probabilities"][row]
            head_writer.writerow({
                "source_file": str(dataset.paths[index]), "task": label.task,
                "start_ns": int(timestamps[row, 0]), "last_ns": int(timestamps[row, -1]),
                "balance_gt": BALANCE_CLASSES[label.balance_target] if label.balance_target >= 0 else "",
                "balance_prediction": BALANCE_CLASSES[int(probabilities.argmax())],
                **{f"balance_p_{name}": float(probabilities[i]) for i, name in enumerate(BALANCE_CLASSES)},
                "energy_gt": label.energy_target if label.energy_mask else "",
                "energy_prediction": float(heads["energy"][row]),
            })
        if preview:
            preview.update(indices, predictions, targets, timestamps, head_predictions=heads, **rotations, **motion)
        if args.save_predictions:
            for row, (index, prediction, target, time_ns) in enumerate(zip(indices, predictions, targets, timestamps)):
                source = dataset.paths[index]
                extra = {"noisy_target_pose": batch["noisy_target"][row].numpy()} if "noisy_target" in batch else {}
                np.savez_compressed(
                    output / "predictions" / f"{index:08d}_{source.stem}.npz",
                    pred_pose=prediction, target_pose=target, time_ns=time_ns,
                    pred_orientation=rotations["prediction_orientation"][row],
                    target_orientation=rotations["target_orientation"][row],
                    orientation_valid=rotations["orientation_valid"][row],
                    pred_trunk_motion=motion["prediction_trunk_motion"][row],
                    target_trunk_motion=motion["target_trunk_motion"][row],
                    trunk_motion_valid=motion["trunk_motion_valid"][row],
                    trunk_definition_json=np.asarray(json.dumps(schema["trunk_definition"])),
                    segment_names=np.asarray(schema["segment_names"]), source_file=np.asarray(str(source)),
                    target_transform_json=np.asarray(json.dumps(schema["target_transform"])),
                    balance_logits=heads["balance_logits"][row],
                    balance_probabilities=heads["balance_probabilities"][row],
                    pred_balance=np.asarray(BALANCE_CLASSES[int(heads["balance_probabilities"][row].argmax())]),
                    pred_energy=heads["energy"][row], balance_classes=np.asarray(BALANCE_CLASSES),
                    balance_target=batch["balance_target"][row].numpy(),
                    energy_target=batch["energy_target"][row].numpy(),
                    energy_mask=batch["energy_mask"][row].numpy(),
                    **extra,
                )

    with (output / "head_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        head_writer = csv.DictWriter(handle, fieldnames=[
            "source_file", "task", "start_ns", "last_ns", "balance_gt", "balance_prediction",
            *[f"balance_p_{name}" for name in BALANCE_CLASSES], "energy_gt", "energy_prediction",
        ])
        head_writer.writeheader()
        result = run_epoch(model, loader, criterion, device, callback=on_batch, description="Test",
                           rotation_randomize=args.rotation_randomize,
                           rotation_max_degrees=args.rotation_max_degrees, rotation_seed=args.seed,
                           noise_config=NoiseConfig.from_settings(vars(args)), noise_seed=args.seed)
    result.update({"checkpoint": str(args.checkpoint.resolve()), "epoch": checkpoint["epoch"],
                   "test_dirs": [str(Path(p).resolve()) for p in args.test_dir],
                   "schema": schema, "model_config": checkpoint["model_config"],
                   "task_schema": checkpoint["task_schema"], "test_labels": dataset.label_summary,
                   "train_labels": checkpoint.get("train_labels")})
    write_json(output / "metrics.json", result)
    print(json.dumps({key: result[key] for key in ("mpjpe_mm", "lower_body_mpjpe_mm", "coordinate_rmse_mm", "windows",
                                                  "orientation_error_deg", "lower_body_orientation_error_deg", "orientation_valid_count",
                                                  "trunk_height_m_mae", "trunk_velocity_mps_mae",
                                                  "balance_accuracy", "balance_windows", "energy_mae", "energy_windows")}, indent=2))
    print(f"Metrics: {output / 'metrics.json'}")
    if preview:
        from .reporting import export_visualizations
        from .visualization import visualize_sequence

        manifest = export_visualizations(
            preview, schema, output, args.visualization_output, args.up_axis,
            result, checkpoint.get("history", []), checkpoint["epoch"],
            show_orientation=args.visualize_orientation,
            orientation_arrow_length_m=args.orientation_arrow_length_m,
        )
        print(f"Saved diagnostics for {len(manifest['clips'])} bags: {output / 'visualizations'}")
        if args.visualize:
            # Export all bags first: the interactive viewer blocks until closed.
            first = next(iter(preview.clips.values()))
            target, prediction, times = first.arrays()
            visualize_sequence(target, prediction, schema["segment_names"], times=times,
                               **first.head_arrays(), **first.orientation_arrays(), **first.trunk_arrays(),
                               show_orientation=args.visualize_orientation,
                               orientation_arrow_length_m=args.orientation_arrow_length_m,
                               sample_rate_hz=schema["sample_rate_hz"], up_axis=args.up_axis,
                               title=f"{first.directory.name}: pelvis-relative, yaw-normalized pose",
                               show=True)
    return result


def main(argv=None):
    parser = build_parser()
    cli = parser.parse_args(argv)
    try:
        args = load_cli_config(cli, "test")
        evaluate(args)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
