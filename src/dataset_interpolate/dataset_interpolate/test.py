"""Evaluate specified NPZ paths and optionally overlay GT/predicted skeletons."""

import json
from pathlib import Path

import numpy as np

from .data import WindowDataset, discover_windows
from .config import config_parser, load_cli_config
from .losses import PoseTrunkLoss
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
    paths = discover_windows(args.test_dir)
    dataset = WindowDataset(paths, expected_schema=checkpoint["schema"],
                            window_frames=checkpoint["schema"]["window_frames"])
    splits = checkpoint["splits"]
    if (dataset.bag_counts.keys() & set(splits["train_bag_ids"] + splits["val_bag_ids"])
            or dataset.subjects & set(splits["train_subject_ids"] + splits["val_subject_ids"])):
        raise ValueError("Test recordings overlap the training or validation split")
    loader = make_loader(dataset, batch_size=args.batch_size, workers=args.num_workers,
                         shuffle=False, device=device)
    model.to(device)
    schema = dataset.schema
    criterion = PoseTrunkLoss(schema["root_index"], schema["sample_rate_hz"],
                             checkpoint["train_config"]["velocity_weight"],
                             **{key: checkpoint["train_config"][key]
                                for key in ("pose_weight", "orientation_weight", "trunk_weight")})
    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}. Change output in the test config.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "test_files.txt").write_text("".join(f"{path}\n" for path in paths), encoding="utf-8")
    preview = (MultiPreviewCollector(dataset, args.visualize_max_frames, args.visualize_max_sequences)
               if (args.visualize or args.visualization_output) else None)
    if args.save_predictions:
        (output / "predictions").mkdir()

    def on_batch(batch, predictions):
        indices = batch["index"].tolist()
        targets = batch["y"].numpy()
        timestamps = batch["time_ns"].numpy()
        rotations = {"prediction_orientation": batch["pred_orientation"],
                     "target_orientation": batch["orientation"].numpy(),
                     "orientation_valid": batch["orientation_valid"].numpy()}
        motion = {"prediction_trunk_motion": batch["pred_trunk_motion"],
                  "target_trunk_motion": batch["trunk_motion"].numpy(),
                  "trunk_motion_valid": batch["trunk_motion_valid"].numpy()}
        if preview:
            preview.update(indices, predictions, targets, timestamps, **rotations, **motion)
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
                    **extra,
                )

    result = run_epoch(model, loader, criterion, device, callback=on_batch, description="Test",
                       rotation_randomize=args.rotation_randomize,
                       rotation_max_degrees=args.rotation_max_degrees, rotation_seed=args.seed,
                       noise_config=NoiseConfig.from_settings(vars(args)), noise_seed=args.seed)
    result.update({"checkpoint": str(args.checkpoint.resolve()), "epoch": checkpoint["epoch"],
                   "test_dirs": [str(Path(p).resolve()) for p in args.test_dir],
                   "schema": schema, "model_config": checkpoint["model_config"]})
    write_json(output / "metrics.json", result)
    print(json.dumps({key: result[key] for key in ("mpjpe_mm", "lower_body_mpjpe_mm", "coordinate_rmse_mm", "windows",
                                                  "orientation_error_deg", "lower_body_orientation_error_deg", "orientation_valid_count",
                                                  "trunk_height_m_mae", "trunk_velocity_mps_mae")}, indent=2))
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
                               **first.orientation_arrays(), **first.trunk_arrays(),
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
