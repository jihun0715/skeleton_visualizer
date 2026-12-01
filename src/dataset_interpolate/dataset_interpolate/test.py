"""Test the pose estimator and masked-gap reconstruction on held-out recordings."""

import json
from pathlib import Path

import numpy as np

from .data import WindowDataset, discover_windows
from .config import config_parser, load_cli_config
from .evaluation import assert_held_out, evaluate as evaluate_interpolation
from .learning import load_evaluation_checkpoint, prepared_prediction
from .losses import PoseTrunkLoss
from .noise import NoiseConfig
from .preview import MultiPreviewCollector
from .runtime import load_checkpoint, make_loader, resolve_device, run_epoch, write_json
from .schema import metadata
from .storage import new_directory, protect_sources


def build_parser():
    return config_parser("test", __doc__)


def _evaluate_pose(args, paths, checkpoint, model, device, output):
    dataset = WindowDataset(paths, expected_schema=checkpoint["schema"],
                            window_frames=checkpoint["schema"]["window_frames"])
    loader = make_loader(dataset, batch_size=args.batch_size, workers=args.num_workers,
                         shuffle=False, device=device)
    model.to(device)
    schema = dataset.schema
    criterion = PoseTrunkLoss(schema["root_index"], schema["sample_rate_hz"],
                             checkpoint["train_config"]["velocity_weight"],
                             **{key: checkpoint["train_config"][key]
                                for key in ("pose_weight", "orientation_weight", "trunk_weight")})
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
                   "schema": schema, "model_config": checkpoint["model_config"], "split": args.split})
    write_json(output / "metrics.json", result)
    print(json.dumps({key: result[key] for key in ("mpjpe_mm", "lower_body_mpjpe_mm", "coordinate_rmse_mm", "windows",
                                                  "orientation_error_deg", "lower_body_orientation_error_deg", "orientation_valid_count",
                                                  "trunk_height_m_mae", "trunk_velocity_mps_mae")}, indent=2))
    if preview:
        from .reporting import export_visualizations
        from .visualization import visualize_sequence

        overlay = args.visualization_output
        if overlay is not None and overlay.is_relative_to(args.output):
            overlay = output / overlay.relative_to(args.output)
        manifest = export_visualizations(
            preview, schema, output, overlay, args.up_axis,
            result, checkpoint.get("history", []), checkpoint["epoch"],
            published_output=args.output,
            show_orientation=args.visualize_orientation,
            orientation_arrow_length_m=args.orientation_arrow_length_m,
        )
        print(f"Prepared diagnostics for {len(manifest['clips'])} bags")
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


def evaluate(args):
    paths = discover_windows(args.test_dir)
    protect_sources(args.output, [*args.test_dir, args.checkpoint])
    device = resolve_device(args.device)
    run_pose = "pose" in args.tasks
    run_interpolation = "interpolation" in args.tasks
    pose = interpolation = None
    with new_directory(args.output, allow_empty=True) as stage:
        if run_pose:
            checkpoint, model = load_checkpoint(args.checkpoint)
            splits = checkpoint["splits"]
            prepared = prepared_prediction(checkpoint, model) if run_interpolation else None
        else:
            prepared, splits = load_evaluation_checkpoint(args.checkpoint)

        # Check the entire selection before scoring or exporting any recording.
        seen = set()
        for path in paths:
            with np.load(path, allow_pickle=False) as recording:
                meta = metadata(recording)
            assert_held_out(meta, splits, args.split)
            if meta["bag_id"] in seen:
                raise ValueError(f"Duplicate original evaluation bag: {meta['bag_id']}")
            seen.add(meta["bag_id"])

        if run_pose:
            pose = _evaluate_pose(args, paths, checkpoint, model, device, stage)
        if run_interpolation:
            interpolation = evaluate_interpolation(
                paths, args.checkpoint, stage, prepared=prepared, splits=splits,
                durations=args.durations, patterns=args.patterns, samples=args.samples,
                seed=args.seed, split=args.split, hermite=args.hermite, device=device,
                batch_size=args.batch_size, num_workers=args.num_workers)
    if run_pose:
        print(f"Pose metrics: {args.output / 'metrics.json'}")
    if run_interpolation:
        print(f"{args.output / 'evaluation.json'} ({len(interpolation['cases'])} cases, "
              f"{len(interpolation['skipped'])} skipped)")
        if not interpolation["cases"]:
            raise ValueError("No evaluable cases. See the saved evaluation.json for coverage.")
    return pose if run_pose else interpolation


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
