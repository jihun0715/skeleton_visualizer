"""Evaluate specified NPZ paths and optionally overlay GT/predicted skeletons."""

import json
from pathlib import Path

import numpy as np

from .data import WindowDataset, discover_windows
from .config import config_parser, load_config
from .losses import PoseLoss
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
    criterion = PoseLoss(schema["root_index"], schema["sample_rate_hz"],
                         checkpoint["train_config"]["velocity_weight"])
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
        if preview:
            preview.update(indices, predictions, targets, timestamps)
        if args.save_predictions:
            for row, (index, prediction, target, time_ns) in enumerate(zip(indices, predictions, targets, timestamps)):
                source = dataset.paths[index]
                extra = {"noisy_target_pose": batch["noisy_target"][row].numpy()} if "noisy_target" in batch else {}
                np.savez_compressed(
                    output / "predictions" / f"{index:08d}_{source.stem}.npz",
                    pred_pose=prediction, target_pose=target, time_ns=time_ns,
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
    print(json.dumps({key: result[key] for key in ("mpjpe_mm", "lower_body_mpjpe_mm", "coordinate_rmse_mm", "windows")}, indent=2))
    print(f"Metrics: {output / 'metrics.json'}")
    if preview:
        from .reporting import export_visualizations
        from .visualization import visualize_sequence

        manifest = export_visualizations(
            preview, schema, output, args.visualization_output, args.up_axis,
            result, checkpoint.get("history", []), checkpoint["epoch"],
        )
        print(f"Saved diagnostics for {len(manifest['clips'])} bags: {output / 'visualizations'}")
        if args.visualize:
            # Export all bags first: the interactive viewer blocks until closed.
            first = next(iter(preview.clips.values()))
            target, prediction, times = first.arrays()
            visualize_sequence(target, prediction, schema["segment_names"], times=times,
                               sample_rate_hz=schema["sample_rate_hz"], up_axis=args.up_axis,
                               title=f"{first.directory.name}: pelvis-relative, yaw-normalized pose",
                               show=True)
    return result


def main(argv=None):
    parser = build_parser()
    cli = parser.parse_args(argv)
    try:
        args = load_config(cli.config, "test")
        evaluate(args)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
