"""Evaluate specified NPZ paths and optionally overlay GT/predicted skeletons."""

import json
from pathlib import Path

import numpy as np

from .data import WindowDataset, discover_windows
from .config import config_parser, load_config
from .losses import PoseLoss
from .noise import NoiseConfig
from .runtime import load_checkpoint, make_loader, resolve_device, run_epoch, write_json


class PreviewCollector:
    """Average duplicate timestamps in the first bag for a bounded viewer clip."""

    def __init__(self, dataset, max_frames: int):
        self.dataset = dataset
        self.directory = dataset.paths[0].parent
        self.max_frames = max_frames
        self.frames = {}
        first = dataset.read_window(0)
        metadata = first["metadata"]
        self.source = (metadata.get("source_bag"), metadata.get("source_fingerprint"), metadata.get("group"))

    def update(self, indices, predictions, targets, timestamps):
        for index, prediction, target, time_ns in zip(indices, predictions, targets, timestamps):
            if self.dataset.paths[index].parent != self.directory:
                continue
            if len(self.frames) >= self.max_frames and int(time_ns[0]) > max(self.frames):
                continue
            metadata = self.dataset.read_window(index)["metadata"]
            source = (metadata.get("source_bag"), metadata.get("source_fingerprint"), metadata.get("group"))
            if source != self.source:
                continue
            for stamp, predicted, actual in zip(time_ns, prediction, target):
                stamp = int(stamp)
                if stamp in self.frames:
                    stored = self.frames[stamp]
                    if not np.allclose(stored[0], actual, atol=1e-6):
                        raise ValueError("Overlapping preview windows disagree on GT at the same timestamp")
                    stored[1] += predicted
                    stored[2] += 1
                elif len(self.frames) < self.max_frames:
                    self.frames[stamp] = [actual.copy(), predicted.astype(np.float64), 1]

    def arrays(self):
        if not self.frames:
            raise ValueError("No preview frames collected")
        stamps = sorted(self.frames)
        target = np.stack([self.frames[stamp][0] for stamp in stamps])
        prediction = np.stack([self.frames[stamp][1] / self.frames[stamp][2] for stamp in stamps])
        times = (np.asarray(stamps, dtype=np.int64) - stamps[0]) / 1e9
        return target, prediction, times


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
    preview = PreviewCollector(dataset, args.visualize_max_frames) if (args.visualize or args.visualization_output) else None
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
        from .visualization import visualize_sequence
        target, prediction, times = preview.arrays()
        np.savez_compressed(output / "preview.npz", target_pose=target, pred_pose=prediction,
                            time=times, segment_names=np.asarray(schema["segment_names"]),
                            target_transform_json=np.asarray(json.dumps(schema["target_transform"])))
        visualize_sequence(target, prediction, schema["segment_names"], times=times,
                           sample_rate_hz=schema["sample_rate_hz"], up_axis=args.up_axis,
                           title=f"{preview.directory.name}: pelvis-relative, yaw-normalized segment origins",
                           output=args.visualization_output, show=args.visualize)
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
