"""Command line interface for the standalone offline pipeline."""
import argparse
import json
import sqlite3
import struct
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import __version__
from .schema import metadata, read_trial, save_trial
from .storage import (file_hash, find_bags, new_directory, protect_sources, trial_paths,
                      under_root, write_json)


def parser():
    p = argparse.ArgumentParser(prog="dataset-interpolate", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("convert", help="Convert raw ROS 2 bag(s) into continuous trial NPZs")
    c.add_argument("bags", type=Path)
    c.add_argument("output", type=Path, help="New dataset root outside the raw data")
    c.add_argument("--group", help="Exact Body group, e.g. /Body0_dynamic")
    c.add_argument("--rate", type=float, default=50.)
    c.add_argument("--position-unit", choices=["mm", "cm", "m"], default="mm")
    c.add_argument("--sensors", type=Path, help="JSON with ordered imu_topics and imu_names (9 each)")
    c.add_argument("--subject-id", help="Verified subject ID shared by all bags in this invocation")
    c.add_argument("--only", action="append", metavar="RELATIVE_BAG",
                   help="Convert this source-relative bag; repeat to select several")
    t = sub.add_parser("train", help="Train one pose + trunk checkpoint from clean windows")
    t.add_argument("--train", nargs="+", type=Path, required=True)
    t.add_argument("--val", nargs="+", type=Path)
    t.add_argument("--output", type=Path, required=True, help="New run directory (best.pt and training.json)")
    t.add_argument("--mode", choices=["none", "no_yaw"], default="none")
    for name, default in (("epochs",100), ("batch-size",64), ("embedding-size",512),
                          ("hidden-size",512), ("num-layers",2), ("train-stride",1), ("seed",42)):
        t.add_argument("--"+name, type=int, default=default)
    for name, default in (("learning-rate",3e-4), ("dropout",.2), ("mount-degrees",0.),
                          ("acc-noise",0.), ("gyro-noise",0.), ("orientation-weight",.01),
                          ("trunk-weight",.01)):
        t.add_argument("--"+name, type=float, default=default)
    t.add_argument("--weight-decay", type=float, default=0.,
                   help="AdamW weight decay (default: 0)")
    t.add_argument("--velocity-weight", type=float, default=0.,
                   help="Weight of the non-pelvis pose velocity MSE in (m/s)^2 (default: 0)")
    t.add_argument("--device", default="cpu")
    r = sub.add_parser("restore", help="Fill component gaps and optionally export new bags")
    r.add_argument("trials", type=Path, nargs="+")
    r.add_argument("--output", type=Path, required=True, help="New repaired dataset root")
    r.add_argument("--method", choices=list("ABCD"), default="D")
    r.add_argument("--policy", type=Path, help="JSON array of ordered gap-specific method rules")
    r.add_argument("--checkpoint", type=Path, help="Required for B/C/D")
    r.add_argument("--device", default="cpu")
    r.add_argument("--batch-size", type=int, default=64)
    r.add_argument("--max-gap", type=float, default=3., help="Maximum anchor spacing (seconds)")
    r.add_argument("--max-heading-change-deg", type=float, default=120.)
    r.add_argument("--max-position-residual-m", type=float)
    r.add_argument("--max-rotation-residual-deg", type=float)
    r.add_argument("--hermite", action="store_true", help="D: also match boundary velocities when supported")
    r.add_argument("--bag-output", type=Path, help="Also export bags with source-relative directory names")
    r.add_argument("--original-root", type=Path, help="Override raw collection location when exporting")
    e = sub.add_parser("evaluate", help="Mask clean recordings and compare A/B/C/D against measured packets")
    e.add_argument("trials", type=Path, nargs="+")
    e.add_argument("--output", type=Path, required=True)
    e.add_argument("--checkpoint", type=Path, required=True)
    e.add_argument("--split", choices=["validation","test"], default="test")
    e.add_argument("--durations", type=float, nargs="+", default=[.1,.5,1.,2.,3.])
    e.add_argument("--patterns", choices=["foot","leg","mixed","pelvis","all"], nargs="+",
                   default=["foot","mixed","all"])
    e.add_argument("--samples", type=int, default=1, help="Candidate intervals per trial/duration/pattern")
    e.add_argument("--seed", type=int, default=42)
    e.add_argument("--device", default="cpu")
    e.add_argument("--batch-size", type=int, default=64)
    e.add_argument("--hermite", action="store_true")
    b = sub.add_parser("export-bag", help="Export an existing repaired NPZ using the original bag")
    b.add_argument("repaired", type=Path)
    b.add_argument("--original-bag", type=Path, help="Override exact original bag path")
    b.add_argument("--output", type=Path, required=True, help="Output root; relative bag path is appended")
    w = sub.add_parser("export-windows", help="Write downstream four-IMU training windows")
    w.add_argument("repaired", type=Path)
    w.add_argument("--output", type=Path, required=True, help="New directory for one trial's windows")
    w.add_argument("--include-filled", action="store_true", help="Also accept repaired mocap as targets")
    w.add_argument("--stride", type=int, default=1, help="Window start spacing in frames")
    w.add_argument("--imu-orientation", choices=["none", "no_yaw"], default="none")
    v = sub.add_parser("preview", help="Render an observed/repaired skeleton clip from a repaired NPZ")
    v.add_argument("repaired", type=Path)
    v.add_argument("--output", type=Path, required=True, help="New .gif file")
    v.add_argument("--start", type=float, default=0., help="Seconds since trial start")
    v.add_argument("--duration", type=float, default=5.)
    v.add_argument("--stride", type=int, default=2)
    return p


def convert(args):
    from rosbags.rosbag2 import ReaderError
    from rosbags.serde import SerdeError
    from .bagio import convert_bag, validate_conversion_options
    protect_sources(args.output, [args.bags])
    bags = find_bags(args.bags)
    if args.only:
        requested = set(args.only)
        unknown = requested - {rel.as_posix() for _, rel in bags}
        if unknown:
            raise ValueError(f"Unknown relative bag paths: {sorted(unknown)}")
        bags = [(path, rel) for path, rel in bags if rel.as_posix() in requested]
    mapping = {}
    if args.sensors:
        mapping = json.loads(args.sensors.read_text(encoding="utf-8"))
        if (not isinstance(mapping, dict) or set(mapping) != {"imu_topics","imu_names"}
                or not all(isinstance(value, list) for value in mapping.values())):
            raise ValueError("The sensor map needs exactly imu_topics and imu_names")
    validate_conversion_options(args.rate, args.position_unit, **mapping)
    args.output.mkdir(parents=True, exist_ok=True)
    failures = {}
    for path, relative in bags:
        target = under_root(args.output, relative)
        if target.exists():
            reason = f"Output already exists: {target}"
        else:
            try:
                data = convert_bag(path, group=args.group, rate=args.rate,
                                   position_unit=args.position_unit, **mapping)
            except (ValueError, ReaderError, SerdeError, FileNotFoundError, PermissionError,
                    EOFError, sqlite3.DatabaseError, struct.error) as exc:
                reason = f"{type(exc).__name__}: {exc}"
            else:
                reason = None
        if reason is not None:
            failures[relative.as_posix()] = reason
            print(f"Skipping {relative}: {reason}", file=sys.stderr, flush=True)
            continue
        with new_directory(target) as stage:
            meta = metadata(data)
            meta["relative_bag"] = relative.as_posix()
            if args.subject_id:
                meta["subject_id"] = args.subject_id
            data["metadata_json"] = np.array(json.dumps(meta, ensure_ascii=False, allow_nan=False))
            save_trial(stage/"trial.npz", data)
            write_json(stage/"inventory.json", meta)
        print(f"{target/'trial.npz'} ({len(data['time_ns'])} frames, {meta['group']})", flush=True)
        del data

    converted = len(bags) - len(failures)
    summary = f"Converted {converted}/{len(bags)} bags; {len(failures)} skipped."
    if failures:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output,
                               prefix="conversion-failures-", suffix=".json", delete=False) as report:
            json.dump(dict(converted=converted, skipped=len(failures), failures=failures),
                      report, indent=2, ensure_ascii=False)
            report.write("\n")
        raise ValueError(f"{summary} Details: {report.name}")
    print(summary)


def train(args):
    from .learning import train_model
    paths, val = trial_paths(args.train), trial_paths(args.val or [])
    protect_sources(args.output, args.train + (args.val or []))
    params = {k:v for k,v in vars(args).items() if k not in {"command","train","val","output"}}
    with new_directory(args.output) as stage:
        stats = train_model(paths, val, stage/"best.pt", **params)
        stats["checkpoint"] = "best.pt"
        stats["settings"] = params
        write_json(stage/"training.json", stats)
    print(args.output/"best.pt")


def restore(args):
    from .bagio import export_bag
    from .repair import needs_predictions, repair_trial
    policy = json.loads(args.policy.read_text(encoding="utf-8")) if args.policy else None
    infer = needs_predictions(args.method, policy)
    if infer and args.checkpoint is None:
        raise ValueError("Methods B/C/D require --checkpoint")
    if args.hermite and policy is None and args.method != "D":
        raise ValueError("--hermite applies to D")
    inputs = trial_paths(args.trials)
    protect_sources(args.output, args.trials)
    if args.bag_output:
        protect_sources(args.bag_output, [args.output, *args.trials])
    if args.original_root:
        if not args.bag_output:
            raise ValueError("--original-root requires --bag-output")
        protect_sources(args.bag_output, [args.original_root])
    checkpoint_id = file_hash(args.checkpoint) if infer else None
    settings = dict(method=args.method, max_gap_seconds=args.max_gap, hermite=args.hermite,
                    max_heading_change_deg=args.max_heading_change_deg,
                    max_position_residual_m=args.max_position_residual_m,
                    max_rotation_residual_deg=args.max_rotation_residual_deg, policy=policy)
    for path in inputs:
        data = read_trial(path)
        meta = metadata(data)
        relative = meta["relative_bag"]
        target = under_root(args.output, relative)
        original = (under_root(args.original_root, relative) if args.original_root
                    else Path(meta["source_bag"]))
        protect_sources(target, [original])
        bag = under_root(args.bag_output, relative) if args.bag_output else None
        if bag is not None:
            protect_sources(bag, [original])
            if bag.exists():
                raise FileExistsError(f"Output bag already exists: {bag}")
        with new_directory(target) as stage:
            prediction = None
            if infer:
                from .learning import predict_trial
                prediction = predict_trial(data, args.checkpoint, device=args.device, batch_size=args.batch_size)
            result, events = repair_trial(data, prediction, **settings)
            meta["repair"] = dict(version=__version__, checkpoint_sha256=checkpoint_id, **settings)
            result["metadata_json"] = np.array(json.dumps(meta, ensure_ascii=False, allow_nan=False))
            save_trial(stage/"repaired.npz", result)
            write_json(stage/"gaps.json", dict(bag_id=meta["bag_id"], repair=meta["repair"], gaps=events))
        print(f"{target/'repaired.npz'} ({sum(e['status']=='filled' for e in events)}/{len(events)} gaps filled)",
              flush=True)
        if bag is not None:
            export_bag(result, original, bag)
            print(bag, flush=True)


def run(args):
    if args.command == "convert":
        convert(args)
    elif args.command == "train":
        train(args)
    elif args.command == "restore":
        restore(args)
    elif args.command == "evaluate":
        from .evaluation import evaluate
        protect_sources(args.output, args.trials)
        with new_directory(args.output) as stage:
            report = evaluate(trial_paths(args.trials), args.checkpoint, stage, durations=args.durations,
                              patterns=args.patterns, samples=args.samples, seed=args.seed,
                              split=args.split, device=args.device, batch_size=args.batch_size, hermite=args.hermite)
        print(f"{args.output/'evaluation.json'} ({len(report['cases'])} cases, {len(report['skipped'])} skipped)")
        if not report["cases"]:
            raise ValueError("No evaluable cases. See the saved report for coverage.")
    elif args.command == "export-bag":
        from .bagio import export_bag
        data = read_trial(args.repaired)
        if "filled_pos" not in data:
            raise ValueError("Export needs a repaired.npz")
        meta = metadata(data)
        original = args.original_bag or Path(meta["source_bag"])
        destination = under_root(args.output, meta["relative_bag"])
        protect_sources(destination, [original])
        export_bag(data, original, destination)
        print(destination)
    elif args.command == "export-windows":
        from .downstream import export_windows
        data = read_trial(args.repaired)
        protect_sources(args.output, [args.repaired, Path(metadata(data)["source_bag"])])
        with new_directory(args.output) as stage:
            count = export_windows(data, stage, include_filled=args.include_filled,
                                   stride=args.stride, imu_orientation=args.imu_orientation)
        print(f"{args.output}: {count} windows")
    else:
        from .preview import render_clip
        render_clip(read_trial(args.repaired), args.output, args.start, args.duration, args.stride)
        print(args.output)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        run(args)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f"dataset-interpolate: {exc}", file=sys.stderr)
        return 1
    return 0
