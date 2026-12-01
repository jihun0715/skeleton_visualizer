"""Paths and atomic publishing for trial outputs. Inputs are never opened for writing."""
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_relative(name):
    rel = Path(name)
    if rel.is_absolute() or not rel.parts or ".." in rel.parts:
        raise ValueError(f"Invalid relative bag path: {name!r}")
    return rel


def under_root(root, relative):
    root = Path(root).resolve()
    target = (root / safe_relative(relative)).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Output escapes root: {target}")
    return target


def protect_sources(destination, sources):
    dest = Path(destination).resolve()
    for source in sources:
        source = Path(source).resolve()
        if dest.is_relative_to(source) or source.is_relative_to(dest):
            raise ValueError(f"Input and output must be separate: {source}, {dest}")


@contextmanager
def new_directory(path, *, allow_empty=False):
    """Build an entire result beside its destination, publish only after success."""
    path = Path(path)
    if path.exists() and not (allow_empty and path.is_dir() and not any(path.iterdir())):
        raise FileExistsError(f"Output already exists: {path}. Choose a new output directory.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".interpolate-") as staging:
        yield Path(staging)
        if path.exists() and not (allow_empty and path.is_dir() and not any(path.iterdir())):
            raise FileExistsError(f"Output appeared during processing: {path}")
        os.rename(staging, path)


def find_bags(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Expected ROS 2 bag directory or dataset root: {root}")
    if (root / "metadata.yaml").is_file():
        return [(root, Path(root.name))]
    result = [(p.parent, p.parent.relative_to(root)) for p in sorted(root.rglob("metadata.yaml"))]
    if not result:
        raise ValueError(f"No ROS 2 bag metadata.yaml under {root}")
    return result


def trial_paths(inputs):
    files = []
    for item in inputs:
        path = Path(item).resolve()
        if path.is_file() and path.suffix == ".npz":
            files.append(path)
        elif path.is_dir():
            candidates = sorted(path.rglob("trial.npz"))
            if not candidates:
                raise ValueError(f"No trial.npz under {path}")
            files.extend(candidates)
        else:
            raise ValueError(f"Invalid trial NPZ or root: {path}")
    return list(dict.fromkeys(files))
