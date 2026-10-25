"""Discover logical bags and give them names based on their enclosing directories."""

from collections import defaultdict
import hashlib
import os
from pathlib import Path
from urllib.parse import quote


def encoded_component(value):
    # Keep ordinary names (Soccer_Mocap) readable, but disambiguate the '__' separator.
    escaped = quote(value, safe='-._')
    if '__' in value or value.startswith('_') or value.endswith('_'):
        escaped = escaped.replace('_', '%5F')
    return escaped


def logical_name(path):
    return path.name.removesuffix('_humble')


def discover(root: Path, output: Path, prefer_humble=True):
    found = []

    def fail(error):
        raise error

    for directory, children, files in os.walk(root, followlinks=False, onerror=fail):
        here = Path(directory)
        children[:] = sorted(c for c in children if not c.startswith('.')
                             and not (here / c).is_symlink() and (here / c).resolve() != output)
        if 'metadata.yaml' in files:
            found.append(here)
            children[:] = []  # A split bag is one sample source, never one source per .db3.
    grouped = defaultdict(list)
    for path in found:
        grouped[(path.parent, logical_name(path))].append(path)
    selected, duplicates = [], []
    for paths in grouped.values():
        paths.sort(key=lambda p: (p.name.endswith('_humble') != prefer_humble, p.name))
        selected.append(paths[0])
        for other in paths[1:]:
            duplicates.append({'selected': str(paths[0]), 'excluded': str(other)})
    selected.sort(key=lambda p: (str(p.parent), logical_name(p)))
    numbers = defaultdict(int)
    entries = []
    for path in selected:
        numbers[path.parent] += 1
        # Root may itself be a bag. In that case use its enclosing path, not its rosbag name.
        parts = ([root.parent.name] if path == root else [root.name, *path.parent.relative_to(root).parts])
        prefix = '__'.join(encoded_component(part) for part in parts)
        if len(prefix.encode()) > 170:
            prefix = prefix[:140] + '__' + hashlib.sha256(prefix.encode()).hexdigest()[:12]
        entries.append((path, f'{prefix}__take{numbers[path.parent]:03d}'))
    return entries, duplicates
