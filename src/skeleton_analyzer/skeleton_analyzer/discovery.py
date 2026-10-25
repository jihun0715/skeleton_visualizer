"""Find logical bags, not individual chunks of a split bag."""

import os
from pathlib import Path


def discover_bags(root: Path) -> list[Path]:
    bags: set[Path] = set()

    def fail(error: OSError) -> None:
        raise error  # Never silently claim to have scanned unreadable directories.

    for directory, subdirs, files in os.walk(root, followlinks=False, onerror=fail):
        path = Path(directory)
        subdirs.sort()
        if 'metadata.yaml' in files:
            bags.add(path.resolve())
            subdirs[:] = []  # All chunks below this metadata belong to this bag.
            continue
        for name in sorted(files):
            candidate = path / name
            if candidate.suffix.lower() in ('.db3', '.mcap'):
                # Do not pull bags outside bag_root in through file symlinks.
                if not candidate.is_symlink():
                    bags.add(candidate.resolve())
    return sorted(bags, key=str)
