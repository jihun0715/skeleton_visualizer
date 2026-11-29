#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONTEXT="$(cd -- "$SCRIPT_DIR/../../src/dataset_interpolate" && pwd)"
TARGET=cuda
IMAGE=""

usage() {
    cat <<'EOF'
Usage: scripts/dataset_interpolate/docker_build.sh [--cpu] [--image TAG]

Build the dataset_interpolate image, including the CLI and package tests.
  Default       Linux amd64, CUDA 12.8, dataset-interpolate:latest
  --cpu         Native Docker platform, CPU PyTorch, dataset-interpolate:cpu
  --image TAG   Override the image tag
  -h, --help    Show this help
EOF
}

while (($#)); do
    case "$1" in
        --cpu) TARGET=cpu; shift ;;
        --image)
            [[ $# -ge 2 && -n "$2" && "$2" != -* ]] || { echo "--image requires a tag" >&2; exit 2; }
            IMAGE="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

command -v docker >/dev/null 2>&1 || { echo "Docker is not on PATH." >&2; exit 1; }
ARGS=(build --file "$CONTEXT/Dockerfile" --target "$TARGET")
if [[ "$TARGET" == cuda ]]; then
    ARGS+=(--platform linux/amd64)
    IMAGE="${IMAGE:-dataset-interpolate:latest}"
else
    IMAGE="${IMAGE:-dataset-interpolate:cpu}"
fi
exec docker "${ARGS[@]}" --tag "$IMAGE" "$CONTEXT"
