#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
IMAGE="posture-estimator:latest"

usage() {
    cat <<'EOF'
Usage: scripts/posture_estimator/docker_build.sh [--image TAG]

Build the Linux x86_64 CUDA/PyTorch image for posture_estimator.
  --image TAG    Docker image tag (default: posture-estimator:latest)
  -h, --help     Show this help
EOF
}

while (($#)); do
    case "$1" in
        --image)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "--image requires a tag." >&2; exit 2; }
            IMAGE="$2"
            shift 2
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

command -v docker >/dev/null 2>&1 || { echo "Docker is not installed or is not on PATH." >&2; exit 1; }

exec docker build \
    --platform linux/amd64 \
    --file "$WS_DIR/Dockerfile" \
    --tag "$IMAGE" \
    "$WS_DIR"
