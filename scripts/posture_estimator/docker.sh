#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
PACKAGE_DIR="$WS_DIR/src/posture_estimator"
DATASET_DIR="$WS_DIR/dataset"
IMAGE="posture-estimator:latest"
NAME="posture-estimator"
GPU="0"
CPU=0
GUI=0

usage() {
    cat <<'EOF'
Usage: scripts/posture_estimator/docker.sh [options] [-- COMMAND [ARG ...]]

Mount src/posture_estimator at /posture_estimator and the dataset at /dataset (read-only).
An interactive bash shell starts if COMMAND is omitted.

  --dataset PATH  Host dataset directory (default: soccer_ws/dataset)
  --image TAG     Image tag (default: posture-estimator:latest)
  --name NAME     Container name (default: posture-estimator)
  --gpu ID        One GPU index/UUID, or 'all' (default: 0)
  --cpu           Run without NVIDIA GPU passthrough
  --gui           Enable Linux X11 windows for RViz and pose visualization
  -h, --help      Show this help

Examples:
  scripts/posture_estimator/docker.sh --dataset /data/soccer
  scripts/posture_estimator/docker.sh --dataset /data/soccer --gpu 0 -- python -c 'import torch; print(torch.cuda.is_available())'
  scripts/posture_estimator/docker.sh --dataset /data/soccer --gui

GPU mode requires an NVIDIA driver and NVIDIA Container Toolkit on the Linux host.
--gui reuses DISPLAY and an existing Xauthority cookie; it does not change xhost access.
The container is removed after exit, but source files and runs/ stay on the host.
EOF
}

require_value() {
    [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "$1 requires a value." >&2; exit 2; }
}

while (($#)); do
    case "$1" in
        --dataset) require_value "$@"; DATASET_DIR="$2"; shift 2 ;;
        --image) require_value "$@"; IMAGE="$2"; shift 2 ;;
        --name) require_value "$@"; NAME="$2"; shift 2 ;;
        --gpu) require_value "$@"; GPU="$2"; CPU=0; shift 2 ;;
        --cpu) CPU=1; shift ;;
        --gui) GUI=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        *) echo "Unknown argument: $1 (put commands after --)." >&2; usage >&2; exit 2 ;;
    esac
done

command -v docker >/dev/null 2>&1 || { echo "Docker is not installed or is not on PATH." >&2; exit 1; }
[[ -d "$PACKAGE_DIR" ]] || { echo "Package directory not found: $PACKAGE_DIR" >&2; exit 1; }
[[ -d "$DATASET_DIR" ]] || { echo "Dataset directory not found: $DATASET_DIR. Set --dataset PATH." >&2; exit 1; }
DATASET_DIR="$(cd -- "$DATASET_DIR" && pwd)"

# Docker --mount uses commas as separators; reject such paths rather than misparse them.
if [[ "$PACKAGE_DIR" == *,* || "$DATASET_DIR" == *,* ]]; then
    echo "Docker mount paths must not contain commas." >&2
    exit 2
fi

if docker container inspect "$NAME" >/dev/null 2>&1; then
    echo "Container '$NAME' already exists. Choose a different --name, or manage that container yourself." >&2
    exit 1
fi

ARGS=(run --rm --init --name "$NAME" --shm-size 2g)
ARGS+=(--user "$(id -u):$(id -g)" --workdir /posture_estimator)
ARGS+=(--mount "type=bind,src=$PACKAGE_DIR,dst=/posture_estimator")
ARGS+=(--mount "type=bind,src=$DATASET_DIR,dst=/dataset,readonly")

# TTY allocation is only appropriate when launched from an interactive terminal.
if [[ -t 0 ]]; then ARGS+=(-i); fi
if [[ -t 0 && -t 1 ]]; then ARGS+=(-t); fi

if (( ! CPU )); then
    if [[ "$GPU" == "all" ]]; then
        ARGS+=(--gpus all)
    else
        [[ "$GPU" != *,* ]] || { echo "--gpu accepts one index/UUID, or 'all'." >&2; exit 2; }
        ARGS+=(--gpus "device=$GPU")
    fi
fi

if (( GUI )); then
    [[ -n "${DISPLAY:-}" ]] || { echo "--gui requires DISPLAY from a Linux X11 session." >&2; exit 1; }
    [[ -d /tmp/.X11-unix ]] || { echo "--gui requires the Linux X11 socket directory /tmp/.X11-unix." >&2; exit 1; }
    # FamilyLocal Xauthority entries include the host name.
    ARGS+=(--hostname "$(hostname)" --env "DISPLAY=$DISPLAY" --env MPLBACKEND=TkAgg)
    ARGS+=(--env QT_X11_NO_MITSHM=1)
    if (( ! CPU )); then
        ARGS+=(--env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display)
    fi
    ARGS+=(--mount type=bind,src=/tmp/.X11-unix,dst=/tmp/.X11-unix,readonly)
    XAUTH_FILE="${XAUTHORITY:-${HOME}/.Xauthority}"
    if [[ -r "$XAUTH_FILE" ]]; then
        XAUTH_FILE="$(cd -- "$(dirname -- "$XAUTH_FILE")" && pwd)/$(basename -- "$XAUTH_FILE")"
        [[ "$XAUTH_FILE" != *,* ]] || { echo "Xauthority path must not contain commas." >&2; exit 2; }
        ARGS+=(--mount "type=bind,src=$XAUTH_FILE,dst=/tmp/container.xauthority,readonly")
        ARGS+=(--env XAUTHORITY=/tmp/container.xauthority)
    fi
fi

if [[ $# -eq 0 ]]; then set -- bash; fi
exec docker "${ARGS[@]}" "$IMAGE" "$@"
