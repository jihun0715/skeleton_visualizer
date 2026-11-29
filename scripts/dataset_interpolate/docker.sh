#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
WS_DIR=$(cd -P -- "$SCRIPT_DIR/../.." && pwd -P)
dataset_dir="$WS_DIR/dataset"
output_dir="$WS_DIR/output/dataset_interpolate"
container_name=dataset-interpolate
image_tag=''
gpu_id=0
mode=''

usage() {
    cat <<'EOF'
Usage: scripts/dataset_interpolate/docker.sh [options] [--] [COMMAND [ARG ...]]

Start the installed dataset_interpolate package in /opt/dataset_interpolate.
Without a command, start bash. The dataset and output host paths must be disjoint.

  --dataset DIR  Existing host dataset mounted read-only at /dataset (default: soccer_ws/dataset)
  --output DIR   Persistent directory mounted at /output (default: soccer_ws/output/dataset_interpolate)
  --image TAG    Image tag (GPU default: dataset-interpolate:latest; CPU default: dataset-interpolate:cpu)
  --name NAME    New container name (default: dataset-interpolate)
  --gpu ID|all   One GPU index/UUID, or all NVIDIA GPUs (default: 0)
  --cpu          Run without NVIDIA devices
  -h, --help     Show this help

To train on an exposed GPU, pass --device cuda to dataset-interpolate train.
EOF
}

fail() { printf '%s\n' "$*" >&2; exit 2; }
require_value() {
    [[ $# -ge 2 && -n "$2" && "$2" != -* ]] || fail "$1 requires a value."
}
while (($#)); do
    case "$1" in
        --dataset) require_value "$@"; dataset_dir=$2; shift 2 ;;
        --output)  require_value "$@"; output_dir=$2; shift 2 ;;
        --image)   require_value "$@"; image_tag=$2; shift 2 ;;
        --name)    require_value "$@"; container_name=$2; shift 2 ;;
        --gpu)
            require_value "$@"; [[ "$mode" != cpu ]] || fail 'Select either --cpu or --gpu.'
            mode=gpu; gpu_id=$2; shift 2 ;;
        --cpu) [[ "$mode" != gpu ]] || fail 'Select either --cpu or --gpu.'; mode=cpu; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        -*) fail "Unknown option: $1 (use -- before a container command beginning with -)." ;;
        *) break ;;
    esac
done

[[ $container_name =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || fail "Invalid container name: $container_name"
if [[ "$mode" == cpu ]]; then
    image_tag=${image_tag:-dataset-interpolate:cpu}
else
    image_tag=${image_tag:-dataset-interpolate:latest}
    [[ $gpu_id == all || $gpu_id =~ ^[0-9]+$ || $gpu_id =~ ^(GPU|MIG)-[A-Za-z0-9/-]+$ ]] ||
        fail '--gpu requires an index, a GPU/MIG UUID, or all.'
fi
[[ $image_tag != *[[:space:]]* ]] || fail "Invalid image tag: $image_tag"

check_mount_path() {
    # Docker parses --mount as CSV. Refuse ambiguous paths before creating a directory.
    case "$1" in *','*|*'"'*|*[[:cntrl:]]*) fail "Unsupported comma, quote or control character in mount path: $1" ;; esac
}
check_mount_path "$dataset_dir"
check_mount_path "$output_dir"
[[ -d "$dataset_dir" && -r "$dataset_dir" && -x "$dataset_dir" ]] || fail "Cannot read dataset directory: $dataset_dir"
dataset_dir=$(cd -P -- "$dataset_dir" && pwd -P)

# Resolve through symlinks, including an output whose last components do not exist yet.
# This avoids creating directories inside /dataset while checking for mount overlap.
resolve_output() {
    local target=$1 path=/ part
    [[ $target == /* ]] || target="$(pwd -P)/$target"
    local -a pieces
    IFS=/ read -r -a pieces <<< "$target"
    for part in "${pieces[@]}"; do
        case "$part" in
            ''|.) continue ;;
            ..) path=${path%/*}; path=${path:-/}; continue ;;
        esac
        path="${path%/}/$part"
        if [[ -d $path ]]; then
            path=$(cd -P -- "$path" && pwd -P)
        elif [[ -e $path || -L $path ]]; then
            fail "Output path component is not a directory: $path"
        fi
    done
    printf '%s\n' "$path"
}
output_dir=$(resolve_output "$output_dir")
check_mount_path "$dataset_dir"
check_mount_path "$output_dir"
if [[ "$output_dir/" == "${dataset_dir%/}/"* || "$dataset_dir/" == "${output_dir%/}/"* ]]; then
    fail "Dataset and output must be disjoint host directories: $dataset_dir and $output_dir"
fi
command -v docker >/dev/null || fail 'Docker is not installed or not in PATH.'
if docker container inspect "$container_name" >/dev/null 2>&1; then
    fail "Container '$container_name' already exists. Supply a different --name."
fi
mkdir -p -- "$output_dir"
[[ -w "$output_dir" && -x "$output_dir" ]] || fail "Cannot write output directory: $output_dir"

args=(run --rm --init --name "$container_name" --shm-size 2g --user "$(id -u):$(id -g)")
args+=(--workdir /opt/dataset_interpolate --env MPLBACKEND=Agg)
args+=(--mount "type=bind,src=$dataset_dir,dst=/dataset,readonly")
args+=(--mount "type=bind,src=$output_dir,dst=/output")
if [[ "$mode" == cpu ]]; then
    args+=(--env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES=-1)
elif [[ "$gpu_id" == all ]]; then
    args+=(--gpus all)
else
    args+=(--gpus "device=$gpu_id")
fi
args+=(-i)
if [[ -t 0 && -t 1 ]]; then args+=(-t); fi
if (($# == 0)); then set -- bash; fi
exec docker "${args[@]}" "$image_tag" "$@"
