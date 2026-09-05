#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

usage() {
  cat <<'USAGE'
Usage: build.sh [--help]

Build every ROS 2 package discovered under this workspace's src directory.
The system ROS 2 environment must already be sourced.
USAGE
}

fail() {
  printf 'build.sh: %s\n' "$*" >&2
  exit 2
}

if (( $# > 0 )); then
  case "$1" in
    -h|--help)
      if (( $# == 1 )); then
        usage
        exit 0
      fi
      fail "--help does not accept additional arguments"
      ;;
    *)
      fail "unexpected argument '$1'; use --help for usage"
      ;;
  esac
fi

if [[ -z "${ROS_DISTRO:-}" ]]; then
  fail "ROS_DISTRO is not set; source the system ROS 2 setup file first"
fi

if ! command -v colcon >/dev/null 2>&1; then
  fail "colcon was not found in PATH; install/source the ROS 2 development tools first"
fi

if [[ ! -d "${WORKSPACE_ROOT}/src" ]]; then
  fail "source directory not found: ${WORKSPACE_ROOT}/src"
fi

cd -- "${WORKSPACE_ROOT}"
exec colcon build --symlink-install
