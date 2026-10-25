#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

fail() {
  printf 'analyze_skeleton.sh: %s\n' "$*" >&2
  exit 2
}

if (( $# > 0 )); then
  if (( $# == 1 )) && [[ "$1" == "--help" || "$1" == "-h" ]]; then
    printf '%s\n' \
      'Usage: ./scripts/analyze_skeleton.sh' \
      'Config: src/skeleton_analyzer/config/analyzer.yaml (bag_root, input_position_unit)' \
      'Output: logs/skeleton_analyzer/<run timestamp>/'
    exit 0
  fi
  fail "실행 인자는 필요하지 않습니다. config/analyzer.yaml을 수정하세요."
fi

[[ -n "${ROS_DISTRO:-}" ]] || fail "ROS 2 setup.bash를 먼저 source하세요."
[[ -f "${WORKSPACE_ROOT}/install/setup.bash" ]] || fail "먼저 ./scripts/build.sh를 실행하세요."

set +u
source "${WORKSPACE_ROOT}/install/setup.bash"
set -u
command -v ros2 >/dev/null 2>&1 || fail "ros2 명령이 없습니다. ROS 2 환경을 확인하세요."
ros2 pkg prefix skeleton_analyzer >/dev/null 2>&1 || fail "skeleton_analyzer가 없습니다. ./scripts/build.sh로 빌드하세요."

# Read the source config so edits take effect without a rebuild.
exec ros2 run skeleton_analyzer analyze \
  --config "${WORKSPACE_ROOT}/src/skeleton_analyzer/config/analyzer.yaml" \
  --output-dir "${WORKSPACE_ROOT}/logs/skeleton_analyzer"
