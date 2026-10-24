#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"
PACKAGE_NAME="skeleton_visualizer"
LAUNCH_FILE="skeleton_visualizer.launch.py"
CALLER_DIR="$(pwd -P)"
TOPIC_LOG_OUTPUT="${WORKSPACE_ROOT}/logs/topic_log.png"

runtime="live"
profile="body0_dynamic"
rviz="true"
graph_config=""
runtime_config=""
bag_path=""

usage() {
  cat <<'USAGE'
Usage: start_skeleton_visualizer.sh [OPTIONS]

Options:
  --runtime live|bag                 Runtime preset (default: live)
  --profile body0_dynamic|body0_static|body1_dynamic
                                     Skeleton graph preset (default: body0_dynamic)
  --rviz true|false                  Start RViz2 (default: true)
  --graph-config PATH                Override the graph config file
  --runtime-config PATH              Override the runtime config file
  --bag PATH                         Override bag.path; requires --runtime bag
  -h, --help                         Show this help

Relative override paths are resolved from the directory where this script is
invoked. Without an explicit override, package-share-relative config paths are
passed to the ROS 2 launch file.
USAGE
}

fail() {
  printf 'start_skeleton_visualizer.sh: %s\n' "$*" >&2
  exit 2
}

require_value() {
  local option="$1"
  local value="${2-}"

  if [[ -z "${value}" || "${value}" == --* ]]; then
    fail "${option} requires a value"
  fi
}

resolve_existing_file() {
  local supplied_path="$1"
  local label="$2"
  local candidate="${supplied_path}"
  local candidate_dir
  local candidate_name

  if [[ "${candidate}" != /* ]]; then
    candidate="${CALLER_DIR}/${candidate}"
  fi
  if [[ ! -f "${candidate}" ]]; then
    fail "${label} file not found: ${supplied_path}"
  fi

  candidate_dir="$(cd -- "$(dirname -- "${candidate}")" && pwd -P)"
  candidate_name="$(basename -- "${candidate}")"
  printf '%s/%s\n' "${candidate_dir}" "${candidate_name}"
}

resolve_existing_path() {
  local supplied_path="$1"
  local label="$2"
  local candidate="${supplied_path}"
  local candidate_dir
  local candidate_name

  if [[ "${candidate}" != /* ]]; then
    candidate="${CALLER_DIR}/${candidate}"
  fi
  if [[ ! -e "${candidate}" ]]; then
    fail "${label} not found: ${supplied_path}"
  fi

  if [[ -d "${candidate}" ]]; then
    (cd -- "${candidate}" && pwd -P)
    return
  fi

  candidate_dir="$(cd -- "$(dirname -- "${candidate}")" && pwd -P)"
  candidate_name="$(basename -- "${candidate}")"
  printf '%s/%s\n' "${candidate_dir}" "${candidate_name}"
}

while (( $# > 0 )); do
  case "$1" in
    --runtime)
      require_value "$1" "${2-}"
      runtime="$2"
      shift 2
      ;;
    --profile)
      require_value "$1" "${2-}"
      profile="$2"
      shift 2
      ;;
    --rviz)
      require_value "$1" "${2-}"
      rviz="$2"
      shift 2
      ;;
    --graph-config)
      require_value "$1" "${2-}"
      graph_config="$2"
      shift 2
      ;;
    --runtime-config)
      require_value "$1" "${2-}"
      runtime_config="$2"
      shift 2
      ;;
    --bag)
      require_value "$1" "${2-}"
      bag_path="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      fail "unexpected argument '$1'; use --help for usage"
      ;;
  esac
done

case "${runtime}" in
  live|bag) ;;
  *) fail "--runtime must be 'live' or 'bag', got '${runtime}'" ;;
esac

case "${profile}" in
  body0_dynamic|body0_static|body1_dynamic) ;;
  *) fail "--profile must be 'body0_dynamic', 'body0_static', or 'body1_dynamic', got '${profile}'" ;;
esac

case "${rviz}" in
  true|false) ;;
  *) fail "--rviz must be 'true' or 'false', got '${rviz}'" ;;
esac

if [[ -n "${bag_path}" && "${runtime}" != "bag" ]]; then
  fail "--bag requires --runtime bag"
fi

SETUP_FILE="${WORKSPACE_ROOT}/install/setup.bash"
if [[ ! -f "${SETUP_FILE}" ]]; then
  fail "${SETUP_FILE} is missing; run ${WORKSPACE_ROOT}/scripts/build.sh first"
fi

if [[ -z "${ROS_DISTRO:-}" ]]; then
  fail "ROS_DISTRO is not set; source the system ROS 2 setup file first"
fi

if [[ -n "${graph_config}" ]]; then
  graph_config="$(resolve_existing_file "${graph_config}" "graph config")"
else
  graph_config="config/profiles/${profile}.yaml"
fi

if [[ -n "${runtime_config}" ]]; then
  runtime_config="$(resolve_existing_file "${runtime_config}" "runtime config")"
else
  runtime_config="config/runtime/${runtime}.yaml"
fi

if [[ -n "${bag_path}" ]]; then
  bag_path="$(resolve_existing_path "${bag_path}" "bag path")"
fi

# Generated colcon setup files may read optional variables such as
# COLCON_TRACE without a default value. Source the overlay with nounset
# disabled, then restore this script's strict mode.
set +u
# shellcheck disable=SC1090
source "${SETUP_FILE}"
set -u

if ! command -v ros2 >/dev/null 2>&1; then
  fail "ros2 was not found after sourcing ${SETUP_FILE}"
fi

launch_arguments=(
  "graph_config_file:=${graph_config}"
  "runtime_config_file:=${runtime_config}"
  "rviz:=${rviz}"
  "topic_log_output:=${TOPIC_LOG_OUTPUT}"
)

if [[ -n "${bag_path}" ]]; then
  launch_arguments+=("bag_path:=${bag_path}")
fi

cd -- "${WORKSPACE_ROOT}"
exec ros2 launch "${PACKAGE_NAME}" "${LAUNCH_FILE}" "${launch_arguments[@]}"
