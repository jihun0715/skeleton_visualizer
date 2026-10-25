#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
WORKSPACE_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

if [[ -n "${DATASET_FORMING_PYTHON:-}" ]]; then
  PYTHON_EXECUTABLE="${DATASET_FORMING_PYTHON}"
elif [[ -z "${VIRTUAL_ENV:-}" && -x "${HOME}/.venvs/rosbag-convert/bin/python" ]]; then
  PYTHON_EXECUTABLE="${HOME}/.venvs/rosbag-convert/bin/python"
else
  PYTHON_EXECUTABLE="python3"
fi

export DATASET_FORMING_WORKSPACE="${WORKSPACE_ROOT}"
export PYTHONPATH="${WORKSPACE_ROOT}/src/dataset_forming${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON_EXECUTABLE}" -m dataset_forming \
  --config "${WORKSPACE_ROOT}/src/dataset_forming/config/default.json" \
  --output "${WORKSPACE_ROOT}/dataset" "$@"
