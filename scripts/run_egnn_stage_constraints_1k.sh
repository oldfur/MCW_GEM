#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
  PYTHON="${CONDA_PREFIX}/bin/python"
elif [[ -x /home/mcw/miniconda3/envs/mpgem/bin/python ]]; then
  PYTHON=/home/mcw/miniconda3/envs/mpgem/bin/python
else
  echo 'Activate the mpgem Conda environment first.' >&2
  exit 2
fi
exec "$PYTHON" -u "$ROOT/scripts/run_egnn_stage_constraints_1k.py" "$@"
