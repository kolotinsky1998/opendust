#!/bin/bash
set -euo pipefail

EXAMPLE_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$EXAMPLE_DIR"
PYTHON_EXECUTABLE="${OPENDUST_PYTHON:-$(command -v python3)}"
if ! "$PYTHON_EXECUTABLE" -c 'import opendust_jax, numpy, scipy' >/dev/null 2>&1; then
  echo "Python $PYTHON_EXECUTABLE cannot import OpenDust/NumPy/SciPy. Activate the OpenDust environment first." >&2
  exit 1
fi
if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch is unavailable" >&2
  exit 1
fi

export_spec="ALL,OPENDUST_EXAMPLE_DIR=$EXAMPLE_DIR,OPENDUST_PYTHON=$PYTHON_EXECUTABLE"
submission="$(sbatch --parsable --chdir="$EXAMPLE_DIR" --export="$export_spec" "$EXAMPLE_DIR/slurm_vertical_optimization.sh")"
job_id="${submission%%;*}"
if [[ -z "$job_id" ]]; then
  echo "Slurm returned an empty job id" >&2
  exit 1
fi
echo "vertical_optimization=$job_id"
