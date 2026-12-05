#!/bin/bash
set -euo pipefail

EXAMPLE_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$EXAMPLE_DIR"
PYTHON_EXECUTABLE="${OPENDUST_PYTHON:-$(command -v python3)}"
if ! "$PYTHON_EXECUTABLE" -c 'import opendust_jax, numpy, scipy' >/dev/null 2>&1; then
  echo "Activate the OpenDust Python environment before submission." >&2
  exit 1
fi
if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch is unavailable" >&2
  exit 1
fi
export_spec="ALL,OPENDUST_EXAMPLE_DIR=$EXAMPLE_DIR,OPENDUST_PYTHON=$PYTHON_EXECUTABLE"
submission="$(sbatch --parsable --chdir="$EXAMPLE_DIR" --export="$export_spec" "$EXAMPLE_DIR/slurm_local_exponential_optimization.sh")"
job_id="${submission%%;*}"
test -n "$job_id"
echo "local_exponential_optimization=$job_id"
