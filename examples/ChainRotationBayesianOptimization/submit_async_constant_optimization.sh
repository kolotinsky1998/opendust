#!/bin/bash
set -euo pipefail

EXAMPLE_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$EXAMPLE_DIR"
PYTHON_EXECUTABLE="${OPENDUST_PYTHON:-$(command -v python3)}"
if ! "$PYTHON_EXECUTABLE" -c 'import opendust_jax, jax, numpy, scipy' >/dev/null 2>&1; then
  echo "Python $PYTHON_EXECUTABLE cannot import OpenDust/JAX/NumPy/SciPy. Activate the cluster environment first." >&2
  exit 1
fi
if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch is unavailable" >&2
  exit 1
fi
slurm_script="$EXAMPLE_DIR/slurm_async_constant_optimization.sh"
submit_args=("$slurm_script")
if (( $# > 2 )); then
  echo "Usage: $0 [--reuse-previous|--profile|--profile-1ev [previous_result_directory]]" >&2
  exit 2
fi
case "${1:-}" in
  --profile-1ev)
    source_dir="${2:-$EXAMPLE_DIR/results_async_profile_2p17_T2_n1e13}"
    submit_args=(--job-name=od-chain-1ev "$slurm_script" --profile-1ev "$source_dir")
    ;;
  --profile)
    source_dir="${2:-$EXAMPLE_DIR/results_async_constant_substeps_2p17_signed_radial}"
    submit_args=(--job-name=od-chain-profile "$slurm_script" --profile "$source_dir")
    ;;
  --reuse-previous)
    shift
    if (( $# == 1 )); then
      set -- --source "$1"
    fi
    JAX_PLATFORMS=cpu "$PYTHON_EXECUTABLE" -u "$EXAMPLE_DIR/import_async_constant_points.py" "$@"
    ;;
  "") ;;
  *)
    echo "Usage: $0 [--reuse-previous|--profile|--profile-1ev [previous_result_directory]]" >&2
    exit 2
    ;;
esac

export_spec="ALL,OPENDUST_EXAMPLE_DIR=$EXAMPLE_DIR,OPENDUST_PYTHON=$PYTHON_EXECUTABLE"
submission="$(sbatch --parsable --chdir="$EXAMPLE_DIR" --export="$export_spec" "${submit_args[@]}")"
job_id="${submission%%;*}"
if [[ -z "$job_id" ]]; then
  echo "Slurm returned an empty job id" >&2
  exit 1
fi
echo "async_constant_optimization=$job_id"
