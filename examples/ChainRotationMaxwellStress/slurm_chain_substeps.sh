#!/bin/bash
#SBATCH --job-name=od-chain-substep
#SBATCH --account=proj_1827
#SBATCH --partition=rocky
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=7-00:00:00
set -euo pipefail

EXAMPLE_DIR="${OPENDUST_EXAMPLE_DIR:-${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is not set}}"
if [[ -f "$EXAMPLE_DIR/examples/ChainRotationMaxwellStress/run.py" ]]; then
  EXAMPLE_DIR="$EXAMPLE_DIR/examples/ChainRotationMaxwellStress"
fi
if [[ ! -f "$EXAMPLE_DIR/evaluation_027.json" || ! -f "$EXAMPLE_DIR/run.py" ]]; then
  echo "Submit from the repository root or examples/ChainRotationMaxwellStress, or set OPENDUST_EXAMPLE_DIR." >&2
  exit 1
fi
REPO_DIR="$(cd "$EXAMPLE_DIR/../.." && pwd)"
PYTHON_EXECUTABLE="${OPENDUST_PYTHON:-python3}"
OUTPUT_DIR="$EXAMPLE_DIR/results/chain_substeps_027_${SLURM_JOB_ID:?SLURM_JOB_ID is not set}"

# Array tasks share the completed reference background but start fresh trajectories.
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if (( $# )); then
    echo "Array mode uses the reference preset. Set OPENDUST_REFERENCE_DIR to select its directory." >&2
    exit 2
  fi
  REFERENCE_DIR="${OPENDUST_REFERENCE_DIR:-$EXAMPLE_DIR/results/chain_substeps_027_4609009}"
  BASE_SEED="${OPENDUST_SEED_BASE:-739328}"
  TASK_SEED=$((BASE_SEED + SLURM_ARRAY_TASK_ID))
  OUTPUT_DIR="$EXAMPLE_DIR/results/repeats_${SLURM_ARRAY_JOB_ID:?}/seed_$TASK_SEED"
  set -- --background "$REFERENCE_DIR/presheath_background.npz" --seed "$TASK_SEED"
fi

if type module >/dev/null 2>&1; then
  module load cuda/12.9
fi
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "Starting the all-grain substep force calculation on $(hostname)"
"$PYTHON_EXECUTABLE" -c '
import jax
from opendust_jax import cuda_pair_forces_available

print("JAX devices:", jax.devices(), flush=True)
if jax.default_backend() != "gpu" or not cuda_pair_forces_available():
    raise SystemExit("A JAX GPU backend and the OpenDust CUDA FFI library are required.")
'
exec "$PYTHON_EXECUTABLE" -u "$EXAMPLE_DIR/run.py" \
  --config "$EXAMPLE_DIR/evaluation_027.json" --chain-substeps --output "$OUTPUT_DIR" "$@"
