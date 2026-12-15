#!/bin/bash
#SBATCH --job-name=od-chain-bo-async3
#SBATCH --account=proj_1827
#SBATCH --partition=rocky
#SBATCH --gres=gpu:3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --time=7-00:00:00
set -euo pipefail

EXAMPLE_DIR="${OPENDUST_EXAMPLE_DIR:-${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is not set}}"
PYTHON_EXECUTABLE="${OPENDUST_PYTHON:-python3}"
CONFIG="$EXAMPLE_DIR/async_constant_optimization_config.json"
if type module >/dev/null 2>&1; then
  module load cuda/12.9
fi
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

if [[ "${1:-}" == "--profile" || "${1:-}" == "--profile-1ev" ]]; then
  if [[ "$1" == "--profile-1ev" ]]; then
    CONFIG="$EXAMPLE_DIR/async_profile_1ev_optimization_config.json"
  else
    CONFIG="$EXAMPLE_DIR/async_profile_optimization_config.json"
  fi
  echo "Re-scoring completed points from $2"
  JAX_PLATFORMS=cpu "$PYTHON_EXECUTABLE" -u "$EXAMPLE_DIR/import_async_constant_points.py" \
    --config "$CONFIG" --source "$2"
fi

echo "Starting asynchronous constant-field optimization on $(hostname)"
"$PYTHON_EXECUTABLE" -c 'import jax; devices=jax.devices(); print("JAX devices:", devices, flush=True); assert jax.default_backend()=="gpu"; assert len(devices)>=3, f"need three GPUs, found {len(devices)}"; from opendust_jax import cuda_pair_forces_available; assert cuda_pair_forces_available()'
"$PYTHON_EXECUTABLE" -u "$EXAMPLE_DIR/run_async_constant_optimization.py" --config "$CONFIG"
"$PYTHON_EXECUTABLE" -u "$EXAMPLE_DIR/postprocess_async_constant.py" --config "$CONFIG"
