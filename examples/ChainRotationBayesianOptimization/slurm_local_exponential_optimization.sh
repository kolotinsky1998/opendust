#!/bin/bash
#SBATCH --job-name=od-chain-exp-bo
#SBATCH --account=proj_1827
#SBATCH --partition=rocky
#SBATCH --gres=gpu:1
#SBATCH --time=7-00:00:00
set -euo pipefail

EXAMPLE_DIR="${OPENDUST_EXAMPLE_DIR:-${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is not set}}"
PYTHON_EXECUTABLE="${OPENDUST_PYTHON:-python3}"
if type module >/dev/null 2>&1; then
  module load cuda/12.9
fi
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

"$PYTHON_EXECUTABLE" -c 'import jax; print("JAX devices:", jax.devices(), flush=True); assert jax.default_backend() == "gpu"; from opendust_jax import cuda_pair_forces_available; assert cuda_pair_forces_available()'
"$PYTHON_EXECUTABLE" -u "$EXAMPLE_DIR/run_local_exponential_optimization.py" \
  --config "$EXAMPLE_DIR/local_exponential_optimization_config.json"
"$PYTHON_EXECUTABLE" -u "$EXAMPLE_DIR/postprocess_local_exponential.py" \
  --config "$EXAMPLE_DIR/local_exponential_optimization_config.json"
