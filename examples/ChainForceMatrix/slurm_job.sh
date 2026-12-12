#!/bin/bash
set -euo pipefail
cd "${OPENDUST_EXAMPLE_DIR:?}"
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/../../src${PYTHONPATH:+:$PYTHONPATH}"
args=("$1" --output "${OPENDUST_OUTPUT:?}")
if [[ "$1" != analyze ]]; then
    if type module >/dev/null 2>&1; then
        module load cuda/12.9
    fi
    "$OPENDUST_PYTHON" -c 'import jax, opendust_jax as od
print(jax.devices())
if jax.default_backend() != "gpu" or not od.cuda_pair_forces_available():
    raise SystemExit("OpenDust requires a GPU and CUDA pair forces")'
else
    export JAX_PLATFORMS=cpu
fi
if [[ "$1" == shift ]]; then
    args+=(--index "${SLURM_ARRAY_TASK_ID:?}")
fi
exec "$OPENDUST_PYTHON" -u workflow.py "${args[@]}"
