#!/bin/bash
#SBATCH --job-name=od-wake139
#SBATCH --account=proj_1827
#SBATCH --partition=rocky
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --no-requeue
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
if type module >/dev/null 2>&1; then
    module load cuda/12.9
fi
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OD_REVISION="$(git rev-parse HEAD 2>/dev/null || echo unversioned)"
export PYTHONPATH="$PWD/../../src${PYTHONPATH:+:$PYTHONPATH}"
exec "${OPENDUST_PYTHON:-python3}" -u run_case.py "$1" --manifest "$2" --index "${SLURM_ARRAY_TASK_ID:?}"
