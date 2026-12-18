#!/bin/bash
#SBATCH --job-name=od-wake139-ctl
#SBATCH --account=proj_1827
#SBATCH --partition=rocky
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --no-requeue
set -euo pipefail
cd "$1"
shift
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/../../src${PYTHONPATH:+:$PYTHONPATH}"
echo "Controller ${SLURM_JOB_ID:?} on $(hostname), $(date)"
exec "${OPENDUST_PYTHON:-python3}" -u campaign.py target --controller-step "$@"
