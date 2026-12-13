#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENDUST_EXAMPLE_DIR="$PWD"
export OPENDUST_PYTHON="${OPENDUST_PYTHON:-$(command -v python3)}"
export OPENDUST_OUTPUT="${OPENDUST_OUTPUT:-$PWD/results_2p19}"
mkdir -p "$OPENDUST_OUTPUT"
OPENDUST_OUTPUT="$(cd "$OPENDUST_OUTPUT" && pwd)"
common=(--parsable --chdir="$PWD" --export=ALL --account="${SLURM_ACCOUNT:-proj_1827}"
        --partition="${SLURM_PARTITION:-rocky}" --ntasks=1 --cpus-per-task=4
        --output="$OPENDUST_OUTPUT/%x-%A_%a.log")
submit() {
    local id
    id=$(sbatch "${common[@]}" "$@" ) || return 1
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]] || return 1
    echo "$id"
}
prep=$(submit --job-name=chain-prep --gres=gpu:1 --time=7-00:00:00 slurm_job.sh prepare)
echo "prepare=$prep"
array=$(submit --job-name=chain-shift --gres=gpu:1 --time=2-00:00:00 --array=1-16 \
    --dependency="afterok:$prep" --kill-on-invalid-dep=yes slurm_job.sh shift)
echo "array=$array"
post=$(submit --job-name=chain-analysis --time=01:00:00 --dependency="afterok:$array" \
    --kill-on-invalid-dep=yes slurm_job.sh analyze)
echo "analysis=$post"
