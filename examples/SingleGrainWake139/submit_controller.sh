#!/bin/bash
# Submit one CPU controller; later rounds are scheduled by Slurm.
set -euo pipefail
cd "$(dirname "$0")"
exec "${OPENDUST_PYTHON:-python3}" -u campaign.py target --submit-controller "$@"
