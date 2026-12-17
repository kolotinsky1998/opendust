#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
exec "${OPENDUST_PYTHON:-python3}" campaign.py pilot "$@"
