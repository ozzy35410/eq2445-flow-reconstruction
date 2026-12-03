#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Preserve the assigned CUDA_VISIBLE_DEVICES. Arguments go to the Python runner.
python -m scripts.run_pilot "$@"

