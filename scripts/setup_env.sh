#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" ]]; then
  echo 'Activate a Python 3.11 venv/conda environment first.' >&2
  exit 1
fi
python -c 'import sys; assert sys.version_info >= (3, 9), "Python >=3.9 required; use 3.11"'
case "${1:-}" in
  cpu|cu121|cu124)
    python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url "https://download.pytorch.org/whl/$1"
    ;;
  existing)
    python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__)'
    ;;
  *)
    echo 'Usage: bash scripts/setup_env.sh cpu|cu121|cu124|existing' >&2
    exit 2
    ;;
esac
python -m pip install -r requirements.txt
if [[ "$1" == existing ]]; then
  python -m scripts.check_dependencies
else
  python -m pip check
fi
