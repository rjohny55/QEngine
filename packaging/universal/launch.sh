#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/vendor"
export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ulimit -c 0
exec "${PYTHON:-python3.12}" universal.py "$@"
