#!/usr/bin/env bash
set -euo pipefail
stage3_action=$1
shift
stage3_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$stage3_root"
stage3_python=${PIVOT_PYTHON:-"$stage3_root/.venv-pivot/bin/python"}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${PIVOT_BLAS_THREADS:-2}
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
exec "$stage3_python" -m pivot_stage3_1.cli "$stage3_action" "$@"
