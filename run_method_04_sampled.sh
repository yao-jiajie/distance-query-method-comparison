#!/usr/bin/env bash
set -euo pipefail
method_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "${method_project_root}/.venv/bin/python" "${method_project_root}/methods/method_04_lse/sampled_runner.py" "$@"
