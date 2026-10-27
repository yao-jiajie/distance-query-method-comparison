#!/usr/bin/env bash
set -euo pipefail
method_signed_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 IGL_NUM_THREADS=1
exec "${method_signed_root}/.venv/bin/python" "${method_signed_root}/methods/method_05_bspline/signed_runner.py" "$@"
