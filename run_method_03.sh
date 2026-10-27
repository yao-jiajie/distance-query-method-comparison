#!/usr/bin/env bash
set -euo pipefail
method_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${method_project_root}/.venv/bin/python" "${method_project_root}/methods/method_03_tsdf/runner.py" "$@"
