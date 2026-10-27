#!/usr/bin/env bash
set -euo pipefail
method_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${method_project_root}/methods/method_01_mora/runner.py" "$@"
