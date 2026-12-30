#!/usr/bin/env bash
# Configure and install the Cliboaid library + Cliboaid Guard app.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python3}" "$ROOT/scripts/cliboaid_env.py" "$@"
