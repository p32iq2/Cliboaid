#!/usr/bin/env bash
# Configure and install the Cliboaid library + Cliboaid Guard app.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
args=()
gui=0
for arg in "$@"; do
  if [ "$arg" = "--gui" ]; then
    gui=1
  else
    args+=("$arg")
  fi
done
if [ "$gui" -eq 1 ]; then
  exec "${PYTHON:-python3}" "$ROOT/scripts/setup_gui.py" "${args[@]}"
fi
exec "${PYTHON:-python3}" "$ROOT/scripts/cliboaid_env.py" "$@"
