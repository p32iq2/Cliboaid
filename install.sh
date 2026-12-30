#!/usr/bin/env bash
# Configure and install the Cliboaid library + Cliboaid Guard app.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
args=()
gui=0
expect_value=0
for arg in "$@"; do
  if [ "$expect_value" -eq 1 ]; then
    args+=("$arg")
    expect_value=0
    continue
  fi
  case "$arg" in
    --gui)
      gui=1
      ;;
    --config|--venv|--python|--library-extras|--guard-extras|--pip-args)
      args+=("$arg")
      expect_value=1
      ;;
    *)
      args+=("$arg")
      ;;
  esac
done
if [ "$gui" -eq 1 ]; then
  exec "${PYTHON:-python3}" "$ROOT/scripts/setup_gui.py" "${args[@]}"
fi
exec "${PYTHON:-python3}" "$ROOT/scripts/cliboaid_env.py" "$@"
