#!/usr/bin/env bash
# Configure and install the Cliboaid library + Cliboaid Guard app.
set -euo pipefail

SOURCE="${BASH_SOURCE[0]}"
while [ -L "$SOURCE" ]; do
  DIR="$(cd -P -- "$(dirname -- "$SOURCE")" && pwd)"
  SOURCE="$(readlink -- "$SOURCE")"
  case "$SOURCE" in
    /*) ;;
    *) SOURCE="$DIR/$SOURCE" ;;
  esac
done
ROOT="$(cd -P -- "$(dirname -- "$SOURCE")" && pwd)"

args=()
gui=0
expect_value=0
after_ddash=0
for arg in "$@"; do
  if [ "$after_ddash" -eq 1 ]; then
    args+=("$arg")
    continue
  fi
  if [ "$expect_value" -eq 1 ]; then
    args+=("$arg")
    expect_value=0
    continue
  fi
  case "$arg" in
    --)
      after_ddash=1
      args+=("--")
      ;;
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
