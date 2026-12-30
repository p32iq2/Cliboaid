#!/usr/bin/env bash
# Install the Cliboaid library and Cliboaid Guard app into one shared venv.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"
PYTHON="${PYTHON:-python3}"

usage() {
  cat <<'EOF'
Usage: ./install.sh [--cpu] [--desktop]

Creates .venv in the repository root and installs the Cliboaid library
(with its PyTorch/AI dependencies) plus the Cliboaid Guard desktop app in
editable mode, including their test tools.

Options:
  --cpu       Install CPU-only PyTorch wheels first (useful on machines
              without configured GPU acceleration).
  --desktop   Also install a per-user application-menu entry and icon for
              Cliboaid Guard.
  -h, --help  Show this help.

Models are not downloaded. Start the app with ./cliboaid-guard
(use ./cliboaid-guard --dev-mode to try it without models).
EOF
}

CPU_TORCH=0
INSTALL_DESKTOP=0
for arg in "$@"; do
  case "$arg" in
    --cpu) CPU_TORCH=1 ;;
    --desktop) INSTALL_DESKTOP=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; usage >&2; exit 2 ;;
  esac
done

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Error: Python 3.12+ is required, but '$PYTHON' was not found." >&2
  exit 1
fi
if ! "$PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)'; then
  echo "Error: Python 3.12+ is required (found $("$PYTHON" --version 2>&1))." >&2
  exit 1
fi

if [ ! -x "$VENV/bin/python" ]; then
  echo "Creating virtual environment at $VENV ..."
  if ! "$PYTHON" -m venv "$VENV" >/dev/null 2>&1; then
    echo "venv module lacks ensurepip; creating without pip and bootstrapping pip ..."
    rm -rf "$VENV"
    "$PYTHON" -m venv --without-pip "$VENV"
  fi
fi

if ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
  echo "Bootstrapping pip in $VENV ..."
  if ! "$VENV/bin/python" -c 'import ensurepip; ensurepip.bootstrap()' >/dev/null 2>&1; then
    get_pip="$(mktemp)"
    trap 'rm -f "$get_pip"' EXIT
    if command -v curl >/dev/null 2>&1; then
      curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "$get_pip"
    elif command -v wget >/dev/null 2>&1; then
      wget -qO "$get_pip" https://bootstrap.pypa.io/get-pip.py
    else
      echo "Error: could not bootstrap pip (need curl or wget, or install python3-venv)." >&2
      exit 1
    fi
    "$VENV/bin/python" "$get_pip"
    rm -f "$get_pip"
    trap - EXIT
  fi
fi

PIP=("$VENV/bin/python" -m pip)
if [ "$CPU_TORCH" -eq 1 ]; then
  echo "Installing CPU-only PyTorch ..."
  "${PIP[@]}" install --upgrade torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu
fi

echo "Installing Cliboaid library and Cliboaid Guard ..."
(
  cd "$ROOT"
  "${PIP[@]}" install -e ".[pytorch,dev]"
)
(
  cd "$ROOT/apps/cliboaid-guard"
  "${PIP[@]}" install -e ".[dev]"
)

if [ "$INSTALL_DESKTOP" -eq 1 ]; then
  DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
  "$VENV/bin/python" - "$ROOT" "$DATA_HOME" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
data_home = Path(sys.argv[2])
apps_dir = data_home / "applications"
icon_dir = data_home / "icons" / "hicolor" / "scalable" / "apps"
apps_dir.mkdir(parents=True, exist_ok=True)
icon_dir.mkdir(parents=True, exist_ok=True)

launcher = str(root / "cliboaid-guard")
quoted = (
    launcher.replace("\\", "\\\\")
    .replace('"', '\\"')
    .replace("`", "\\`")
    .replace("$", "\\$")
    .replace("%", "%%")
)
exec_value = f'"{quoted}"'
packaging = root / "apps" / "cliboaid-guard" / "packaging"
template = (packaging / "cliboaid-guard.desktop").read_text(encoding="utf-8")
lines = []
for line in template.splitlines():
    if line.startswith("Exec="):
        line = f"Exec={exec_value}"
    lines.append(line)
desktop_path = apps_dir / "cliboaid-guard.desktop"
desktop_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
(icon_dir / "cliboaid-guard.svg").write_bytes(
    (packaging / "cliboaid-guard.svg").read_bytes()
)
print(f"Installed application-menu entry: {desktop_path}")
PY
  if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$DATA_HOME/applications" >/dev/null 2>&1 || true
  fi
fi

echo
echo "Installation complete."
echo "Start Cliboaid Guard:"
echo "  $ROOT/cliboaid-guard              # normal mode (configure Cliboaid models first)"
echo "  $ROOT/cliboaid-guard --dev-mode   # workflow demo without models"
if [ "$INSTALL_DESKTOP" -eq 0 ]; then
  echo "Optional: rerun with --desktop to add Cliboaid Guard to your application menu."
fi
echo "Wayland note: clipboard monitoring needs wl-clipboard >= 2.3.0; X11 needs no extra tools."
