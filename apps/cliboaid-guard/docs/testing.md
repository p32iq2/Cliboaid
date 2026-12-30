# Testing

## Automated tests (no AI models required)

The automated suite exercises the real Cliboaid public API and application
pipeline wherever practical, with lightweight development mocks and injected
test boundaries so that no model weights, llama.cpp installations, or optional
local-model dependencies (`pytorch` extra) are needed.

Install both packages and their test tools with `./install.sh --with-tests`
from the repository root, then run:

```bash
cd apps/cliboaid-guard
"$VENV/bin/python" -m pytest
```

The Cliboaid library tests are separate and run from the repository root with
the configured venv's Python. The test suite is hermetic and does not create
extra virtual environments.

Coverage includes:

- Clipboard event framing and the Wayland watch bridge (including verifying
  that password-manager hints and non-text events never read stdin, wl-clipboard
  2.3.0 missing-`CLIPBOARD_TYPE` fallback, fail-closed unknown states, oversized
  content rejection, helper self-test, protocol-error cleanup, and late
  first-frame handling).
- wl-clipboard version enforcement (>= 2.3.0) and Wayland watcher/write
  argument handling (content passed via stdin, never argv).
- X11 Qt clipboard text, binary, and password-manager-hint handling.
- Configuration defaults/validation/atomic save, autostart, and path
  resolution.
- Strict `score > threshold` warning policy (default 0.60), pause/resume,
  dismiss, deduplication, stale-result rejection, explanation/redaction
  workflows, clipboard-change replacement guard, write-failure rollback, and
  no in-memory retention after non-sensitive results.
- AI service status handling: explicit development mode using lightweight,
  content-independent mock components (no pattern/word detection); real
  Cliboaid public-API integration in normal mode, including missing or invalid
  config and missing model behavior; feature capability detection; remote
  endpoint opt-in gating; reload/handle retirement.
- Dialogs, settings persistence signals, tray states, notification callback
  dispatch, and an end-to-end headless application workflow (clipboard event →
  detection → warning → explanation → redaction preview → edit → clipboard
  replacement → dismiss).

Automated tests do not require model weights. They verify that normal mode
reports unavailable status and never silently simulates detection; the pending
items below cover real-model and real-desktop verification when models and
llama.cpp are configured.

## Pending real-model and desktop integration tests

These are intentionally deferred until models and llama.cpp are installed and
configured on the target desktop:

1. **Real Cliboaid inference verification**: load the actual
   `pplx-decider-flash-v1.3` BF16 / INT8 model and verify `score()` latency,
   accuracy on a calibration set, and threshold behavior around 0.60.
2. **Real explanation/redaction verification**: with a configured llama.cpp
   GGUF model, verify explanation quality (no literal value leakage), redaction
   completeness, max-token truncation behavior, and editable-preview handling.
3. **Model lifecycle and resource benchmarks**: cold load, warm inference,
   idle unload/reload, GPU/CPU usage, INT8 quantization behavior, and startup
   warm-up under the real Cliboaid configuration.
4. **Real managed and external llama-server paths**: startup, health checks,
   timeouts, failure recovery, and clean shutdown via `Detector.close()`.
5. **Plasma Wayland end-to-end**: `wl-paste --watch` with the installed
   wl-clipboard >= 2.3.0 on KDE Plasma 6 / KWin, password-manager hint from a
   real password manager (e.g. KeePassXC), notification actions ("Review" /
   "Dismiss"), tray menu, and autostart.
6. **X11 end-to-end**: unfocused clipboard change monitoring under a real X11
   session, Klipper/CopyQ coexistence, redacted replacement ownership handoff,
   and clipboards containing custom `x-kde-passwordManagerHint` targets.
7. **Remote endpoint verification**: a deliberate non-loopback Cliboaid
   `server_url` configuration (only in an isolated test environment) to verify
   opt-in gating, UI warnings, and lack of network calls when not opted in.
8. **Manual UI/accessibility checks**: modal/non-modal behavior, focus handling,
   high-DPI icons, light/dark Breeze theme readability, and multi-monitor
   placement.
