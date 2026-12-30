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
../../.venv/bin/python -m pytest
```

The configured installer default is `.venv`; substitute your configured
`bin/python` if you chose another environment (`./install.sh --show-config`
prints the path). The Cliboaid library tests are separate and run from the
repository root with the configured venv's Python, for example:

```bash
./.venv/bin/python -m pytest
./.venv/bin/python -m pytest -m "integration or llama"
```

Plain `pytest` in the repository root deselects `integration` and `llama`
markers by default via `pyproject.toml`; pass `-m "integration or llama"` (or a
narrower marker expression) to run model/`llama.cpp` integration tests. The
Guard test suite is hermetic and does not create extra virtual environments.

Coverage includes:

- Clipboard event framing and the Wayland watch bridge (including verifying
  that password-manager hints and non-text events never read stdin, wl-clipboard
  2.3.0 missing-`CLIPBOARD_TYPE` fallback, fail-closed unknown states, oversized
  content rejection, helper self-test, protocol-error cleanup, deterministic
  per-watcher-process first-frame baseline skip including delayed baselines,
  and processing of the following frame as new content).
- wl-clipboard version enforcement (>= 2.3.0) and Wayland watcher/write
  argument handling (content passed via stdin, never argv, serialized
  latest-request-wins writes, worker wake-up for sequential replacements,
  superseded-token failure reporting, shutdown cancellation, and fake-process
  tests for crash/restart, read/stall timeouts, and bounded stderr).
- X11 Qt clipboard text, binary, password-manager-hint handling, per-event-loop
  coalescing, and oversized-content rejection after Qt materialization.
- Configuration defaults/validation/atomic save, fail-closed invalid/missing
  explicit config with protection disabled, private `.bak` backup on first
  save, remote provider HTTPS non-loopback enforcement and explicit loopback
  HTTP consent/reset, autostart, path resolution, and the private rotating
  application log path/permissions under `$XDG_STATE_HOME`.
- Strict `score > threshold` warning policy (default 0.60), pause/resume,
  dismiss, deduplication, stale-result rejection, explanation/redaction
  workflows, clipboard-change replacement guard, write-failure rollback, and
  no in-memory retention after non-sensitive results.
- AI service status handling: explicit development mode using lightweight,
  content-independent mock components (no pattern/word detection); real
  Cliboaid public-API integration in normal mode, including missing or invalid
  config and missing model behavior; feature capability detection; remote
  endpoint opt-in gating; reload/handle retirement. Model load/score failures
  update availability to unavailable (preload or first score), except
  `InputTooLongError`/`too_long` which is reported as a too-long notice without
  changing availability, while explain/redact action failures are reported
  without changing availability.
- Dialogs, settings persistence signals, tray states, notification callback
  dispatch, and an end-to-end headless application workflow (clipboard event →
  detection → warning → explanation → redaction preview → edit → clipboard
  replacement → dismiss), including consecutive threaded redaction
  replacements and the replacement timeout watchdog (dialog error + safe log
  entry without clipboard content).

Automated tests do not require model weights. They verify that normal mode
reports unavailable status and never silently simulates detection, including
that missing models mark the app unavailable after preload or the first score
when preload is disabled (while `too_long` input does not change availability);
explain/redact action failures are shown without changing availability state. The pending items below cover real-model and
real-desktop verification when models and llama.cpp are configured.

## Pending real-model and desktop integration tests

These are intentionally deferred until models and llama.cpp are installed and
configured on the target desktop. Four explicit skipped placeholder tests in
`tests/test_pending_real_models.py` mark the major areas:

- `test_pending_real_cliboaid_inference_detection` → item 1 below;
- `test_pending_real_cliboaid_explanation_and_redaction` → item 2;
- `test_pending_real_model_lifecycle_and_benchmarks` → item 3;
- `test_pending_plasma_wayland_and_x11_real_clipboard` → items 5 and 6.

Items 4, 7, and 8 currently have no dedicated placeholder test and are tracked
here manually until dedicated tests are added.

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
   timeouts, failure recovery, and clean shutdown via `Detector.close()`. *(No
   dedicated placeholder test yet.)*
5. **Plasma Wayland end-to-end**: `wl-paste --watch` with the installed
   wl-clipboard >= 2.3.0 on KDE Plasma 6 / KWin, password-manager hint from a
   real password manager (e.g. KeePassXC), notification actions ("Review" /
   "Dismiss"), tray menu, and autostart.
6. **X11 end-to-end**: unfocused clipboard change monitoring under a real X11
   session, Klipper/CopyQ coexistence, redacted replacement ownership handoff,
   and clipboards containing custom `x-kde-passwordManagerHint` targets.
7. **Remote endpoint verification**: a deliberate non-loopback Cliboaid
   `server_url` configuration (only in an isolated test environment) for
   `llama_cpp`, `openai_compatible`, and `openrouter_decisions` to verify
   opt-in gating, UI warnings, and lack of network calls when not opted in. *(No
   dedicated placeholder test yet.)*
8. **Manual UI/accessibility checks**: modal/non-modal behavior, focus handling,
   high-DPI icons, light/dark Breeze theme readability, and multi-monitor
   placement. *(No dedicated placeholder test yet.)*
