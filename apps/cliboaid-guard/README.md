# Cliboaid Guard

A privacy-first Linux desktop clipboard sensitivity assistant powered by
[Cliboaid](../../README.md). It monitors newly copied plain text, warns when the
configured threshold is exceeded, and offers optional explanation, editable
redaction preview, and explicit clipboard replacement.

Cliboaid Guard is an independent application package in this repository at
`apps/cliboaid-guard/`. It uses the Cliboaid library from the repository root
through its public Python API only.

Cliboaid Guard is **not** a clipboard history manager. It does not maintain
history, persist clipboard contents, or manage another application's history.
It uses the system clipboard directly and coexists with tools such as Klipper
and CopyQ.

## Features

- Background system-tray application (PySide6 / Qt Widgets) with native KDE
  Plasma integration.
- Wayland support via `wl-clipboard >= 2.3.0` (`wl-paste --watch` / `wl-copy`).
  Each watcher process deterministically discards its first frame as the
  pre-existing selection baseline without storing its content (a compositor
  that sends no baseline would lose that first event; target Wayland
  data-control behavior sends one).
- X11 support via Qt's `QClipboard` (XFixes notifications; unfocused monitoring;
  see the X11 Qt materialization/GUI-blocking caveats under Requirements).
- Background detection through the Cliboaid public API, with latest-wins queueing
  and no GUI blocking.
- Strict warning policy: warn when `score > threshold`; default threshold 60%
  (`0.60`), configurable in Settings. This app-owned threshold is separate from
  Cliboaid's `[policy] threshold`.
- Warning actions: **Dismiss** (share nothing new), **Explain**, **Redact** →
  editable preview → explicit **Replace clipboard with redacted version**.
- Respects Cliboaid capabilities: explanation/redaction are hidden when disabled
  or absent in the Cliboaid configuration.
- Desktop notifications with generic content and Review/Dismiss actions; tray
  menu with Review warning, Pause (15 min / 1 h / until resumed), Resume,
  Settings, Quit.
- Respects `x-kde-passwordManagerHint`; password-manager secrets are skipped
  without entering application memory (Wayland helper checks hint state before
  reading stdin).
- Optional features disabled in Cliboaid config are never invoked automatically;
  explanation/redaction are only ever user-triggered.
- Remote provider gating: any non-loopback `server_url` in Cliboaid config
  (`llama_cpp`, `openai_compatible`, or `openrouter_decisions`, e.g.
  OpenRouter/OpenCode Go/Zen or a custom endpoint) blocks detection/actions
  until you explicitly check the corresponding Settings → Privacy opt-in.
- Optional **Settings → Remote AI provider** GUI: pick a provider preset
  (OpenRouter, OpenCode Go, OpenCode Zen, or custom OpenAI-compatible URL),
  enter the API key, choose/type the **LLM model** (explanation/redaction), a
  **Reasoning effort** level, and the **Decision model**. Model lists are
  fetched live from the provider's `/models` API (OpenRouter Decisions models
  come from `?output_modalities=decisions`), with a Refresh button; the model
  selectors are searchable (type any substring, case-insensitive, to filter
  the loaded list) and editable combos still accept any model ID. Reasoning
  options follow the selected
  model's API metadata (`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`;
  mandatory-reasoning models hide `none`). Guard applies the provider in memory
  over the Cliboaid config (preserving its prompts, explain/redact capability
  flags, and existing API-key/env references when Guard's key field is blank)
  and reloads the detector automatically. Guard never enables privacy opt-ins
  automatically: you must
  explicitly check the matching Settings → Privacy checkbox(es) (and Save is
  blocked until you do) for remote detection and/or remote
  explanation/redaction. Remote detection uses the typed OpenRouter Decisions
  API (`POST /api/v1/decisions`, `noul` question) when the OpenRouter preset is
  selected; OpenCode Go/Zen and Custom presets use the chat-completions Yes/No
  fallback with the selected decision model. The selected Reasoning effort is
  applied to Guard's in-memory LLM override (overriding any value in the
  referenced Cliboaid config for the session); prompts and the TOML are not
  rewritten.
- Autostart via the XDG autostart directory
  `$XDG_CONFIG_HOME/autostart/cliboaid-guard.desktop` (default
  `~/.config/autostart/cliboaid-guard.desktop`), single-instance D-Bus guard.
- Private rotating application log at `$XDG_STATE_HOME/cliboaid-guard/guard.log`
  (default `~/.local/state/cliboaid-guard/guard.log`, mode 0600 in a 0700
  directory) plus stderr. Logs contain safe lifecycle metadata and concise
  error messages only, never clipboard content or API keys; Settings displays
  the active log path.
- Explicit development mode (`--dev-mode`) with clearly marked simulated AI
  components for exercising the complete workflow without models.

See [`docs/privacy.md`](docs/privacy.md) for the full privacy model and scope
limitations, and [`docs/testing.md`](docs/testing.md) for tests plus the pending
real-model/desktop verification list.

## Requirements

- Linux first. KDE Plasma 6 is the primary target; X11 and wlroots-style Wayland
  compositors are supported. Windows/macOS are future adapter work (the
  controller/UI are UI-toolkit portable).
- Python >= 3.12.
- [Cliboaid](../../README.md) installed and importable (the base package uses
  only the Python standard library). The optional local PyTorch decision backend
  additionally requires Cliboaid's `pytorch` extra and downloaded model files;
  remote providers, user-provided `llama.cpp`, and `--dev-mode` do not.
- PySide6 Essentials (`PySide6-Essentials >= 6.8, < 7`), `tomli-w >= 1.0, < 2`,
  and `jeepney >= 0.8, < 1` (exact-typed D-Bus notification calls).
- **Wayland only:** `wl-clipboard >= 2.3.0`.
  - KWin 6.3.6 on Plasma implements `zwlr_data_control_manager_v1`, which
    wl-clipboard supports.
  - Version 2.3.0 is required for `CLIPBOARD_STATE=sensitive` password-manager
    hint reporting and modern `ext-data-control` support. Debian 13 (trixie)
    currently ships 2.2.1; install 2.3.0+ from upstream or a backport. The app
    checks the version of both `wl-paste` and `wl-copy` and reports a clear,
    non-disruptive error if either is missing/too old.
  - wl-clipboard 2.3.0 does not export `CLIPBOARD_TYPE`; the watch helper has
    a bounded, UTF-8-classifying fallback for ordinary (non-sensitive) `data`
    events so text detection still works on 2.3.0. Newer builds with
    `CLIPBOARD_TYPE` use the declared MIME type directly.
- **X11:** no extra clipboard binary; Qt handles the clipboard directly. Qt's
  `QClipboard.mimeData()` / `QMimeData.text()` synchronously transfers and
  materializes the entire offered selection on the GUI thread before Guard can
  inspect its size: the 8 MiB limit only rejects oversized content after Qt has
  loaded it (memory cannot be bounded inside Qt), and a slow or unresponsive
  selection owner can block the GUI during the read. Rapid `dataChanged`
  signals are coalesced into one read per event-loop turn.
- No custom C/C++ development is part of this project.

## Installation (development checkout)

From the repository root, run the installer. It uses the configured virtual
environment (default: `.venv` at the repository root), never creates another
venv unless `create_venv = true` / `--create-venv` is passed explicitly,
installs the Cliboaid library and Cliboaid Guard in editable mode with a
**minimal** dependency set (no PyTorch/transformers/safetensors or model
downloads by default):

```bash
# On a fresh checkout, create the default .venv first (or pass --create-venv):
python3 -m venv .venv
./install.sh             # minimal runtime install into the configured existing venv
./cliboaid-guard         # start in normal AI mode
./cliboaid-guard --dev-mode
```

On a fresh checkout `.venv` does not exist yet: create it with
`python3 -m venv .venv` or run `./install.sh --create-venv` (the installer does
not create a missing venv by default).

Remote providers from **Settings → Remote AI provider**, a user-provided
`llama.cpp` binary/GGUF, and `--dev-mode` work with this minimal install. For
the local PyTorch decision backend, explicitly install its optional
dependencies and download the model separately:

```bash
./install.sh --library-extras pytorch        # optional local-model Python deps
./.venv/bin/python scripts/download_model.py --revision COMMIT_SHA --dest "/path/to/pplx-decider-flash-v1.3"
```

The download script requires an explicit pinned commit SHA (`7-40` hexadecimal
characters; mutable branch/tag names are rejected), verifies
`release-manifest.json` and required model files (including `LICENSE`/`NOTICE`;
optional files only with `--verify-all`), rejects unsafe manifest paths or a
symlink manifest, and checks the manifest `repo_id` matches `--repo`. Point
`decision.model_path` in the Cliboaid config at the downloaded directory.

Prefer a graphical configurator? Run `./install.sh --gui` (or `./setup-gui`)
from the repository root. It uses only the system Python standard library
(Python 3.12+) and opens a localhost-only browser page before anything is
installed. The printed launch URL carries a one-time secret token in its URL
fragment; open it as printed (the page strips it from the address bar and keeps
it in session storage) and do not share it. All setup API requests require that
token plus Host/Origin validation, and candidate venv probes run in isolated
mode without executing site/`.pth` hooks. From there you can configure every
installer option, inspect the selected venv and installed package versions,
save `.cliboaid-env.toml` without installing, or run the install with live
logs. The page stops on **Quit setup**, Ctrl+C, or SIGTERM/SIGHUP (stopping any
installer child process group). Installer-only flags must be passed to
`./install.sh` without `--gui`; the setup GUI accepts `--config`, `--port`, and
`--no-browser`.

The installer never deletes or recreates an existing venv, does not download
models, and does not install test tools unless asked. After package installation
it seeds the default Cliboaid config at `~/.config/cliboaid/cliboaid.toml`
(using `$XDG_CONFIG_HOME/cliboaid/cliboaid.toml` when set) from
[`examples/cliboaid.toml`](../../examples/cliboaid.toml) if that file does not
exist yet; an existing config is never overwritten. The seeded file is a
portable example with placeholder model paths; replace `/path/to/...` values
for your machine before using local backends. Only a package install seeds it
(`--save` alone installs/seeds; `--show-config` and `--save --show-config` skip
installation and do not create it).

### Configure your venv and install options

Show the resolved configuration and whether the venv/packages are present:

```bash
./install.sh --show-config
```

Use an existing virtual environment, or save it as the default without
installing anything:

```bash
./install.sh --venv ~/.venvs/cliboaid
./install.sh --venv ~/.venvs/cliboaid --create-venv
./install.sh --venv ~/.venvs/cliboaid --save --show-config
```

`--save` alone saves the settings and then installs/seeds the config;
`--save --show-config` saves and shows the resolved settings without installing
or seeding.

Other options (all also available as config fields in `.cliboaid-env.toml` or
`CLIBOAID_*` environment variables):

- `./install.sh --with-tests` installs `dev` extras for both test suites.
- `--library-extras pytorch` opts into the optional local PyTorch decision
  model dependencies (large install; default extras are `none`).
- `./install.sh --cpu` installs pinned CPU-only PyTorch/torchvision first when
  torch is missing; it runs only when `install_library = true` and the
  `pytorch` extra is selected, otherwise it is ignored with a warning. The
  CPU preinstall resolves its own dependencies (`--no-deps` is not passed to
  it).
- `./install.sh --desktop` installs/updates a per-user application-menu entry
  and icon pointing at the repository launcher.
- `--library-extras LIST` / `--guard-extras LIST` choose extras explicitly
  (use `pytorch` for the local PyTorch decision backend; `none` clears them);
  `--pip-args "ARGS"` passes pip options such as an index URL; `--no-deps`
  passes `--no-deps` only to the local package installs, editable or
  non-editable (not the CPU PyTorch preinstall).
- `--create-venv` / `--no-create-venv` explicitly allow or forbid creating a
  missing venv (creation defaults to off); `--venv current` uses the active
  `$VIRTUAL_ENV`.
- `--no-library`, `--no-guard`, `--no-editable` choose exactly which steps run.

Settings are saved in `.cliboaid-env.toml` at the repository root (ignored by
git; see [`examples/cliboaid-guard-env.toml`](../../examples/cliboaid-guard-env.toml)).
Precedence is CLI flags > environment variables > config file > defaults.
Run `./install.sh --help` for every flag and environment variable. The launcher
`./cliboaid-guard` always reads the configured venv; `CLIBOAID_VENV=/path
./cliboaid-guard` overrides it per run.

### Manual installation

Into an existing activated virtual environment (for example the default
`.venv` or your configured venv) from the repository root:

```bash
pip install -e .
pip install -e "./apps/cliboaid-guard"
# for tests, also install the dev extras:
pip install -e ".[dev]"
pip install -e "./apps/cliboaid-guard[dev]"
```

The base install uses no local-model dependencies. For the local PyTorch
decision backend, additionally install the optional extras and download the
model files manually:

```bash
pip install -e ".[pytorch]"          # or ".[pytorch,quantization]" for int8
python scripts/download_model.py --revision COMMIT_SHA --dest "/path/to/pplx-decider-flash-v1.3"
```

Remote providers from Guard Settings, user-provided `llama.cpp`, and
`--dev-mode` do not need the `pytorch` extra or the downloaded model snapshot.

On Wayland, install `wl-clipboard >= 2.3.0` (e.g. build upstream 2.3.x with
meson/ninja and install it into your PATH) and verify:

```bash
wl-paste --version
```

To install the application-menu entry manually instead, copy
`apps/cliboaid-guard/packaging/cliboaid-guard.desktop` and
`apps/cliboaid-guard/packaging/cliboaid-guard.svg` into
`~/.local/share/applications/` and `~/.local/share/icons/hicolor/scalable/apps/`
respectively (or run `./install.sh --desktop`, which points the menu entry at
the repository launcher).

## Configuration

Application config lives at
`$XDG_CONFIG_HOME/cliboaid-guard/config.toml` (default
`~/.config/cliboaid-guard/config.toml`). Example:
[`examples/config.toml`](examples/config.toml).

Cliboaid's own TOML config is referenced by `[cliboaid] config_path`; leave it
empty to use `$XDG_CONFIG_HOME/cliboaid/cliboaid.toml` if present. Configure the
model paths, optional `[llm]` section, keep-alive, and prompts there — Cliboaid
Guard does not duplicate those settings. Use the Cliboaid config to enable or
disable explanation/redaction; the app reads capabilities through Cliboaid's
public API.

The warning threshold defaults to `0.60` and warns strictly above it. Settings
also expose protection enable/disable, notifications, auto-open warning dialog,
model preload (only when Cliboaid `keep_alive` is enabled), remote-provider
opt-ins, an optional Guard-managed remote AI provider section (provider preset,
API key, LLM model, Decision model, and whether to use it for LLM and/or
detection), and start-at-login. Privacy opt-ins default to off and are never
enabled automatically: you must explicitly check the matching
Settings → Privacy checkbox(es) before saving a remote provider that uses
remote detection and/or remote explanation/redaction. Remote provider base URLs
in Settings must use `https://` for non-loopback hosts; plain `http://` is
accepted only for loopback hosts (`localhost`/loopback IPs) after you
explicitly check the unencrypted-loopback consent box, and that consent is
reset if the URL changes. The GUI stores the optional remote API key in the app
config (written atomically, mode `0600`); the Cliboaid TOML file and its
prompts are not modified by the GUI override.

If the Guard application config is invalid/unreadable (or an explicit
`--config` file is missing), Guard fails closed: protection is disabled, the
clipboard monitor and AI are not started, and the error is shown in Settings (or
a notice when hidden). On the first successful Save, an existing invalid config
file is backed up to a private sibling `.bak` file (`.bak.1`, `.bak.2`, … if
needed) before the new config is written; a backup failure aborts the save.
Missing default app config starts with defaults normally.

## Running

From the repository root:

```bash
./cliboaid-guard                 # launch; opens settings on manual start
./cliboaid-guard --hidden        # background to tray (used by autostart)
./cliboaid-guard --settings      # open settings window
./cliboaid-guard --config /path/to/config.toml
```

The launcher reads the configured venv from `.cliboaid-env.toml` / environment
variables. To use a non-default installer config file for the launcher, pass
`--env-config /path/to/env.toml` or set `CLIBOAID_ENV_CONFIG=/path/to/env.toml`
(this is the installer/environment config; `--config` is the Guard application
config). Alternatively activate that environment (default `.venv`) and use
the installed command directly:

```bash
source .venv/bin/activate
cliboaid-guard
```

Workflow:

1. Copy plain text in any application. Non-text content and password-manager
   hinted offers are ignored. Password content is never read.
2. Detection runs in a background thread through `cliboaid.Detector.score()`.
3. If the score is strictly greater than the threshold, a generic desktop
   notification with **Review** / **Dismiss** actions is shown and the tray icon
   changes; select **Review** (or use the tray menu) to open the warning dialog.
   The original clipboard content is not displayed.
4. In the dialog choose **Dismiss** (leave clipboard unchanged), **Explain**
   (async, user-requested LLM), or **Redact** (async, user-requested LLM).
5. Redaction opens an editable preview. **Replace clipboard with redacted
   version** re-checks the last observed clipboard content against the analyzed
   content (draining queued clipboard events first) and writes the redacted text
   only on confirmation. Wayland replacement and notifications run off the GUI
   thread; X11's Qt clipboard write must run synchronously on the GUI thread.
   Wayland replacement writes are serialized through one background worker with
   latest-request-wins semantics: newer requests supersede queued older ones,
   and a write that is superseded (before or during execution) is reported as
   failed/superseded rather than successful; stopping rejects queued writes and
   cancels the active `wl-copy` when supported. The log records safe lifecycle
   metadata (queued/started/finished/timed out/failed and timing, for example
   `Clipboard replacement via wayland finished in 0.05s (token=3, ok=True)`)
   plus concise error messages, never clipboard content. The background write
   worker is explicitly woken for every queued request, so sequential
   replacements complete reliably. Logs go to stderr and a private rotating
   file at `$XDG_STATE_HOME/cliboaid-guard/guard.log` (default
   `~/.local/state/cliboaid-guard/guard.log`, mode 0600 in a 0700 directory);
   Settings displays the active log file path. A replacement that does not
   report completion within 20 seconds is reported as a dialog error (with the
   failure logged) instead of leaving the preview stuck busy. A failed
   replacement is surfaced as an error and leaves the clipboard unchanged in
   the normal case (see `docs/privacy.md` for the small in-flight overwrite
   window).
6. Pause protection from the tray (15 min, 1 h, or until resumed). Copies made
   while paused are ignored, and resuming does not retroactively analyze old
   content.

### Missing models or invalid configs

In normal mode, if Cliboaid config is missing/invalid or Cliboaid cannot be
imported, the app reports `unavailable` immediately and remains running and
usable. When the config is valid, model loading is lazy: with
`ai.preload = true` (and `keep_alive = true`, and detection not blocked by a
remote opt-in), Guard warms up the decision model at startup and a missing model
or dependency failure marks the app `unavailable`; with preload disabled or
`keep_alive = false`, the status can be `ok` until the first score fails, at
which point it becomes `unavailable` (model load/backend/scoring errors mark it
unavailable; `InputTooLongError` / `too_long` is handled as a too-long notice
and intentionally leaves availability unchanged; this local token limit is
enforced by Cliboaid's PyTorch decision backend, while `llama_cpp` and remote
decision backends rely on their server/provider limits). Explain/redact action
failures are shown in the dialog without changing the availability state. A configured non-loopback
detection endpoint without the Privacy opt-in reports `blocked_remote` instead
and does not preload. In all failure states:

- the tray icon shows an unavailable/blocked state with a clear tooltip;
- one generic notification points to Settings (unless notifications are off,
  in which case the notice falls back to the tray/log);
- Settings shows the error detail and a **Retry / reload Cliboaid** button;
- clipboard content is never analyzed by a simulated substitute.

## Development mode

```bash
./cliboaid-guard --dev-mode
```

`--dev-mode` is explicit and never persisted or enabled automatically. It uses
lightweight, content-independent mock components instead of Cliboaid or any
pattern/word detection, so the complete application workflow can be exercised
quickly without models or heavy AI imports:

- **Production/normal mode uses only Cliboaid AI.** There is no regex, keyword,
  entropy, or pattern-based fallback detection anywhere in normal operation.
- In dev mode, every non-whitespace clipboard text is scored `0.93`; empty and
  whitespace-only text scores `0.0`; no content is scanned or classified.
- Explanation returns a fixed generic development-mode sentence without
  quoting content.
- Redaction immediately returns `[REDACTED]` for non-whitespace content and
  returns whitespace-only content unchanged, without scanning or heavy
  processing.
- The redaction preview warns if a configured real LLM returns unchanged text.

To exercise the non-warning path in dev mode, raise the threshold to 100%
(score `0.93` is not strictly greater than `1.0`), pause protection, or disable
it.

Example manual workflow:

```bash
./cliboaid-guard --dev-mode
# Copy any non-whitespace text
#   -> warning notification / warning dialog (score 93% > 60%)
#   -> Explain shows a generic development-mode explanation
#   -> Redact shows an editable preview with [REDACTED]
#   -> Replace clipboard with redacted version writes the preview via stdin
```

Development mode is prominently marked in the tray tooltip, dialogs, settings,
and log warning. It must never be mistaken for real protection.

## Architecture summary

- `src/cliboaid_guard/clipboard.py` — clipboard events, X11 Qt backend, Wayland
  `wl-paste --watch`/`wl-copy` backend, version checks, `ClipboardService` Qt
  bridge.
- `src/cliboaid_guard/watch_bridge.py` / `watch_protocol.py` — tiny helper run by
  `wl-paste --watch`; classifies sensitive hints/non-text before reading stdin;
  length-prefixed frames over inherited stdout pipe.
- `src/cliboaid_guard/ai.py` — `AiService` owning Cliboaid `Detector`, lazy
  background config load/reload, latest-wins detection worker, separate action
  worker, capabilities, remote-endpoint classification/gating, safe error
  mapping.
- `src/cliboaid_guard/controller.py` — Qt-independent state machine: strict
  threshold, pause/resume, deduplication, stale-result rejection, in-memory-only
  current item, explain/redact requests, clipboard replacement verification.
- `src/cliboaid_guard/ui/` — tray, warning dialog, editable redaction preview,
  settings dialog, D-Bus notifications, programmatic shield icons.
- `src/cliboaid_guard/config.py`, `autostart.py`, `single_instance.py`, `app.py`
  — XDG config/state paths, autostart desktop entry, D-Bus single-instance
  guard, Qt wiring, persistent private logging, and the 20-second clipboard
  replacement watchdog.

Cliboaid Guard is an independent package in this monorepo
(`apps/cliboaid-guard/`) and depends on Cliboaid only through its public Python
API. Cliboaid is not vendored or modified.

## Tests

Install test tools first with `./install.sh --with-tests`, then from the
repository root using the configured venv's Python (default `.venv`; substitute
your configured `bin/python` if different):

```bash
cd apps/cliboaid-guard
../../.venv/bin/python -m pytest
```

Automated tests use the lightweight development mock and injected/fake
boundaries where real inference would be required; they do not require
installed models. Four skipped placeholder tests in
`tests/test_pending_real_models.py` mark the major deferred real-model/desktop
areas; the full checklist (including remote-endpoint and manual
UI/accessibility items without dedicated placeholders yet) is documented in
[`docs/testing.md`](docs/testing.md) and will be executed when models and
`llama.cpp` are installed.

## Deferred for later phases

- Global keyboard shortcuts via `org.freedesktop.portal.GlobalShortcuts`
  (Plasma 6 advertises the portal; other desktops vary). The tray menu currently
  provides pause/resume/review/settings actions.
- Native Windows/macOS clipboard adapters (the UI/controller are portable; only
  X11 and Wayland backends are implemented now).
- GNOME/Mutter Wayland background clipboard monitoring (Mutter does not expose
  data-control).
- LLM-free span redaction if Cliboaid exposes its future `locate-span` API.

## License

Apache-2.0. See [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and
[`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES); the upstream pplx-decider/Qwen
attribution is preserved in the Guard distribution notices.
