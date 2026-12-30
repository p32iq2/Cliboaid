# Privacy model

Cliboaid Guard is a clipboard privacy assistant, not a clipboard manager.

## Guarantees

- **No clipboard history or persistence.** Only the current item is kept in
  memory while it is being analyzed or while a warning/redaction workflow is
  active. A non-sensitive result discards the text immediately; dismissing,
  replacing, pausing, disabling, or a new clipboard event clears it.
- **No content in logs.** Application logs contain only lifecycle metadata,
  error categories, safe timing/status messages, and never clipboard text or API
  keys. Cliboaid exceptions are mapped to generic messages. Logs are written to
  stderr and a private rotating file at
  `$XDG_STATE_HOME/cliboaid-guard/guard.log` (default
  `~/.local/state/cliboaid-guard/guard.log`, mode 0600 in a 0700 directory);
  Settings shows the active log path.
- **No content in notifications or tray UI.** Notification summaries/bodies and
  tray tooltips are fixed generic strings. Warning and redaction dialogs never
  display the original clipboard text; only user-requested explanation or the
  editable redacted preview is shown.
- **Password-manager hints are respected.** Clipboard offers carrying
  `x-kde-passwordManagerHint` are skipped. On Wayland with wl-clipboard >= 2.3.0
  the watch helper checks `CLIPBOARD_STATE=sensitive` before reading stdin, so
  the secret never enters the application process. On X11 the hint target is
  checked before calling `mime.text()`, but Qt's synchronous `mimeData()`
  transfer on the GUI thread can materialize the offered selection before Guard
  can inspect it (see Scope and limitations).
  - wl-clipboard 2.3.0 does not export `CLIPBOARD_TYPE`; for ordinary
    non-sensitive `data` events the helper reads a bounded amount of stdin and
    classifies strict UTF-8 text. Non-text bytes may therefore briefly pass
    through that short-lived helper process (never the main app process), and
    content larger than 8 MiB is rejected as oversized without sending bytes.
  - Each Wayland watcher process deterministically treats its first frame as the
    pre-existing selection baseline and discards it without storing its content.
    This avoids wall-clock ambiguity; a compositor that sends no initial
    baseline is outside the target behavior and would lose that first event.
    Each watcher restart establishes a new baseline.
- **No content in argv or app-created temporary files.** Wayland content reaches
  the app and `wl-copy` through pipes/stdin. Watch frames travel over an inherited
  pipe. (`wl-copy` itself briefly buffers stdin in a mode-0600 file under
  `$TMPDIR` and unlinks it after opening; Cliboaid Guard creates no clipboard
  temp files.)
- **No silent simulation.** Development mode is only enabled by the explicit
  `--dev-mode` CLI flag and is clearly marked in the tray, dialogs, and settings.
  Normal mode reports missing/invalid configs as unavailable immediately; with a
  valid config, model loading is lazy, so missing models/dependencies surface
  during preload (when enabled) or on the first score and then mark the app
  unavailable, except `InputTooLongError` (`too_long`), which is surfaced as a
  too-long notice and intentionally does not change availability. Explain/redact
  action failures are reported in the dialog without changing availability
  state. It never substitutes mock detection.
- **Remote provider control.** Local backends (`pytorch`, managed
  `llama_cpp`/`server_binary`, loopback URLs) are used normally. Any non-loopback
  `server_url` configured in Cliboaid (`llama_cpp`, `openai_compatible`, or
  `openrouter_decisions`) is treated as remote: detection is blocked until
  `privacy.allow_remote_detection` is explicitly enabled, and remote
  explanation/redaction require `privacy.allow_remote_actions`. Preloading is
  not performed for blocked remote detection. The optional Guard-managed remote
  provider section in Settings applies an in-memory override to the loaded
  Cliboaid config (the Cliboaid TOML and its prompts are not rewritten), but it
  does **not** enable privacy consent automatically: the corresponding
  Settings → Privacy checkbox(es) default to off and must be explicitly checked
  (and saved) before remote detection and/or remote explanation/redaction are
  allowed. Remote explanation/redaction uses `openai_compatible` Chat
  Completions. Remote detection uses the OpenRouter Decisions API
  (`openrouter_decisions`, `POST /decisions`, typed `noul` question, dedicated
  decision model) when the OpenRouter preset is selected; OpenCode Go/Zen and
  Custom presets use the `openai_compatible` chat-completions Yes/No fallback.
  Remote provider base URLs entered in Settings require `https://` for
  non-loopback hosts; plain `http://` is allowed only for loopback hosts
  (`localhost`/loopback IPs) after explicitly checking the unencrypted-loopback
  consent box, and consent is reset when the URL changes. Remote provider API
  keys are read by the Cliboaid library from `api_key`/`api_key_env` (or from
  Guard's `[remote]` app-config entry when entered in the Settings GUI) and are
  never displayed in notifications, tray tooltips, or logs; the settings dialog
  shows the key as a password field.
- **Explicit, verified replacement only.** Redaction output is always shown in
  an editable preview, with a warning if the result is identical to the
  original. The clipboard is replaced only on user confirmation, after queued
  clipboard events are delivered, and only if the last observed clipboard
  content matches the analyzed content. A copy arriving while the replacement
  write itself is still in flight cannot be cancelled cross-process and may be
  overwritten by that in-flight write. Desktop notification D-Bus calls run
  asynchronously; Wayland replacement writes are serialized through a single
  background worker with latest-request-wins semantics (newer requests supersede
  queued older requests, and superseded writes are reported as failed rather
  than successful; stopping rejects queued writes and cancels active `wl-copy`
  when supported), while X11's Qt clipboard write runs synchronously on the GUI
  thread. X11 ownership and Wayland `wl-copy` failures are surfaced as errors
  instead of false success. A replacement that does not report completion
  within 20 seconds fails with a dialog error and a logged timeout instead of
  leaving the preview stuck busy.
- **Private config storage.** The app config is written atomically with mode
  `0600` in a `0700` directory. It contains settings, paths, and (only if you
  enter one in the Settings remote-provider section) the remote provider API
  key; prefer Cliboaid's `api_key_env` environment-variable option if you do
  not want a key stored on disk.
- **Fail-closed invalid app config.** If the app config is invalid/unreadable or
  an explicit `--config` path is missing, Guard disables protection and does not
  start clipboard monitoring or AI; the error is shown in Settings or a notice.
  Existing invalid config files are preserved; on the first successful Save the
  invalid file is copied to a private sibling `.bak` file (`.bak.1`, `.bak.2`,
  … as needed) before the new config is written, and a backup failure aborts the
  save.

## Scope and limitations

- Clipboard managers such as Klipper or CopyQ manage their own history
  independently. Cliboaid Guard neither reads nor modifies that history, and it
  cannot retract content those tools may already have stored. It coexists by
  using only the system clipboard protocols.
- Password-manager hints depend on the source application setting
  `x-kde-passwordManagerHint` (or the compositor exposing it through
  data-control).
- A local AI model can be delayed by loading/inference; the app never blocks
  clipboard usage or the GUI while waiting for AI work. Model load errors with
  preload disabled are not known until the first score attempt, at which point
  the app becomes unavailable (`InputTooLongError`/`too_long` instead produces a
  too-long notice without changing availability); explain/redact action failures
  are surfaced in the dialog without changing availability state. With
  `keep_alive = false` or remote detection blocked, startup preload is skipped.
- On Wayland the watch helper rejects clipboard content larger than 8 MiB as
  oversized without sending bytes. On X11, memory cannot be bounded inside Qt:
  `QClipboard.mimeData()`/`QMimeData.text()` performs a synchronous X11 selection
  transfer on the GUI thread and materializes the entire offered selection
  before Guard can inspect its size, so the 8 MiB limit only rejects oversized
  content after Qt has already loaded it; a slow or unresponsive selection
  owner can block the GUI during that read, and rapid `dataChanged` signals are
  coalesced into one read per event-loop turn. Text handling avoids an
  additional full UTF-8 encode copy by hashing bounded chunks. Cliboaid's local
  PyTorch decision backend rejects inputs over `decision.max_length` (maximum
  `262144`) with `InputTooLongError`/a generic too-long notice rather than
  silently truncating; `llama_cpp` and remote decision backends rely on their
  server/provider token limits.
- Clipboard content lives in process memory while active and cannot be guaranteed
  to be wiped from Python/Qt internals; retention is minimized to the current
  item only.
- Logs from external libraries (Cliboaid, Qt, drivers) are outside this
  application's control; the app itself never enables debug dumps of clipboard
  text.
