# Privacy model

Cliboaid Guard is a clipboard privacy assistant, not a clipboard manager.

## Guarantees

- **No clipboard history or persistence.** Only the current item is kept in
  memory while it is being analyzed or while a warning/redaction workflow is
  active. A non-sensitive result discards the text immediately; dismissing,
  replacing, pausing, disabling, or a new clipboard event clears it.
- **No content in logs.** Application logs contain only lifecycle metadata,
  error categories, and safe messages. Cliboaid exceptions are mapped to generic
  messages; clipboard text is never logged.
- **No content in notifications or tray UI.** Notification summaries/bodies and
  tray tooltips are fixed generic strings. Warning and redaction dialogs never
  display the original clipboard text; only user-requested explanation or the
  editable redacted preview is shown.
- **Password-manager hints are respected.** Clipboard offers carrying
  `x-kde-passwordManagerHint` are skipped. On Wayland with wl-clipboard >= 2.3.0
  the watch helper checks `CLIPBOARD_STATE=sensitive` before reading stdin, so
  the secret never enters the application process. On X11 the hint target is
  checked before reading text.
  - wl-clipboard 2.3.0 does not export `CLIPBOARD_TYPE`; for ordinary
    non-sensitive `data` events the helper reads a bounded amount of stdin and
    classifies strict UTF-8 text. Non-text bytes may therefore briefly pass
    through that short-lived helper process (never the main app process), and
    content larger than 8 MiB is rejected as oversized without sending bytes.
- **No content in argv or app-created temporary files.** Wayland content reaches
  the app and `wl-copy` through pipes/stdin. Watch frames travel over an inherited
  pipe. (`wl-copy` itself briefly buffers stdin in a mode-0600 file under
  `$TMPDIR` and unlinks it after opening; Cliboaid Guard creates no clipboard
  temp files.)
- **No silent simulation.** Development mode is only enabled by the explicit
  `--dev-mode` CLI flag and is clearly marked in the tray, dialogs, and settings.
  Normal mode reports missing models/invalid configs as unavailable and never
  substitutes mock detection.
- **Remote provider control.** Local backends (`pytorch`, managed
  `llama_cpp`/`server_binary`, loopback URLs) are used normally. Any non-loopback
  `server_url` configured in Cliboaid (`llama_cpp` or `openai_compatible`) is
  treated as remote: detection is blocked until `privacy.allow_remote_detection`
  is explicitly enabled, and remote explanation/redaction require
  `privacy.allow_remote_actions`. Preloading is not performed for blocked remote
  detection. The optional Guard-managed remote provider section in Settings
  applies an in-memory override to the loaded Cliboaid config (the Cliboaid TOML
  and its prompts are not rewritten) and enables the matching privacy opt-in(s)
  when saved: `openai_compatible` Chat Completions for explanation/redaction,
  and the OpenRouter Decisions API (`openrouter_decisions`, `POST /decisions`,
  typed `noul` question, dedicated decision model) for remote detection. Remote provider API keys are read by
  the Cliboaid library from `api_key`/`api_key_env` (or from Guard's `[remote]`
  app-config entry when entered in the Settings GUI) and are never displayed in
  notifications, tray tooltips, or logs; the settings dialog shows the key as a
  password field.
- **Explicit, verified replacement only.** Redaction output is always shown in
  an editable preview, with a warning if the result is identical to the
  original. The clipboard is replaced only on user confirmation, after queued
  clipboard events are delivered, and only if the last observed clipboard
  content matches the analyzed content. A copy arriving while the replacement
  write itself is still in flight cannot be cancelled cross-process and may be
  overwritten by that in-flight write. Desktop notification D-Bus calls run
  asynchronously; Wayland replacement runs in a worker thread, while X11's Qt
  clipboard write runs synchronously on the GUI thread. X11 ownership and
  Wayland `wl-copy` failures are surfaced as errors instead of false success.
- **Private config storage.** The app config is written atomically with mode
  `0600` in a `0700` directory. It contains settings, paths, and (only if you
  enter one in the Settings remote-provider section) the remote provider API
  key; prefer Cliboaid's `api_key_env` environment-variable option if you do
  not want a key stored on disk.

## Scope and limitations

- Clipboard managers such as Klipper or CopyQ manage their own history
  independently. Cliboaid Guard neither reads nor modifies that history, and it
  cannot retract content those tools may already have stored. It coexists by
  using only the system clipboard protocols.
- Password-manager hints depend on the source application setting
  `x-kde-passwordManagerHint` (or the compositor exposing it through
  data-control).
- A local AI model can be delayed by loading/inference; the app never blocks
  clipboard usage or the GUI while waiting for AI work.
- Clipboard content larger than 8 MiB is rejected as too long with a generic
  notice instead of being loaded unbounded.
- Clipboard content lives in process memory while active and cannot be guaranteed
  to be wiped from Python/Qt internals; retention is minimized to the current
  item only.
- Logs from external libraries (Cliboaid, Qt, drivers) are outside this
  application's control; the app itself never enables debug dumps of clipboard
  text.
