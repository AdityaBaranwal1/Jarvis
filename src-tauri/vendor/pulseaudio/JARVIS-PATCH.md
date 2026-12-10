# Jarvis patch of pulseaudio 0.3.2

Upstream: crates.io `pulseaudio` 0.3.2 (MIT; the version handy-cpal 0.18.2 and handy-recorder use
on Linux), copied unchanged except for `src/client/reactor.rs`. `.cargo_vcs_info.json`,
`.cargo-ok`, `Cargo.lock`, `.github`, `.vscode` and `testfiles` were left out. Wired in with
`[patch.crates-io]` in `src-tauri/Cargo.toml`.

Why: each client runs a reactor thread that sleeps in `poll` until its socket or its waker
wakes it, and only finds out that every handle has been dropped (its command channel
disconnected) once something wakes it. A stream's teardown sends a command, so a connection
with a stream closes. A connection only used to look things up gets no further message, so its
thread and socket stay until the process exits. CPAL's PulseAudio host makes a fresh
connection per operation, so every device listing, failed open (an output that was unplugged)
and backend start leaked one client. The server eventually refuses new clients.

What changed (every hunk is marked `Jarvis patch`), all in `src/client/reactor.rs`:

- `SharedState`, which every `ReactorHandle` clone shares, holds the reactor's waker and wakes
  it on drop: when the last handle goes.
- `ReactorHandle` declares `shared` last, so each handle drops its command sender first and,
  when the reactor wakes, the channel is already disconnected.
- The reactor ending that way is logged at debug level ("Reactor stopped") instead of as
  "Reactor error: disconnected".

To update: copy the new crates.io version here, re-apply the hunks above (or drop this copy if
upstream closes idle connections itself), and test on Linux: `pactl list clients short` before
and after listing devices and making System Audio / Mixed recordings should not grow.
