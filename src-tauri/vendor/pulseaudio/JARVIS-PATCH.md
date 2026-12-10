# Jarvis patch of pulseaudio 0.3.2

Upstream: crates.io `pulseaudio` 0.3.2 (MIT; the version handy-cpal 0.18.2 and handy-recorder use
on Linux), copied unchanged except for `src/client/reactor.rs`. `.cargo_vcs_info.json`,
`.cargo-ok`, `Cargo.lock`, `.github`, `.vscode` and `testfiles` were left out. Wired in with
`[patch.crates-io]` in `src-tauri/Cargo.toml`.

Why: each client runs a reactor thread that sleeps in `poll` until its socket or its waker
wakes it, and only finds out that every handle has been dropped (its command channel
disconnected) once something wakes it. By the code, a connection that gets no further message
after its last handle drops keeps its thread and socket until the process exits; CPAL's
PulseAudio host makes a fresh connection per operation. On the Linux QA machine (PipeWire
1.0.5) device listings and failed opens did not in fact leak, even unpatched; what leaked there,
one client per System Audio / Mixed recording, was handy-recorder's second connection for a
loopback's monitor source (fixed in handy-recorder). And every connection that did close ended
in `Reactor error: Client disconnected` at error level: 29 of 29 in one QA run.

What changed (every hunk is marked `Jarvis patch`), all in `src/client/reactor.rs`:

- `SharedState`, which every `ReactorHandle` clone shares, holds the reactor's waker and wakes
  it on drop: when the last handle goes.
- `ReactorHandle` declares `shared` last, so each handle drops its command sender first and,
  when the reactor wakes, the channel is already disconnected.
- The reactor ending that way is logged at debug level ("Reactor stopped: the client was
  dropped") instead of as "Reactor error". On the QA machine: 227 of 230 connections ended
  that way; the other 3 were source watches whose socket handy-recorder shut down under a
  lookup in flight, which it now waits for (`SourceWatch`'s drop).

To update: copy the new crates.io version here, re-apply the hunks above (or drop this copy if
upstream closes idle connections itself), and test on Linux: `pactl list clients short` before
and after listing devices and making System Audio / Mixed recordings should not grow.
