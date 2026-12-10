# Jarvis patch of handy-recorder 0.1.2

Upstream: crates.io `handy-recorder` 0.1.2 (the version Handy v0.10.3 uses), copied unchanged
except for the files below (`.cargo_vcs_info.json`, `.cargo-ok` and `Cargo.lock` left out).
Wired in with `[patch.crates-io]` in `src-tauri/Cargo.toml`.

Why: Jarvis's Capture Source setting records what an output device plays (System Audio), or
the microphone and that together (Mixed). Handy 0.7.x recorded through its own `recorder.rs`,
which Jarvis extended with loopback; Handy 0.10 moved recording into this crate, which only
opens input devices.

What changed (every hunk is marked `Jarvis patch`):

- `src/lib.rs`: `LOOPBACK_PREFIX` (`"loopback:<output name>"`), `MIXED_PREFIX` +
  `mixed_device_id(mic, output)` (`"mixed:<mic id>\x1f<output name>"`) and
  `split_mixed_spec`; `mixed_system_failures()`; exports `list_loopback_devices`.
- `src/device.rs`: `list_loopback_devices()` — the output device names, from the recorder's
  own backend (`CpalBackend::output_device_names`), so a name the app offers is one
  `open_loopback` / `monitor_source_id` resolve (on Linux the app's feedback-sound host is
  ALSA, whose names differ from PulseAudio's).
- `src/backend/cpal/mod.rs`:
  - `open_device` routes a mixed ID to `mixed::open` (opening the microphone and the loopback
    through `open_device` itself; if the loopback can't be opened it opens a Mixed device with
    a silent system channel and counts a system failure), and a loopback ID to `open_loopback`, or on
    PulseAudio/PipeWire to the output's monitor source (`monitor_source_id`: `<sink>.monitor`,
    else the "Monitor of <sink>" source). Other hosts off Windows and macOS (ALSA, JACK) get
    `DeviceNotAvailable`: an input stream on an output device there opens its capture side,
    i.e. a microphone, not what it plays.
  - The input-opening tail of `open_device` is the free function `open_input(host, id,
    resolve_started)`, and the monitor source opens through it on the PulseAudio connection
    that looked it up. Opening it through `open_device` again made a second connection and
    left the first behind for good: the `pulseaudio` crate's reactor thread only notices its
    last handle is gone when a server message wakes it, and a connection used only for
    lookups gets none (one leaked client per System or Mixed recording).
  - `open_loopback` opens an output device at its default output format. CPAL builds an input
    stream on an output device as a WASAPI loopback stream (`AUDCLNT_STREAMFLAGS_LOOPBACK`).
    The default output resolves to its concrete endpoint (cpal's virtual default is
    invalidated when the user switches outputs). The sample-format mapping moved into
    `map_sample_format` so both paths share it.
  - `CpalOpenDevice::loopback` / `CpalStream::_keepalive`: on Windows a loopback device also
    gets a silent render stream (`silent_output_on`, split out of the macOS headset code's
    `silent_output`). WASAPI loopback delivers no packets while nothing plays, which the
    watchdog (5 s stall / 10 s no audio) would take for a dead device; rendering silence keeps
    packets of silence coming. Loopback streams go through 0.1.2's
    `wasapi::build_with_headroom` like microphones (500 ms buffer, default-buffer fallback).
- `src/backend/cpal/mixed.rs` (new): the Mixed device, two channels: 0 = microphone,
  1 = system audio, both at unity gain (the app transcribes each separately;
  `Channels::MixToMono` averages them). The microphone is the clock: each microphone callback
  emits its own span, each frame paired with the system audio that arrived (silence if none),
  both upsampled (linear) to the higher of the two rates. System audio crosses threads through
  an `rtrb` queue; what is queued beyond the
  current microphone block's own span is lag, trimmed back to 40 ms when it exceeds 150 ms
  (clock drift, late start), and the queue is re-primed to 40 ms after running dry. A system
  audio stream that fails to start, or fails later, leaves the recording running on the
  microphone and a silent system channel (`NoStream` stands in for one that never started,
  or was never opened): its error callback only
  sets atomics (failed flag, xrun count, and the process-wide `mixed_system_failures` counter
  the app watches to rebuild the recorder before its next recording), reported from the
  watchdog thread; the microphone owns the engine's error callback. Once failed, the system
  stream's audio is dropped on both sides even if it keeps arriving: PulseAudio moves a removed
  source's streams to another source, often the microphone, which would otherwise come back
  as a second copy of it. No allocation, locks or
  logging in any audio-thread callback. Unit tests at the bottom of the file.
- `src/backend/cpal/pulse.rs`: `LOOKUP_INTERVAL` 100 ms (was 1 s). The server moves a removed
  source's stream at once, often onto the microphone; until the watch notices, that copy of
  the microphone is recorded as a Mixed recording's system audio. Dropping a `SourceWatch`
  stops its thread and waits up to `STOP_WAIT` (250 ms) for a lookup in flight to come back
  before shutting the socket down (a hung server), instead of shutting it down at once: that
  cut the connection under the lookup and logged a `Reactor error` (3 recordings in 56).

Known limits / next steps:

- Endpoint loopback also records Jarvis's own start chime. Windows process loopback
  (`AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK`, excluding our PID; `wasapi` crate, MIT,
  build >= 20348) would exclude it, deliver silence natively and follow default-device and
  Bluetooth hands-free switches.
- No echo cancellation in the recorder: with speakers (not headphones) the microphone also
  hears the system audio. The app cancels it after the recording, per source
  (`src-tauri/src/sources.rs`, `sonora`: BSD-3, pure-Rust WebRTC AEC3, the system channel as
  reference); live (VAD-gated, streaming) Mixed capture would need it here.
- Mixed averages the microphone's channels (the channel selection doesn't apply).
- If the Windows keep-alive render stream can't be started (logged as a warning), a System
  recording made while nothing plays can still hit the watchdog; Mixed is unaffected (the
  microphone drives it).
- cpal 0.19 drops implicit loopback from `build_input_stream`; move `open_loopback` to its
  explicit loopback API when handy-cpal updates.
- Other connections used only for lookups (device lists, an open that fails because the output
  was unplugged, the backend's start) could by the code be left behind the same way, though on
  the QA machine (PipeWire 1.0.5) they were not. The vendored `pulseaudio` crate
  (`src-tauri/vendor/pulseaudio`, see its JARVIS-PATCH.md) closes a connection once its last
  handle drops, and logs that at debug level rather than as an error.
- A removed source's stream is still moved before the watch notices: about 100 ms plus a
  lookup round trip plus up to the watchdog's 50 ms tick of the wrong source, longer on a busy
  server. `PA_STREAM_DONT_MOVE` would stop the move itself, but needs handy-cpal patched.

To update: copy the new crates.io version here (e.g. from
`~/.cargo/registry/src/*/handy-recorder-X.Y.Z`), re-apply the hunks above (the diff between
this directory and the pristine crate) and `mixed.rs`, bump the version in this file, and run
`cargo test -p handy-recorder` from `src-tauri`.
