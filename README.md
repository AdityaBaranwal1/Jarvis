# J.A.R.V.I.S.

Personal voice assistant for Windows. Local-first speech-to-text with LLM-powered voice commands.

Forked from [Handy](https://github.com/cjpais/Handy); rebuilt on Handy v0.10.3 on 2026-12-08
(the Jarvis changes sit as separate commits on top of the upstream release tag).

## Features

- Local speech-to-text via Parakeet, Whisper, Canary, Qwen3-ASR, Cohere, Moonshine and more (GGUF models through transcribe.cpp, CPU or Vulkan GPU — AMD and NVIDIA both work)
- Capture source: microphone, the audio playing on this PC (WASAPI loopback; the output's monitor source on PulseAudio/PipeWire), or both: each transcribed on its own and labelled "Me:" / "Them:" — Settings → General → Sound
- Optional remote transcription: an OpenAI-compatible `/audio/transcriptions` server (Settings → Advanced → Transcription), falling back to the local model when it fails
- Push-to-talk or toggle mode with configurable hotkeys
- LLM post-processing (OpenAI, Groq, Anthropic, Cerebras, OpenRouter, or custom provider), with the connection pre-warmed while you speak
- Voice Activity Detection (Silero / Earshot)
- System tray with overlay visualization
- Transcription history (SQLite), transcribing audio files
- 29 interface languages

## Download & Install

Grab the latest Windows installer from the [**Releases**](https://github.com/AdityaBaranwal1/Jarvis/releases) page:

- `J.A.R.V.I.S._x.y.z_x64-setup.exe` — recommended (NSIS installer), or
- `J.A.R.V.I.S._x.y.z_x64_en-US.msi` — MSI alternative

Run the installer and launch **J.A.R.V.I.S.** from the Start menu. Speech-to-text
models download automatically on first use. There is no auto-updater: install a newer
build over the old one.

> **"Windows protected your PC" warning?** The installer is not code-signed, so
> Windows SmartScreen will flag it as from an unknown publisher. This is expected
> for open-source apps. Click **More info → Run anyway** to proceed.

**Requirements:** Windows 10/11 (x64). WebView2 is built into Windows 11; on
Windows 10 the installer will fetch it if missing.

**GPU:** transcription runs on any Vulkan GPU (AMD or NVIDIA) by default. The choice is
Settings → Advanced → Experimental → Hardware Acceleration (shown once experimental features
are on). If you swap graphics cards, leave it on **Auto** (the default): a specific GPU picked
there is remembered by device ID and falls back to automatic selection when that card is gone.

## Build from Source

**Prerequisites:**

- [Rust](https://rustup.rs/) (latest stable)
- [Bun](https://bun.sh/) package manager
- Visual Studio 2022 (or Build Tools) with C++ development tools
- [CMake](https://cmake.org/download/) on `PATH` (`winget install Kitware.CMake`)
- [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) (`winget install KhronosGroup.VulkanSDK`, then open a new terminal so `VULKAN_SDK` is set)

See [BUILD.md](BUILD.md) for details and troubleshooting.

```bash
bun install
bun run tauri dev
```

`bun run tauri build` makes the installers in `src-tauri/target/release/bundle/` (`nsis/*-setup.exe`, `msi/*.msi`).
The first build takes a while (Rust plus the transcribe.cpp/ggml C++ build). Subsequent builds are fast.

## Updating from upstream Handy

`git remote add upstream https://github.com/cjpais/Handy.git`, `git fetch upstream --tags`, then on
a new branch either `git merge vX.Y.Z`, or start from `vX.Y.Z` and cherry-pick the Jarvis commits
(`git log vA.B.C..main`, where vA.B.C is the release Jarvis is on). Jarvis-only changes to keep:

- branding (`J.A.R.V.I.S.`, identifier `com.jarvis.app`, logos)
- no updater (forced off in `settings::update_checks_forced_disabled`) and no Handy code signing
- no donate / source-code buttons in About
- Windows mute while recording by volume attenuation
- the post-processing connection pre-warm (`llm_client::prewarm_connection`)
- the capture source (vendored `handy-recorder` with loopback and mixed-capture patches,
  `src-tauri/vendor/handy-recorder/JARVIS-PATCH.md` — re-vendor it when upstream bumps the crate);
  each Mixed source transcribed on its own and interleaved by time, the speakers' echo cancelled
  out of the microphone first (`src-tauri/src/sources.rs`, `sonora` WebRTC AEC3)
- optional remote transcription (`src-tauri/src/remote_stt.rs`)
- dropped upstream-only files (CI workflows, flake, contributing docs, sponsor images)

## License

MIT — see [LICENSE](LICENSE).
