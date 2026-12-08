# CLAUDE.md

This file provides guidance to Claude Code when working with this repository.

## Project

J.A.R.V.I.S. — A personal voice assistant for Windows, forked from Handy. Rebuilt on Handy v0.10.3
(2026-12-08): the branch starts at the upstream tag `v0.10.3` and each Jarvis change is its own commit on
top. `upstream` remote = cjpais/Handy, so updates are `git merge vX.Y.Z` (see README → Updating).
Built with Tauri 2.x (Rust backend + React/TypeScript frontend).
Local-first speech-to-text (GGUF models through transcribe.cpp) with LLM post-processing.

**Goal:** Extend into a Jarvis-like voice command system with app launching,
smart home control (Broadlink, Google Home), and LLM-powered intent routing.

## Development Commands

**Prerequisites:** [Rust](https://rustup.rs/) (latest stable), [Bun](https://bun.sh/), Visual Studio 2022
Build Tools (C++), CMake on `PATH`, and the Vulkan SDK (`VULKAN_SDK` set) — see BUILD.md.

```bash
bun install              # Install frontend dependencies
bun run tauri dev        # Run in development mode (hot-reload)
bun run tauri build      # Build for production (installers in src-tauri/target/release/bundle/)
bun run lint             # ESLint for frontend
bun run check:translations  # Every locale must have every key
bun run format           # Prettier + cargo fmt
cd src-tauri && cargo test  # Rust tests
```

**VAD model** (`src-tauri/resources/models/silero-vad-v6.2-F32.gguf`) is already in the repo.
ASR models (GGUF) download at runtime from Hugging Face (`handy-computer/*` repos, catalog in
`src-tauri/src/catalog/catalog.json`); old-format models from 0.7.x are migrated in the app.

## Architecture Overview

### Backend (src-tauri/src/)

- `lib.rs` — Tauri setup, plugin registration, manager initialization
- `managers/` — Core business logic:
  - `audio.rs` — recording, device management, VAD integration, capture source, mute while recording
  - `model.rs`, `model/` — Model catalog, downloads (Hugging Face, mirror blob.handy.computer), 0.7.x migration
  - `transcription.rs` — ASR via transcribe-cpp, run in a separate worker process (`engine_supervisor/`);
    `transcribe_recording_auto` tries remote transcription first when it is configured
  - `history.rs` — SQLite transcription history
- `audio_toolkit/` — Low-level audio: VAD (Silero / Earshot), chunking, decoding; microphone capture is the
  `handy-recorder` crate, vendored in `vendor/handy-recorder` with loopback and mixed-capture patches (capture source)
- `remote_stt.rs` — Jarvis: OpenAI-compatible `/audio/transcriptions` client with local fallback
- `actions.rs` — ShortcutAction trait, TranscribeAction, post-processing pipeline
- `llm_client.rs` — OpenAI-compatible API client (8 providers), connection pre-warm
- `clipboard.rs` — Paste methods including ExternalScript hook
- `settings.rs` — AppSettings struct (50+ fields), JSON persistence
- `shortcut/` — Dual keyboard backends (Tauri global-shortcut + handy-keys)
- `commands/` — 60+ Tauri command handlers

### Frontend (src/)

- `App.tsx` — Main component, onboarding, event listeners
- `stores/settingsStore.ts` — Zustand store (all settings state)
- `stores/modelStore.ts` — Zustand store (model management)
- `components/settings/` — 50+ settings components
- `components/Sidebar.tsx` — Navigation (SECTIONS_CONFIG)
- `bindings.ts` — Auto-generated Tauri type bindings (specta)
- `overlay/` — Recording overlay window
- `i18n/` — 29 languages, RTL support

### Key Patterns

- **Manager Pattern:** Arc<Mutex<T>> managers for Audio, Model, Transcription, History
- **Command-Event:** Frontend → Backend via Tauri commands; Backend → Frontend via events
- **Pipeline:** Hotkey → Record → VAD → ASR (local or remote) → (optional LLM) → Paste/ExternalScript
- **State:** Zustand → Tauri Command → Rust State → tauri-plugin-store JSON

## Jarvis-only changes (keep when updating from upstream)

Branding, no updater (`settings::update_checks_forced_disabled`, `JARVIS_UPDATER_REMOVED`), no Handy code
signing, no donate/source buttons, Windows mute by volume attenuation, post-processing pre-warm, capture
source (`vendor/handy-recorder/JARVIS-PATCH.md`), remote transcription. Each is one commit on top of the
upstream tag; search for `Jarvis` comments in the code.

## DO NOT Change

- `handy-keys` / `handy_keys` / `handy-recorder` references — external crates, NOT our app name
- `blob.handy.computer` / `handy-computer/*` Hugging Face repos — upstream model sources, still needed
- The "Handy Portable Mode" marker in `nsis/installer.nsi` — portable installs depend on it
- `LICENSE` — MIT, legally required to retain

## Hardware Target

- Windows 11, Ryzen 9 7900X, 32GB DDR5; GPU RTX 4070 Ti or RX 6700 XT (swapped at times)
- ASR on CPU or the Vulkan GPU backend (transcribe-cpp; works on AMD and NVIDIA; Windows x64 builds need
  the Vulkan SDK). Keep Hardware Acceleration on Auto so a GPU swap needs no settings change.
- Target: under 1GB total RAM usage

## Code Style

- Rust: `cargo fmt`, explicit error handling, Arc<Mutex<T>> for shared state
- TypeScript: Strict mode, functional components, Tailwind CSS, `@/` path alias
- i18n: All user-facing strings via i18next (ESLint enforced)
- Conventional commits: `feat:`, `fix:`, `docs:`, `refactor:`, `chore:`

## CLI Parameters

| Flag                     | Description                                          |
| ------------------------ | ---------------------------------------------------- |
| `--toggle-transcription` | Toggle recording on/off on running instance          |
| `--toggle-post-process`  | Toggle recording with post-processing                |
| `--cancel`               | Cancel current operation                             |
| `--start-hidden`         | Launch without showing main window                   |
| `--no-tray`              | Launch without system tray icon                      |
| `--debug`                | Enable debug mode with Trace logging                 |
| `-f, --transcribe-file`  | Transcribe a 16 kHz mono WAV headlessly and exit     |
| `--model <id>`           | Model for `--transcribe-file` (default: selected)    |
| `--list-models`          | List installed/available model ids and exit          |
| `--list-devices`         | List transcribe-cpp compute devices (CPU/GPUs), exit |
| `--device-index <N>`     | Force a compute device for `--transcribe-file`       |
| `--repeat <N>`, `--json` | Benchmark runs / JSON output for `--transcribe-file` |

## Debug Mode

`Ctrl+Shift+D` to toggle debug panel in the UI.
