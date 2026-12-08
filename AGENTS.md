# AGENTS.md

This file provides guidance to AI agents working with this repository.

## Development Commands

**Prerequisites:**

- [Rust](https://rustup.rs/) (latest stable)
- [Bun](https://bun.sh/) package manager
- Windows: Visual Studio 2022 Build Tools (C++), CMake on `PATH`, Vulkan SDK (see BUILD.md)

```bash
bun install              # Install dependencies
bun run tauri dev        # Full app with hot reload
bun run tauri build      # Production build
bun run lint             # ESLint (frontend)
bun run check:translations  # Every locale must have every key
bun run format           # Prettier + cargo fmt
cd src-tauri && cargo test  # Rust tests
```

**Model Setup (Required for Development):**

The VAD model (`src-tauri/resources/models/silero-vad-v6.2-F32.gguf`) is already in the repo.

## Architecture Overview

J.A.R.V.I.S. is a desktop voice assistant built with Tauri 2.x (Rust backend + React/TypeScript frontend).
Forked from Handy; rebuilt on Handy v0.10.3 with each Jarvis change as its own commit on top of the
upstream tag (see README → Updating from upstream Handy).

### Backend (Rust - src-tauri/src/)

- `lib.rs` - Main entry point, Tauri setup, manager initialization
- `managers/` - Core business logic:
  - `audio.rs` - Audio recording, device management, capture source (microphone / system audio / mixed)
  - `model.rs` - ASR model downloading and management
  - `transcription.rs` - Speech-to-text pipeline (transcribe-cpp, isolated worker in `engine_supervisor/`)
  - `history.rs` - Transcription history (SQLite)
- `audio_toolkit/` - Low-level audio processing:
  - `audio/` - Device enumeration, resampling
  - `vad/` - Voice Activity Detection (Silero / Earshot)
- `vendor/handy-recorder/` - Vendored capture crate with Jarvis's loopback patch (JARVIS-PATCH.md)
- `remote_stt.rs` - Optional remote OpenAI-compatible transcription with local fallback
- `actions.rs` - ShortcutAction trait, transcription pipeline, LLM post-processing
- `llm_client.rs` - OpenAI-compatible API client (8 providers), connection pre-warm
- `clipboard.rs` - Paste methods including ExternalScript hook
- `commands/` - 60+ Tauri command handlers
- `shortcut/` - Global keyboard shortcuts (handy-keys + tauri-plugin-global-shortcut)
- `settings.rs` - AppSettings (50+ fields, JSON persistence)

### Frontend (React/TypeScript - src/)

- `App.tsx` - Main component with onboarding flow
- `stores/` - Zustand stores (settings, models)
- `components/settings/` - 50+ settings UI components
- `components/Sidebar.tsx` - Navigation with SECTIONS_CONFIG
- `bindings.ts` - Auto-generated Tauri type bindings (specta)
- `overlay/` - Recording overlay window
- `i18n/` - 29 languages with RTL support

### Key Patterns

- **Manager Pattern:** Arc<Mutex<T>> managers initialized at startup
- **Command-Event Architecture:** Frontend → Backend via Tauri commands; Backend → Frontend via events
- **Pipeline:** Audio → VAD → ASR (local, or remote with local fallback) → (optional LLM) → Clipboard/Paste
- **State:** Zustand → Tauri Command → Rust State → tauri-plugin-store

### DO NOT Change

- `handy-keys` / `handy_keys` / `handy-recorder` references — external crates, not our app name
- `blob.handy.computer` URLs and `handy-computer/*` Hugging Face repos — upstream model sources
- The "Handy Portable Mode" marker in `nsis/installer.nsi`
- `LICENSE` — MIT, legally required

### Application Flow

1. App starts, loads settings, initializes managers
2. First-run onboarding downloads a preferred ASR model
3. Global shortcut triggers audio recording (microphone or system audio) with VAD filtering
4. Audio sent to the ASR engine (or the remote server) for transcription
5. Optional LLM post-processing via configured provider
6. Text pasted to active application or sent to external script
