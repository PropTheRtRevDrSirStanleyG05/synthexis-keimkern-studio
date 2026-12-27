# Android app + local API

## Local OpenAI-compatible API

Serve the KeimKern core over HTTP for any OpenAI-compatible client:

- GUI: Procedural core tab → "Local API" section → set bind address/optional token → **Start API**.
- Headless: `keimkern-studio --serve [addr] [--checkpoint PATH] [--token TOKEN]`
  (defaults: `127.0.0.1:8765`, no token, checkpoint `keimkern-scaled.ckpt`).

Endpoints:

| Route | Notes |
|---|---|
| `GET /health` | status, checkpoint, learned bytes, state bytes/agent |
| `GET /v1/models` | exactly one model ID: `orion-synthexis` |
| `POST /v1/chat/completions` | OpenAI chat shape; `"stream": true` for SSE chunks ending `data: [DONE]` |
| `POST /v1/completions` | OpenAI completions shape; streaming supported |

Both completion routes accept `orion-synthexis` (or omit `model` to use it);
legacy and pseudo-only model IDs are rejected. Role selection uses the
explicit `"role": "chat"|"code"|"tool"|"text"` field, not model-ID suffixes. Sampling fields honored:
`temperature`, `top_p`, `max_tokens` / `max_completion_tokens`, `stop`,
`seed`. Responses include `usage` plus a `generation` extension object
(`tok_per_sec`, `state_bytes`). Chat sessions can persist a bounded Chimera
recurrence across turns unless `"session_state": false`; generation is
serialized so state updates do not interleave.

Security: the default `127.0.0.1` bind is loopback-only. Explicitly choose a non-loopback bind and set a bearer token before sharing it on a network.
Add `--token` / a GUI token to require `Authorization: Bearer <token>`, or
the default `127.0.0.1` bind is loopback-only. CORS headers and OPTIONS preflight
are included for browser/WebView clients. There is no TLS; do not expose the
normal API directly to the internet. The optional desktop Cloudflare Tunnel
API is a separate unauthenticated listener restricted to the unified executive (Tier 1: Pseudo-AI/calculator/reasoning-core stages, reading/writing the Chimera Memory Layers that are shared across all tiers via the `ChimeraState` bus — Chimera is not a Tier-1-only stage);
see [the API guide](orion-synthexis-api.md#optional-cloudflare-tunnel-api).

For the phone-as-client case, connect the phone to the host's network and use
the computer's LAN IP address in the client URL, for example
`http://192.168.1.20:8765/v1/chat/completions` (replace the address with the
host's actual LAN IP).

Example:

```sh
curl http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"orion-synthexis","messages":[{"role":"user","content":"Hi, I am Stanley from Tacoma. What is my name?"}],"max_tokens":32,"temperature":0}'
```

## Android app (PAUSED 2026-12-12 — too early; API-first, phone as client)

Stanley paused APK work; the API above is the phone path for now (future
Android app as a client to this API). Scaffolding below is preserved.

The v0.3.0 debug APK is prepared locally at
`dist/Synthexis-KeimKern-Studio-0.3.0-android-arm64-debug.apk`. It is debug-
signed, not store-ready, and has not been tested on a device or emulator.

The same egui app builds for Android (eframe `android-native-activity`,
SAF document picker in `src/android_picker.rs`, `SafActivity` Java bridge
in `android/`). Core inference runs on-device CPU; the wgpu GPU path is
desktop-only for now and cleanly absent on Android (no GPU claim on phone).

Build (host needs JDK 17, Android SDK + NDK, `cargo-apk`, and the
`aarch64-linux-android` Rust target):

```sh
export JAVA_HOME=$HOME/jdk17
export ANDROID_HOME=$HOME/Android/Sdk
export ANDROID_NDK_ROOT=$HOME/Android/Sdk/ndk/26.3.11579264
export PATH="$HOME/.cargo/bin:$JAVA_HOME/bin:$PATH"
cargo apk build --lib --target aarch64-linux-android            # debug
cargo apk build --lib --release --target aarch64-linux-android  # release
```

APK lands under `target/aarch64-linux-android/{debug,release}/apk/`.

Install: tap-install of dev/unsigned APKs is blocked on Stanley's Pixel by
developer verification. Use adb instead:

```sh
adb install -r path/to/Synthexis-KeimKern-Studio-0.3.0-android-arm64-debug.apk
```

This is a development build, not Play-store ready (no release signing
identity, no store listing). Checkpoint/library files are imported through
the Android document picker into app-private storage; the chat checkpoint
path field accepts the staged path the picker reports.
