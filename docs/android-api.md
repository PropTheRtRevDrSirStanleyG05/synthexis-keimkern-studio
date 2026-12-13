# Android app + local API

## Local OpenAI-compatible API

Serve the KeimKern core over HTTP for any OpenAI-compatible client:

- GUI: Procedural core tab → "Local API" section → set bind address/token → **Start API**.
- Headless: `seedcore-lab --serve [addr] [--checkpoint PATH] [--token TOKEN]`
  (defaults: `127.0.0.1:8765`, checkpoint `keimkern-scaled.ckpt`).

Endpoints:

| Route | Notes |
|---|---|
| `GET /health` | status, checkpoint, learned bytes, state bytes/agent |
| `GET /v1/models` | `keimkern`, `keimkern-chat`, `keimkern-code`, `keimkern-tool`, `keimkern-text` |
| `POST /v1/chat/completions` | OpenAI chat shape; `"stream": true` for SSE chunks ending `data: [DONE]` |
| `POST /v1/completions` | OpenAI completions shape; streaming supported |

Role selection: model id suffix (`keimkern-code` etc.) or an explicit
`"role": "chat"|"code"|"tool"|"text"` field. Sampling fields honored:
`temperature`, `top_p`, `max_tokens` / `max_completion_tokens`, `stop`,
`seed`. Responses include `usage` plus a `keimkern` extension object
(`tok_per_sec`, `state_bytes`). Each request gets a fresh constant-size
Chimera state; generation is serialized so states never interleave.

Security: localhost bind has no auth by default. LAN bind (`0.0.0.0`, the
phone-as-client case) is refused unless a bearer token is set (`--token` /
GUI field); clients send `Authorization: Bearer <token>`. CORS headers and
OPTIONS preflight are included for browser/WebView clients. There is no TLS;
do not expose this to the internet.

Example:

```sh
curl http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"keimkern-chat","messages":[{"role":"user","content":"Hi, I am Stanley from Tacoma. What is my name?"}],"max_tokens":32,"temperature":0}'
```

## Android app (PAUSED 2026-12-12 — too early; API-first, phone as client)

Stanley paused APK work; the API above is the phone path for now (future
Android app as a client to this API). Scaffolding below is preserved.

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
adb install -r path/to/Synthexis-KeimKern-Studio-0.1.0.apk
```

This is a development build, not Play-store ready (no release signing
identity, no store listing). Checkpoint/library files are imported through
the Android document picker into app-private storage; the chat checkpoint
path field accepts the staged path the picker reports.
