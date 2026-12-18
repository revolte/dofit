# Dofit for Android

A phone app version of Dofit: it looks at your phone, suggests the chat models that fit its
memory, downloads one, and lets you chat with it on the phone itself through
[llama.cpp](https://github.com/ggml-org/llama.cpp). No Termux, no command line, no account.

## Install

1. Copy `dofit.apk` to the phone (or download it there) and tap it.
2. If Android asks, allow installing apps from that source (Files, Chrome, ...) and tap **Install**.
   Play Protect may warn that the app is unknown; choose **Install anyway**.
3. Open **Dofit**, pick a model marked **Fits well**, tap **Download**, then **Chat**.

The APK is for 64-bit ARM phones (arm64-v8a, nearly every phone since 2017) with Android 7 or newer.

## What the app does

- **Your phone:** RAM, what is free right now, chip, fast and small cores, and which engine
  build the processor can run.
- **Models for this phone:** six small public models (Qwen3 0.6B, Gemma 3 1B, Llama 3.2 1B,
  Qwen3 1.7B, Llama 3.2 3B, Qwen3 4B Instruct), each marked *Fits well*, *Fits*, *Tight* or
  *Too big*, with the memory it needs while chatting and a speed estimate.
- **More models:** search Hugging Face for GGUF models; the app reads each file list and the
  model's header to plan it the same way. You can also open a `.gguf` file already on the phone.
- **Downloads** resume where they stopped (tap *Continue download*).
- **Chat:** replies stream in; *Stop* ends a reply; *New chat* from the menu. Qwen3 models answer
  without thinking by default (faster on a phone); the menu turns thinking on. The speed of each
  reply is shown and remembered, so later estimates use your phone's measured speed.

## How it plans (from Dofit's phone mode)

- A model may use `max(free RAM now, 55% of RAM) - max(1.5 GB, 12% of RAM)`. Android closes
  background apps to make room, so free RAM right now understates what a foreground app gets.
- Memory needed = model file + conversation memory (KV cache, from the model's header) for
  4096 tokens (2048 or 1024 if that doesn't fit) + about 300 MB of working buffers.
- Threads = the fast cores only, at most 6: small cores (Cortex-A53/A55/A510/A520) hold every
  step back. If the phone keeps the app on fewer cores (some Xiaomi phones), the app lifts that
  limit for the engine, or uses one thread per core it may use.
- Speed ≈ memory bandwidth / bytes read per token. Before your first chat the bandwidth is a
  guess from the chip's generation and clock; after it, the measured value.

## How it is built

The engine is `engine/dofit_engine.cpp`, a small chat program on llama.cpp's C API that talks
to the app over stdin/stdout (one event per line). It is compiled as a static ARM64 Linux
program with Zig's C/C++ compiler, in three builds:

| build | for | CPU features |
|---|---|---|
| `v86` | 2022 and later chips (Cortex-A510/A710 and up) | dot product, fp16, i8mm |
| `v82` | 2018 and later (Cortex-A55/A75 and up) | dot product, fp16 |
| `v8`  | any 64-bit ARM phone | none |

They ship as `lib/arm64-v8a/libdofit_engine_*.so` with `extractNativeLibs="true"`, so Android
puts them in the app's native library folder, the one place an app may run a program from.
The app picks the fastest build all cores support (from `/proc/cpuinfo`), and falls back to
the next one if the processor refuses it.

The app is plain Java with views built in code (no AndroidX), so it builds with Debian/Ubuntu
packages and no Android SDK manager:

```sh
tools/build-engine.sh   # llama.cpp (from PyPI's llama-cpp-python source) -> jniLibs, ~10 min
tools/build-apk.sh      # aapt, javac, dx, zipalign, apksigner -> build/dofit.apk (debug-signed)
tools/test.sh           # logic tests + the engine under qemu-user with a tiny random model
```

`build-apk.sh` lists the packages it needs. The sources follow the usual Android layout
(`app/src/main/AndroidManifest.xml`, `java/`, `res/`, `jniLibs/`), so they can also be put into
an Android Studio project.

## Limits

- CPU only. Phone GPUs share the same memory as the CPU, and
  in one published test on a recent phone the GPU generated no faster than the CPU.
- Keep the app open while a model downloads or answers: Android may stop background work.
- Gated models on Hugging Face (that need a sign-in) can't be downloaded from the app.
- The chat format comes from llama.cpp's built-in templates (ChatML/Qwen, Llama 3, Gemma, Phi,
  Mistral and more); a model with an unusual template shows an error instead of answering.
