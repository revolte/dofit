#!/bin/sh
# Tests the app's logic on a computer: planning, Hugging Face parsing, resumable downloads,
# and the real engine program run through an ARM emulator (qemu-user) with a tiny random model.
#   sudo apt-get install openjdk-17-jdk qemu-user-static python3-numpy python3-yaml android-sdk-platform-23
# LLAMA_DIR: llama.cpp source (for its gguf-py and tokenizer files), e.g. from tools/build-engine.sh.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LLAMA_DIR=${LLAMA_DIR:-$ROOT/build/engine/llama.cpp-b13712}
OUT="$ROOT/build/test"
mkdir -p "$OUT/classes"
[ -f "$OUT/tiny.gguf" ] || python3 "$ROOT/engine/test/make_tiny_model.py" "$LLAMA_DIR" "$OUT/tiny.gguf"
# the same with Qwen4's tokenizer (Qwen3.5's vocabulary, named "qwen4" as Qwen4 models name it)
[ -f "$OUT/tiny-qwen4.gguf" ] || python3 "$ROOT/engine/test/make_tiny_model.py" "$LLAMA_DIR" "$OUT/tiny-qwen4.gguf" \
    ggml-vocab-qwen35.gguf qwen4
J="$ROOT/app/src/main/java/app/dofit"
javac -nowarn -d "$OUT/classes" "$J/Json.java" "$J/Gguf.java" "$J/PhoneSpec.java" "$J/Planner.java" "$J/CpuLimit.java" \
    "$J/Hub.java" "$J/Engine.java" "$J/Markdown.java" "$ROOT/app/src/test/java/app/dofit/Tests.java"
# the whole app against Android's own API (screens included), when android.jar is installed
#   sudo apt-get install android-sdk-platform-23
ANDROID_JAR=${ANDROID_JAR:-/usr/lib/android-sdk/platforms/android-23/android.jar}
if [ -f "$ANDROID_JAR" ]; then
    mkdir -p "$OUT/app"
    javac -nowarn -source 8 -target 8 -bootclasspath "$ANDROID_JAR" -encoding UTF-8 -d "$OUT/app" \
        $(find "$ROOT/app/src/main/java" -name '*.java')
    echo "ok   the whole app compiles against Android's API"
else
    echo "skip the whole app against Android's API (no $ANDROID_JAR)"
fi
ENGINE=${ENGINE:-$ROOT/app/src/main/jniLibs/arm64-v8a/libdofit_engine_v8.so}
java -Dqwen4="$OUT/tiny-qwen4.gguf" -cp "$OUT/classes" app.dofit.Tests "$OUT/tiny.gguf" qemu-aarch64-static -cpu max "$ENGINE"
