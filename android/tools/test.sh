#!/bin/sh
# Tests the app's logic on a computer: planning, Hugging Face parsing, resumable downloads,
# and the real engine program run through an ARM emulator (qemu-user) with a tiny random model.
#   sudo apt-get install openjdk-17-jdk qemu-user-static python3-numpy
# LLAMA_DIR: llama.cpp source (for its gguf-py and tokenizer files), e.g. from tools/build-engine.sh.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LLAMA_DIR=${LLAMA_DIR:-$ROOT/build/engine/llama_cpp_python-0.3.38/vendor/llama.cpp}
OUT="$ROOT/build/test"
mkdir -p "$OUT/classes"
[ -f "$OUT/tiny.gguf" ] || python3 "$ROOT/engine/test/make_tiny_model.py" "$LLAMA_DIR" "$OUT/tiny.gguf"
J="$ROOT/app/src/main/java/app/dofit"
javac -nowarn -d "$OUT/classes" "$J/Json.java" "$J/Gguf.java" "$J/PhoneSpec.java" "$J/Planner.java" "$J/CpuLimit.java" \
    "$J/Hub.java" "$J/Engine.java" "$ROOT/app/src/test/java/app/dofit/Tests.java"
ENGINE=${ENGINE:-$ROOT/app/src/main/jniLibs/arm64-v8a/libdofit_engine_v8.so}
java -cp "$OUT/classes" app.dofit.Tests "$OUT/tiny.gguf" qemu-aarch64-static -cpu max "$ENGINE"
