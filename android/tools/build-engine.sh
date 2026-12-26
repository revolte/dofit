#!/bin/sh
# Builds the llama.cpp chat engine (engine/dofit_engine.cpp) for 64-bit ARM phones as static
# programs, in three builds for different processor generations, into
# app/src/main/jniLibs/arm64-v8a/libdofit_engine_{v8,v82,v86}.so.
#
# Needs: python3 with pip, and internet access to PyPI and GitHub. No Android NDK: Zig's C/C++ compiler
# (pip package "ziglang") builds static Linux programs that run on Android.
# llama.cpp's source is a release from github.com/ggml-org/llama.cpp, checked against SHA256.
# (Up to app 0.1.6 it came from PyPI's llama-cpp-python 0.3.38, whose llama.cpp could not read
# newer models such as Qwen4.)
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$ROOT/app/src/main/jniLibs/arm64-v8a}
WORK=${WORK:-$ROOT/build/engine}
LLAMA_TAG=${LLAMA_TAG:-v1.2.0}
SHA256=${SHA256:-37b7738ab4410424bc0534720c39b9cfd0157f2ee99f971b2428f512c386f895}
mkdir -p "$WORK"

python3 -m pip install --quiet ziglang cmake ninja
ZIG=$(python3 -c "import ziglang, os; print(os.path.join(os.path.dirname(ziglang.__file__), 'zig'))")
export ZIG

SRC="$WORK/llama.cpp-${LLAMA_TAG#v}"
if [ ! -f "$SRC/CMakeLists.txt" ]; then
    mkdir -p "$WORK/dl"
    TGZ="$WORK/dl/llama.cpp-$LLAMA_TAG.tar.gz"
    python3 -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" \
        "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/$LLAMA_TAG" "$TGZ"
    echo "$SHA256  $TGZ" | sha256sum -c -
    tar -xzf "$TGZ" -C "$WORK"
fi

# Patch ggml's thread barrier: it only spins. When Android packs the threads onto fewer cores
# (hot phone, paused cores), a waiting thread spins on the core the late thread needs, and a
# reply crawls at 0.1 tok/s for minutes (seen on a Galaxy S24 Ultra). After a few thousand
# spins the waiting thread now gives its core away. Termux's llama.cpp avoids this with OpenMP.
python3 - "$SRC/ggml/src/ggml-cpu/ggml-cpu.c" <<'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
mark = "dofit: yield in the barrier"
if mark not in s:
    old = """    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        ggml_thread_cpu_relax();
    }
"""
    new = """    // %s
    for (int spins = 0; atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed; spins++) {
        if (spins < 4096) {
            ggml_thread_cpu_relax();
        } else {
            sched_yield();
        }
    }
""" % mark
    if s.count(old) != 1:
        sys.exit("build-engine.sh: ggml's barrier code changed, update the patch")
    open(p, "w").write(s.replace(old, new))
    print("patched ggml barrier")
EOF


mkdir -p "$OUT"
build() {
    name=$1
    ZIG_MCPU=$2
    export ZIG_MCPU
    cmake -S "$ROOT/engine" -B "$WORK/build-$name" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_TOOLCHAIN_FILE="$ROOT/engine/zig/toolchain.cmake" \
        -DLLAMA_DIR="$SRC" >/dev/null
    ninja -j "${JOBS:-6}" -C "$WORK/build-$name" dofit_engine   # JOBS: an unlimited build once ran a PC out of memory
    cp "$WORK/build-$name/dofit_engine" "$OUT/libdofit_engine_$name.so"
    echo "built $OUT/libdofit_engine_$name.so"
}
# VARIANTS="v8" builds only the basic one (the tests use it; about 3 minutes each)
VARIANTS=${VARIANTS:-"v8 v82 v86"}
for v in $VARIANTS; do
    case $v in
        v8)  build v8  generic ;;                                  # any 64-bit ARM phone
        v82) build v82 generic+v8_2a+dotprod+fullfp16 ;;           # Cortex-A55/A75 and later (2018 on)
        v86) build v86 generic+v8_6a+dotprod+fullfp16+i8mm ;;      # Cortex-A510/A710 and later (2022 on)
        *)   echo "unknown variant $v (v8, v82 or v86)"; exit 1 ;;
    esac
done
