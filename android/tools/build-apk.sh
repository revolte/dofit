#!/bin/sh
# Builds build/dofit.apk (debug-signed) from app/src/main without Gradle or the Android SDK
# manager, using Ubuntu/Debian packages:
#   sudo apt-get install openjdk-17-jdk android-sdk-platform-23 aapt dalvik-exchange zipalign apksigner zip
# The engine programs must already be in app/src/main/jniLibs/arm64-v8a (tools/build-engine.sh).
# The app is plain Java (no lambdas) so the old dx dexer in those packages can convert it.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC="$ROOT/app/src/main"
OUT="$ROOT/build/apk"
ANDROID_JAR=${ANDROID_JAR:-/usr/lib/android-sdk/platforms/android-23/android.jar}
KEYSTORE=${KEYSTORE:-$ROOT/build/debug.keystore}

for so in v8 v82 v86; do
    [ -f "$SRC/jniLibs/arm64-v8a/libdofit_engine_$so.so" ] || { echo "missing engine $so: run tools/build-engine.sh"; exit 1; }
done
rm -rf "$OUT"
mkdir -p "$OUT/gen" "$OUT/classes" "$OUT/pkg/lib/arm64-v8a"

# resources and manifest
aapt package -f -M "$SRC/AndroidManifest.xml" -S "$SRC/res" -I "$ANDROID_JAR" \
    -J "$OUT/gen" -F "$OUT/base.apk"

# Java -> classes -> classes.dex
javac -nowarn -source 8 -target 8 -bootclasspath "$ANDROID_JAR" -encoding UTF-8 \
    -d "$OUT/classes" $(find "$SRC/java" "$OUT/gen" -name '*.java')
dalvik-exchange --dex --output="$OUT/pkg/classes.dex" "$OUT/classes"

# add the dex and the engine programs
cp "$SRC"/jniLibs/arm64-v8a/*.so "$OUT/pkg/lib/arm64-v8a/"
cp "$OUT/base.apk" "$OUT/unaligned.apk"
(cd "$OUT/pkg" && zip -q -r "$OUT/unaligned.apk" classes.dex lib)

zipalign -f -p 4 "$OUT/unaligned.apk" "$OUT/aligned.apk"

if [ ! -f "$KEYSTORE" ]; then
    mkdir -p "$(dirname "$KEYSTORE")"
    keytool -genkeypair -keystore "$KEYSTORE" -storepass android -keypass android \
        -alias androiddebugkey -keyalg RSA -keysize 2048 -validity 10000 \
        -dname "CN=Android Debug,O=Android,C=US" >/dev/null 2>&1
fi
apksigner sign --ks "$KEYSTORE" --ks-pass pass:android --key-pass pass:android \
    --out "$ROOT/build/dofit.apk" "$OUT/aligned.apk"
apksigner verify --print-certs "$ROOT/build/dofit.apk" | head -2
ls -l "$ROOT/build/dofit.apk"
