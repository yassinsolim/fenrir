#!/usr/bin/env bash
# Cross-compiles Fenrir for Android ARM64 (NDK r27, API 33) with the
# android-arm64 CMake preset. Extra arguments go to the configure step.
#
#   scripts/build-android.sh
#   ANDROID_NDK=/path/to/ndk/27.1.12297006 scripts/build-android.sh
#   scripts/build-android.sh -DFENRIR_BUILD_TESTS=OFF
set -euo pipefail

cd "$(dirname "$0")/.."

cmake --preset android-arm64 "$@"
cmake --build --preset android-arm64

echo
echo "Android binaries in build-android/:"
for bin in fenrir-run fenrir-bench fenrir-serve test_gguf_tokenizer test_parity; do
    if [[ -f "build-android/$bin" ]]; then
        printf '  %-20s %6d KiB\n' "$bin" "$(($(wc -c < "build-android/$bin") / 1024))"
    fi
done
echo "Deploy with: scripts/deploy-adb.sh -m model.gguf --serve"
