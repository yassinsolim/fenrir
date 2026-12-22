#!/usr/bin/env bash
# Installs Fenrir inside Termux on the device itself: builds it natively with
# Termux's clang, or installs binaries built elsewhere by
# scripts/build-android.sh, and puts fenrir-run, fenrir-bench and
# fenrir-serve on $PREFIX/bin.
#
#   scripts/install-termux.sh                              # pkg install clang cmake ninja, build, install
#   scripts/install-termux.sh --binary-dir ~/fenrir-bin    # install prebuilt Android binaries
#
# Options:
#   --binary-dir DIR   install prebuilt fenrir-run, fenrir-bench, fenrir-serve from DIR instead of building
#   --prefix DIR       install prefix (default: $PREFIX, the Termux prefix)
#   --build-dir DIR    native build directory (default: build-termux in the source tree)
#   --jobs N           parallel build jobs (default: number of CPUs)
#   --no-deps          do not run `pkg install`
#   -h, --help         show this help
#
# The commands on $PREFIX/bin are small wrappers that put /vendor/lib64 on
# LD_LIBRARY_PATH so the Adreno OpenCL driver can load its own libraries; the
# binaries themselves live in $PREFIX/libexec/fenrir.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BINARIES=(fenrir-run fenrir-bench fenrir-serve)
BINARY_DIR=""
INSTALL_PREFIX="${PREFIX:-}"
BUILD_DIR="$ROOT/build-termux"
JOBS=""
INSTALL_DEPS=1

usage() { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; }
say() { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --binary-dir) [[ $# -ge 2 ]] || die "--binary-dir needs a directory"; BINARY_DIR="$2"; shift 2 ;;
        --prefix) [[ $# -ge 2 ]] || die "--prefix needs a directory"; INSTALL_PREFIX="$2"; shift 2 ;;
        --build-dir) [[ $# -ge 2 ]] || die "--build-dir needs a directory"; BUILD_DIR="$2"; shift 2 ;;
        --jobs) [[ $# -ge 2 ]] || die "--jobs needs a number"; JOBS="$2"; shift 2 ;;
        --no-deps) INSTALL_DEPS=0; shift ;;
        -h | --help) usage; exit 0 ;;
        *) die "unknown option: $1 (see --help)" ;;
    esac
done

[[ -n "$INSTALL_PREFIX" ]] || die "\$PREFIX is not set; run this inside Termux or pass --prefix DIR"
[[ -d "$INSTALL_PREFIX" ]] || die "install prefix $INSTALL_PREFIX does not exist"
case "$(uname -m)" in
    aarch64 | arm64) ;;
    *) warn "this is $(uname -m), not aarch64; Fenrir targets ARM64 Android devices" ;;
esac

LIBEXEC="$INSTALL_PREFIX/libexec/fenrir"
BIN="$INSTALL_PREFIX/bin"

pkg_install() {
    if [[ $INSTALL_DEPS -eq 0 ]]; then return 0; fi
    if ! command -v pkg >/dev/null 2>&1; then
        warn "pkg not found (not Termux?); make sure these are installed: $*"
        return 0
    fi
    say "pkg install $*"
    pkg install -y "$@"
}

# Termux ships libc++ only as a shared library, while the Android build links
# it statically (-static-libstdc++). Returns linker flags that make that work.
static_libcxx_flags() {
    local probe_dir="$BUILD_DIR/probe"
    mkdir -p "$probe_dir"
    printf '#include <string>\nint main() { return static_cast<int>(std::string("ok").size()) - 2; }\n' \
        > "$probe_dir/probe.cpp"
    try_link() { clang++ -static-libstdc++ "$@" "$probe_dir/probe.cpp" -o "$probe_dir/probe" >/dev/null 2>&1; }
    if try_link; then
        return 0
    fi
    # ndk-multilib carries the NDK's static libc++; point -lc++ at it.
    local lib
    lib="$(find "$INSTALL_PREFIX" -maxdepth 4 -name libc++_static.a -path '*aarch64*' 2>/dev/null | head -n 1)"
    if [[ -z "$lib" ]]; then
        pkg_install ndk-multilib >&2 || true
        lib="$(find "$INSTALL_PREFIX" -maxdepth 4 -name libc++_static.a -path '*aarch64*' 2>/dev/null | head -n 1)"
    fi
    if [[ -n "$lib" && -f "$(dirname "$lib")/libc++abi.a" ]]; then
        local shim="$BUILD_DIR/libcxx-static"
        mkdir -p "$shim"
        printf 'INPUT(%s %s)\n' "$lib" "$(dirname "$lib")/libc++abi.a" > "$shim/libc++.a"
        if try_link "-L$shim"; then
            printf '%s' "-L$shim"
            return 0
        fi
    fi
    warn "no static libc++ found; if linking fails, run: pkg install ndk-multilib" >&2
}

build_native() {
    pkg_install clang cmake ninja
    for tool in clang++ cmake ninja; do
        command -v "$tool" >/dev/null 2>&1 || die "$tool not found (pkg install clang cmake ninja)"
    done
    mkdir -p "$BUILD_DIR"

    local march="armv8.2-a+dotprod+fp16"
    if [[ -r /proc/cpuinfo ]] && ! grep -qw asimddp /proc/cpuinfo; then
        warn "this CPU has no dot-product instructions; building for plain armv8-a"
        march="armv8-a"
    fi
    local ldflags
    ldflags="$(static_libcxx_flags)"

    say "configuring in $BUILD_DIR"
    cmake -S "$ROOT" -B "$BUILD_DIR" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DFENRIR_BUILD_TESTS=OFF \
        -DCMAKE_CXX_COMPILER=clang++ \
        -DCMAKE_CXX_FLAGS="-march=$march" \
        -DCMAKE_EXE_LINKER_FLAGS="$ldflags"
    say "building ${BINARIES[*]}"
    cmake --build "$BUILD_DIR" --target "${BINARIES[@]}" -j "${JOBS:-$(nproc 2>/dev/null || echo 4)}"
    BINARY_DIR="$BUILD_DIR"
}

if [[ -n "$BINARY_DIR" ]]; then
    [[ -d "$BINARY_DIR" ]] || die "binary directory $BINARY_DIR does not exist"
    say "installing prebuilt binaries from $BINARY_DIR"
else
    build_native
fi

for bin in "${BINARIES[@]}"; do
    [[ -f "$BINARY_DIR/$bin" ]] || die "$BINARY_DIR/$bin is missing"
done

say "installing into $INSTALL_PREFIX"
mkdir -p "$LIBEXEC" "$BIN"
SHELL_PATH="$INSTALL_PREFIX/bin/sh"
[[ -x "$SHELL_PATH" ]] || SHELL_PATH="/bin/sh"
for bin in "${BINARIES[@]}"; do
    # Copying (rather than running in place) also makes binaries pushed to
    # shared storage executable: /sdcard is mounted noexec.
    install -m 755 "$BINARY_DIR/$bin" "$LIBEXEC/$bin"
    cat > "$BIN/$bin" <<EOF
#!$SHELL_PATH
# Fenrir launcher: the vendor OpenCL driver resolves its dependencies from /vendor/lib64.
if [ -d /vendor/lib64 ]; then
    LD_LIBRARY_PATH="/vendor/lib64\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
    export LD_LIBRARY_PATH
fi
exec "$LIBEXEC/$bin" "\$@"
EOF
    chmod 755 "$BIN/$bin"
    if ! "$BIN/$bin" --help >/dev/null 2>&1; then
        die "$BIN/$bin does not run on this device"
    fi
    printf '  %-14s -> %s\n' "$BIN/$bin" "$LIBEXEC/$bin"
done

cat <<'EOF'

Fenrir is installed. Next steps:

  fenrir-run -m model.gguf --chat           # interactive chat in this terminal
  fenrir-serve -m model.gguf                # chat UI at http://127.0.0.1:8080/
  fenrir-bench -m model.gguf                # prefill / decode tokens per second

Run `termux-wake-lock` before serving so Android keeps fenrir-serve awake.
Use --backend cpu if the OpenCL driver is unavailable.
EOF
