#!/usr/bin/env bash
# Pushes the Android build to a device over adb, optionally pushes a model,
# runs the on-device tests, or (re)starts fenrir-serve behind `adb forward`.
#
#   scripts/deploy-adb.sh                                   # push the binaries
#   scripts/deploy-adb.sh --test                            # + run the unit and parity tests on the device
#   scripts/deploy-adb.sh -m Llama-3.2-3B-Instruct-Q4_0.gguf --serve
#
# Options:
#   -s SERIAL          adb device serial (default: the only connected device)
#   -m, --model PATH   push a GGUF model (skipped when the device copy has the same size)
#   --serve            (re)start fenrir-serve with the model and forward tcp:PORT to it
#   --port N           server port on the device and the host (default: 8080)
#   --backend NAME     opencl | cpu for --serve (default: opencl)
#   --ctx N            KV cache context length for --serve (default: 4096)
#   --idle N           --sleep-idle-seconds for --serve (default: 300)
#   --alias NAME       model id the server reports (default: model file name)
#   --test             push and run test_gguf_tokenizer, test_parity, test_stq and test_chat
#   --build-dir DIR    Android build directory (default: build-android)
#   --remote-dir DIR   install directory on the device (default: /data/local/tmp/fenrir)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="$ROOT/build-android"
REMOTE=/data/local/tmp/fenrir
MODEL=""
ALIAS=""
SERVE=0
RUN_TESTS=0
PORT=8080
BACKEND=opencl
CTX=4096
IDLE=300
ADB=(adb)

usage() { sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        -s) ADB=(adb -s "$2"); shift 2 ;;
        -m | --model) MODEL="$2"; shift 2 ;;
        --serve) SERVE=1; shift ;;
        --port) PORT="$2"; shift 2 ;;
        --backend) BACKEND="$2"; shift 2 ;;
        --ctx) CTX="$2"; shift 2 ;;
        --idle) IDLE="$2"; shift 2 ;;
        --alias) ALIAS="$2"; shift 2 ;;
        --test) RUN_TESTS=1; shift ;;
        --build-dir) BUILD_DIR="$2"; shift 2 ;;
        --remote-dir) REMOTE="$2"; shift 2 ;;
        -h | --help) usage; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 1 ;;
    esac
done

if [[ $SERVE -eq 1 && -z "$MODEL" ]]; then
    echo "--serve needs -m model.gguf" >&2
    exit 1
fi

BINARIES=(fenrir-run fenrir-bench fenrir-serve)
if [[ $RUN_TESTS -eq 1 ]]; then
    BINARIES+=(test_gguf_tokenizer test_parity test_stq test_chat)
fi
for bin in "${BINARIES[@]}"; do
    if [[ ! -f "$BUILD_DIR/$bin" ]]; then
        echo "missing $BUILD_DIR/$bin - run scripts/build-android.sh first" >&2
        exit 1
    fi
done

"${ADB[@]}" wait-for-device
echo "device: $("${ADB[@]}" shell getprop ro.product.model | tr -d '\r') ($("${ADB[@]}" shell getprop ro.board.platform | tr -d '\r'))"
"${ADB[@]}" shell mkdir -p "$REMOTE/models"

for bin in "${BINARIES[@]}"; do
    "${ADB[@]}" push "$BUILD_DIR/$bin" "$REMOTE/$bin" > /dev/null
    "${ADB[@]}" shell chmod 755 "$REMOTE/$bin"
    echo "pushed $REMOTE/$bin"
done

REMOTE_MODEL=""
if [[ -n "$MODEL" ]]; then
    if [[ ! -f "$MODEL" ]]; then
        echo "model not found: $MODEL" >&2
        exit 1
    fi
    REMOTE_MODEL="$REMOTE/models/$(basename "$MODEL")"
    local_size=$(wc -c < "$MODEL" | tr -d ' ')
    remote_size=$("${ADB[@]}" shell "stat -c %s '$REMOTE_MODEL' 2>/dev/null || echo 0" | tr -d '\r')
    if [[ "$local_size" == "$remote_size" ]]; then
        echo "model already on device: $REMOTE_MODEL"
    else
        echo "pushing $(basename "$MODEL") ($((local_size / 1048576)) MiB)"
        "${ADB[@]}" push "$MODEL" "$REMOTE_MODEL"
    fi
fi

if [[ $RUN_TESTS -eq 1 ]]; then
    "${ADB[@]}" shell "cd $REMOTE && export TMPDIR=$REMOTE && ./test_gguf_tokenizer && ./test_parity && ./test_stq && ./test_chat"
fi

if [[ $SERVE -eq 1 ]]; then
    alias_arg=""
    if [[ -n "$ALIAS" ]]; then
        alias_arg="--alias '$ALIAS'"
    fi
    "${ADB[@]}" shell "pkill -f '$REMOTE/fenrir-serve' 2> /dev/null; true"
    "${ADB[@]}" shell "cd $REMOTE && nohup $REMOTE/fenrir-serve -m '$REMOTE_MODEL' --backend $BACKEND --ctx $CTX \
        --port $PORT --sleep-idle-seconds $IDLE $alias_arg < /dev/null > $REMOTE/fenrir-serve.log 2>&1 &"
    "${ADB[@]}" forward "tcp:$PORT" "tcp:$PORT"
    for _ in $(seq 1 40); do
        if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then
            echo "fenrir-serve: http://127.0.0.1:$PORT/v1 (model loads on the first request; log $REMOTE/fenrir-serve.log)"
            exit 0
        fi
        sleep 0.25
    done
    echo "fenrir-serve did not answer on port $PORT; device log:" >&2
    "${ADB[@]}" shell "tail -n 20 $REMOTE/fenrir-serve.log" >&2
    exit 1
fi
