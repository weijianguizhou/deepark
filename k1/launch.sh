#!/usr/bin/env bash
set -euo pipefail
root="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
if [ "$#" -lt 2 ]; then
    printf 'Usage: %s 2B|4B MODEL.gguf [--profile daily|repeat-base|repeat-rvv] [--host IP] [--port PORT]\n' "$0" >&2
    exit 2
fi
model_kind="$1"
model="$2"
shift 2
profile=daily
host=127.0.0.1
port=8080
while [ "$#" -gt 0 ]; do
    if [ "$#" -lt 2 ]; then printf 'Missing value after %s\n' "$1" >&2; exit 2; fi
    case "$1" in
        --profile) profile="$2" ;;
        --host) host="$2" ;;
        --port) port="$2" ;;
        *) printf 'Unknown option %s\n' "$1" >&2; exit 2 ;;
    esac
    shift 2
done
case "$model_kind" in
    2B) v_cache=q8_0 ;;
    4B) v_cache=q4_0 ;;
    *) printf 'Unsupported model kind %s\n' "$model_kind" >&2; exit 2 ;;
esac
test -s "$model" || { printf 'Missing model: %s\n' "$model" >&2; exit 1; }
export LLAMA_BIN_DIR="$root/bin"
export LD_LIBRARY_PATH="$LLAMA_BIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export THREADS=8 THREADS_BATCH=8 QWEN_REPACK_IMPL=rvv QWEN_REPACK_THREADS=8 QWEN_FA_GROUP=16 QWEN_S2_PLAN=0
args=(-m "$model" --host "$host" --port "$port" -t 8 -tb 8 --device none -ngl 0 --no-op-offload
      -c 4096 -ctk q4_0 -ctv "$v_cache" -fa on -np -1 -kvu --cache-ram 256 --jinja -ub 64
      --path "$root/webui")
case "$profile" in
    daily)
        exec bash "$root/experiments/qwen_opt_20261127/server-fast.sh" "${args[@]}"
        ;;
    repeat-base|repeat-rvv)
        test "$model_kind" = 2B || { printf 'The repeat benchmark uses 2B.\n' >&2; exit 2; }
        modules="$root/experiments"
        export QWEN_MTP_SHORTLIST=0 QWEN_STATE_MODE=0
        unset QWEN_Q8_PACK_RVV
        if [ "$profile" = repeat-rvv ]; then export QWEN_Q8_PACK_RVV=1; fi
        export LD_PRELOAD="$modules/target20_exclusive_20261128/libconsensus-lookup.so:$modules/target30_ime_exact_20261128/libq8-pack-rvv.so:$modules/qwen_opt_20261127/libqwen_opt.so"
        exec "$root/bin/llama-server" "${args[@]}" --reasoning off --spec-type ngram-simple \
            --spec-draft-n-max 2 --spec-ngram-simple-size-n 7 --spec-ngram-simple-size-m 63
        ;;
    *) printf 'Invalid profile %s\n' "$profile" >&2; exit 2 ;;
esac
