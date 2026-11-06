#!/usr/bin/env bash
# Convert official HF models to F16 GGUF, then quantize to the runtime Q4_0 files.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG:-$ROOT/config.env}"
[ -f "$CONFIG" ] && . "$CONFIG"

MODEL_DIR="${MODEL_DIR:-$ROOT/models}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
MODEL_2B="${MODEL_2B:-Qwen3.5-2B-runtime-fast.gguf}"
MODEL_4B="${MODEL_4B:-Qwen3.5-4B-runtime-fast.gguf}"
QUANT_TYPE="${QUANT_TYPE:-Q4_0}"
TOKEN_EMBED_TYPE="${TOKEN_EMBED_TYPE:-q4_0}"
FORCE="${FORCE:-0}"
HF_2B_DIR="${HF_2B_DIR:-$MODEL_DIR/Qwen3.5-2B}"
HF_4B_DIR="${HF_4B_DIR:-$MODEL_DIR/Qwen3.5-4B}"

abs_path() { case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s\n' "$ROOT/$1" ;; esac; }
MODEL_DIR="$(abs_path "$MODEL_DIR")"
BUILD_DIR="$(abs_path "$BUILD_DIR")"
HF_2B_DIR="$(abs_path "$HF_2B_DIR")"
HF_4B_DIR="$(abs_path "$HF_4B_DIR")"

SRC="$BUILD_DIR/src"
CONVERT="$SRC/convert_hf_to_gguf.py"
QUANT="$BUILD_DIR/bin/llama-quantize"
[ -f "$CONVERT" ] || { echo "ERROR: $CONVERT missing; run './deploy-vm.sh build' first" >&2; exit 1; }
if [ ! -x "$QUANT" ]; then
    echo "[quantize] building llama-quantize"
    cmake --build "$BUILD_DIR" --target llama-quantize -j "$(nproc 2>/dev/null || echo 4)"
fi
[ -x "$QUANT" ] || { echo "ERROR: $QUANT missing; rebuild with llama-quantize target" >&2; exit 1; }
[ -d "$HF_2B_DIR" ] || { echo "ERROR: $HF_2B_DIR missing; run './download_models.sh' first" >&2; exit 1; }
[ -d "$HF_4B_DIR" ] || { echo "ERROR: $HF_4B_DIR missing; run './download_models.sh' first" >&2; exit 1; }
mkdir -p "$MODEL_DIR"

convert_one() {
    local hf="$1" f16="$2" out="$3"
    if [ -f "$f16" ] && [ "$FORCE" != "1" ]; then
        echo "[convert] keep $f16"
    else
        echo "[convert] $hf -> $f16"
        python3 "$CONVERT" "$hf" --outfile "$f16" --outtype f16
    fi
    if [ -f "$out" ] && [ "$FORCE" != "1" ]; then
        echo "[quantize] keep $out"
        return
    fi
    echo "[quantize] $f16 -> $out ($QUANT_TYPE)"
    if [ -n "$TOKEN_EMBED_TYPE" ]; then
        "$QUANT" "$f16" "$out" "$QUANT_TYPE" --token-embedding-type "$TOKEN_EMBED_TYPE"
    else
        "$QUANT" "$f16" "$out" "$QUANT_TYPE"
    fi
}

convert_one "$HF_2B_DIR" "$MODEL_DIR/Qwen3.5-2B-F16.gguf" "$MODEL_DIR/$MODEL_2B"
convert_one "$HF_4B_DIR" "$MODEL_DIR/Qwen3.5-4B-F16.gguf" "$MODEL_DIR/$MODEL_4B"

echo "[quantize] done"
ls -lh "$MODEL_DIR/$MODEL_2B" "$MODEL_DIR/$MODEL_4B"
