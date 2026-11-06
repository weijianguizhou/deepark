#!/usr/bin/env bash
# One-click: setup -> build -> deploy models (local/tarball/download+convert) -> run.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG:-$ROOT/config.env}"
[ -f "$CONFIG" ] && . "$CONFIG"

MODEL_DIR="${MODEL_DIR:-$ROOT/models}"
case "$MODEL_DIR" in /*) ;; *) MODEL_DIR="$ROOT/$MODEL_DIR" ;; esac
MODEL_2B="${MODEL_2B:-Qwen3.5-2B-runtime-fast.gguf}"
MODEL_4B="${MODEL_4B:-Qwen3.5-4B-runtime-fast.gguf}"
MODELS_TARBALL="${MODELS_TARBALL:-}"

# Prefer a source tarball shipped with the repo; fall back to deploy-vm's default.
SOURCE="${SOURCE_TARBALL:-}"
if [ -z "$SOURCE" ] && [ -f "$ROOT/source/llama.cpp-6df9f75-k1.tar.gz" ]; then
    SOURCE="$ROOT/source/llama.cpp-6df9f75-k1.tar.gz"
fi

"$ROOT/deploy-vm.sh" setup --install
if [ -n "$SOURCE" ]; then
    "$ROOT/deploy-vm.sh" build --source "$SOURCE"
else
    "$ROOT/deploy-vm.sh" build
fi

# Model deployment: local files -> optional tarball -> download + convert.
mkdir -p "$MODEL_DIR"
if [ -f "$MODEL_DIR/$MODEL_2B" ] && [ -f "$MODEL_DIR/$MODEL_4B" ]; then
    echo "[bootstrap] models already present in $MODEL_DIR; skip download/convert"
else
    if [ -n "$MODELS_TARBALL" ]; then
        if [ ! -f "$MODELS_TARBALL" ]; then
            echo "ERROR: MODELS_TARBALL not found: $MODELS_TARBALL" >&2
            exit 1
        fi
        echo "[bootstrap] extracting models from $MODELS_TARBALL"
        tar -xzf "$MODELS_TARBALL" -C "$MODEL_DIR"
    fi
    if [ ! -f "$MODEL_DIR/$MODEL_2B" ] || [ ! -f "$MODEL_DIR/$MODEL_4B" ]; then
        "$ROOT/download_models.sh"
        "$ROOT/convert_and_quantize.sh"
    fi
fi

"$ROOT/deploy-vm.sh" run --profile "${PROFILE:-fast}"
