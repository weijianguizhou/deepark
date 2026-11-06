#!/usr/bin/env bash
# Download the official Qwen3.5 2B/4B model repositories for local conversion.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG:-$ROOT/config.env}"
[ -f "$CONFIG" ] && . "$CONFIG"

MODEL_DIR="${MODEL_DIR:-$ROOT/models}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
HF_2B_REPO="${HF_2B_REPO:-Qwen/Qwen3.5-2B}"
HF_4B_REPO="${HF_4B_REPO:-Qwen/Qwen3.5-4B}"
HF_TOKEN="${HF_TOKEN:-}"

abs_path() { case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s\n' "$ROOT/$1" ;; esac; }
MODEL_DIR="$(abs_path "$MODEL_DIR")"
mkdir -p "$MODEL_DIR"

command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 required" >&2; exit 1; }
python3 -m pip install -q --upgrade "huggingface_hub[cli]"

export HF_ENDPOINT
if [ -n "$HF_TOKEN" ]; then
    export HF_TOKEN
fi

echo "[download] endpoint=$HF_ENDPOINT"
echo "[download] 2B: $HF_2B_REPO -> $MODEL_DIR/Qwen3.5-2B"
huggingface-cli download "$HF_2B_REPO" --local-dir "$MODEL_DIR/Qwen3.5-2B"

echo "[download] 4B: $HF_4B_REPO -> $MODEL_DIR/Qwen3.5-4B"
huggingface-cli download "$HF_4B_REPO" --local-dir "$MODEL_DIR/Qwen3.5-4B"

echo "[download] done"
du -sh "$MODEL_DIR/Qwen3.5-2B" "$MODEL_DIR/Qwen3.5-4B" 2>/dev/null || true
echo "[download] next: ./convert_and_quantize.sh"
