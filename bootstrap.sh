#!/usr/bin/env bash
# One-click: setup -> build -> download official models -> convert/quantize -> run.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG:-$ROOT/config.env}"
[ -f "$CONFIG" ] && . "$CONFIG"

# Prefer a source tarball shipped with the repo; fall back to the local delivery.
SOURCE="${SOURCE_TARBALL:-$ROOT/source/llama.cpp-6df9f75-k1.tar.gz}"
if [ ! -f "$SOURCE" ] && [ -f "$ROOT/source/llama.cpp-6df9f75-k1.tar.gz" ]; then
    SOURCE="$ROOT/source/llama.cpp-6df9f75-k1.tar.gz"
fi

"$ROOT/deploy-vm.sh" setup --install
if [ -n "$SOURCE" ]; then
    "$ROOT/deploy-vm.sh" build --source "$SOURCE"
else
    "$ROOT/deploy-vm.sh" build
fi
"$ROOT/download_models.sh"
"$ROOT/convert_and_quantize.sh"
"$ROOT/deploy-vm.sh" run --profile "${PROFILE:-fast}"
