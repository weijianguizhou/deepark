#!/usr/bin/env bash
# Portable VM / generic Linux launcher for the K1 Qwen3.5 llama.cpp work.
# Board-specific LD_PRELOAD modules are optional and disabled by default.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG:-$ROOT/config.env}"
[ -f "$CONFIG" ] && . "$CONFIG"

PROFILE="${PROFILE:-fast}"
MODEL_DIR="${MODEL_DIR:-$ROOT/models}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
RUN_DIR="${RUN_DIR:-$ROOT/run}"
SOURCE_TARBALL="${SOURCE_TARBALL:-$ROOT/../source/llama.cpp-6df9f75-k1.tar.gz}"
SOURCE_DIR="${SOURCE_DIR:-}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
KV_TYPE="${KV_TYPE:-q4_0}"
UBATCH="${UBATCH:-64}"
THREADS="${THREADS:-}"
THREADS_BATCH="${THREADS_BATCH:-}"
CTX="${CTX:-}"
MTP="${MTP:-}"
MTP_DRAFT_MAX="${MTP_DRAFT_MAX:-1}"
GDN="${GDN:-0}"
GDN_LIB="${GDN_LIB:-}"
SHORTLIST="${SHORTLIST:-0}"
SHORTLIST_LIB="${SHORTLIST_LIB:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
FOREGROUND=0
SETUP_INSTALL=""

abs_path() { case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s\n' "$ROOT/$1" ;; esac; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
log() { printf '[deploy-vm] %s\n' "$*"; }

usage() {
    cat <<'EOF'
Usage: ./deploy-vm.sh <command> [options]

Commands:
  setup [--install]      Check/install build dependencies
  build                  Build llama-server and llama-bench from source
  run [--foreground]     Start llama-server (default: background + PID file)
  stop                   Stop the PID in run/llama-server.pid
  status                 Show health and PID
  bench                  Run pp512/tg128 with llama-bench
  doctor                 Print environment/model/source checks
  help                   Show this help

Options:
  --profile NAME         fast|fastlong|fast4b|long|mtp4b|bench (default fast)
  --model PATH           Override the profile's GGUF file
  --model-dir DIR        Directory containing GGUF files
  --source PATH          Source tarball or source directory
  --build-dir DIR        CMake build directory
  --threads N            Decode threads (0/empty = profile/default)
  --threads-batch N      Prefill threads (default = decode threads)
  --ctx N                Context size
  --port N               HTTP port (default 8080)
  --kv q4_0|q8_0|f16     KV cache type (default q4_0)
  --ubatch N             Micro-batch (default 64)
  --mtp / --no-mtp       Enable/disable built-in MTP draft head
  --mtp-draft-max N      MTP draft max (default profile)
  --gdn / --no-gdn       RISC-V GDN preload (only if ARCH=riscv64)
  --shortlist / --no-shortlist
  --extra "ARGS"         Extra llama-server arguments
  -h, --help             This help

Profiles:
  fast      2B, up to 8 threads, ctx 4096, MTP 1
  fastlong  2B, 6/6 threads, ctx 4096, MTP 1
  fast4b    4B, 6/6 threads, ctx 4096, MTP 1
  long      2B, 8/8 threads, ctx 32768, MTP off
  mtp4b     4B, 8/8 threads, ctx 4096, MTP draft 3
  bench     llama-bench only (2B, pp512/tg128)

This script targets a generic Linux VM. It does not bundle models and does
not claim K1-level performance on x86. Set GDN=0/SHORTLIST=0 on non-RISC-V.
EOF
}

NPROC="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
ARCH="$(uname -m)"
MIN8=$(( NPROC < 8 ? NPROC : 8 ))

profile_defaults() {
    case "$PROFILE" in
        fast)     P_MODEL="2B"; P_THREADS="$MIN8"; P_TB="$MIN8"; P_CTX=4096;  P_MTP=1; P_DRAFT=1 ;;
        fastlong) P_MODEL="2B"; P_THREADS=6;     P_TB=6;     P_CTX=4096;  P_MTP=1; P_DRAFT=1 ;;
        fast4b)   P_MODEL="4B"; P_THREADS=6;     P_TB=6;     P_CTX=4096;  P_MTP=1; P_DRAFT=1 ;;
        long)     P_MODEL="2B"; P_THREADS=8;     P_TB=8;     P_CTX=32768; P_MTP=0; P_DRAFT=1 ;;
        mtp4b)    P_MODEL="4B"; P_THREADS=8;     P_TB=8;     P_CTX=4096;  P_MTP=1; P_DRAFT=3 ;;
        bench)    P_MODEL="2B"; P_THREADS="$MIN8"; P_TB="$MIN8"; P_CTX=4096; P_MTP=0; P_DRAFT=1 ;;
        *) die "unknown profile: $PROFILE" ;;
    esac
    THREADS="${THREADS:-$P_THREADS}"
    THREADS_BATCH="${THREADS_BATCH:-$THREADS}"
    CTX="${CTX:-$P_CTX}"
    MTP="${MTP:-$P_MTP}"
    MTP_DRAFT_MAX="${MTP_DRAFT_MAX:-$P_DRAFT}"
    if [ -n "${OPT_MODEL:-}" ]; then MODEL="$OPT_MODEL";
    elif [ "$P_MODEL" = "4B" ]; then MODEL="${MODEL_4B:-Qwen3.5-4B-runtime-fast.gguf}";
    else MODEL="${MODEL_2B:-Qwen3.5-2B-runtime-fast.gguf}"; fi
}

model_path() {
    if [ -z "$MODEL" ]; then die "empty model name"; fi
    case "$MODEL" in
        /*) printf '%s\n' "$MODEL" ;;
        *)  printf '%s\n' "$MODEL_DIR/$MODEL" ;;
    esac
}

check_src() {
    if [ -n "$SOURCE_DIR" ]; then
        [ -f "$SOURCE_DIR/CMakeLists.txt" ] || die "SOURCE_DIR has no CMakeLists.txt: $SOURCE_DIR"
        return
    fi
    [ -f "$SOURCE_TARBALL" ] || die "source tarball not found: $SOURCE_TARBALL (use --source)"
}

prepare_src() {
    check_src
    if [ -n "$SOURCE_DIR" ]; then SRC="$SOURCE_DIR"; return; fi
    SRC="$BUILD_DIR/src"
    if [ ! -f "$SRC/CMakeLists.txt" ]; then
        mkdir -p "$SRC"
        log "extracting $SOURCE_TARBALL"
        tar -xzf "$SOURCE_TARBALL" -C "$SRC" --strip-components=1
    fi
}

cmd_setup() {
    local install=0
    [ "${1:-}" = "--install" ] && install=1
    local missing=()
    for c in cmake g++ make curl; do command -v "$c" >/dev/null 2>&1 || missing+=("$c"); done
    if [ "${#missing[@]}" -gt 0 ]; then
        log "missing: ${missing[*]}"
        if [ "$install" = 1 ]; then
            if command -v apt-get >/dev/null 2>&1; then
                sudo apt-get update
                sudo apt-get install -y build-essential cmake curl git
            elif command -v dnf >/dev/null 2>&1; then
                sudo dnf install -y gcc-c++ cmake make curl git
            else
                die "unsupported package manager; install build tools manually"
            fi
        else
            die "install build tools or rerun: $0 setup --install"
        fi
    fi
    log "arch=$ARCH nproc=$NPROC cmake=$(cmake --version | head -1)"
}

cmd_build() {
    prepare_src
    mkdir -p "$BUILD_DIR" "$RUN_DIR"
    local args=(
        -S "$SRC" -B "$BUILD_DIR"
        -DCMAKE_BUILD_TYPE=Release
        -DLLAMA_CURL=OFF
        -DLLAMA_BUILD_TESTS=OFF
        -DLLAMA_BUILD_EXAMPLES=OFF
        -DGGML_OPENMP=ON
        -DGGML_CPU_REPACK=ON
        -DGGML_SPACEMIT=OFF
    )
    if [ "$ARCH" = "riscv64" ]; then
        # K1/X60 needs zfh+zvfh for the FP16 RVV intrinsics used by ggml.
        local rvv_arch="rv64gcv_zfh_zvfh_zba_zicbop_zihintpause"
        args+=(
            -DGGML_RVV=ON
            -DCMAKE_C_FLAGS="-march=$rvv_arch"
            -DCMAKE_CXX_FLAGS="-march=$rvv_arch"
        )
    else
        args+=(-DGGML_NATIVE=ON)
    fi
    log "cmake ${args[*]}"
    cmake "${args[@]}"
    cmake --build "$BUILD_DIR" --target llama-server llama-bench -j "$NPROC"
    [ -x "$BUILD_DIR/bin/llama-server" ] || die "llama-server not built"
    log "built: $BUILD_DIR/bin/llama-server"
}

preload_args() {
    local libs=()
    if [ "$ARCH" = "riscv64" ]; then
        if [ "$GDN" = "1" ]; then
            [ -f "$GDN_LIB" ] || die "GDN_LIB not found: $GDN_LIB"
            libs+=("$GDN_LIB")
        fi
        if [ "$SHORTLIST" = "1" ]; then
            [ -f "$SHORTLIST_LIB" ] || die "SHORTLIST_LIB not found: $SHORTLIST_LIB"
            libs+=("$SHORTLIST_LIB")
        fi
    elif [ "$GDN" = "1" ] || [ "$SHORTLIST" = "1" ]; then
        log "WARNING: GDN/SHORTLIST are RISC-V board modules; disabled on $ARCH"
        GDN=0; SHORTLIST=0
    fi
    if [ "${#libs[@]}" -gt 0 ]; then
        local IFS=:
        printf '%s\n' "${libs[*]}"
    fi
}

cmd_run() {
    [ "$FOREGROUND" = 1 ] || true
    command -v curl >/dev/null 2>&1 || true
    [ -x "$BUILD_DIR/bin/llama-server" ] || die "run './deploy-vm.sh build' first"
    local mp; mp="$(model_path)"
    [ -f "$mp" ] || die "model not found: $mp (put GGUF in $MODEL_DIR or use --model)"
    mkdir -p "$RUN_DIR"
    local logf="$RUN_DIR/llama-server.log"
    local pidf="$RUN_DIR/llama-server.pid"
    local preload; preload="$(preload_args)"
    local args=(
        -m "$mp" -c "$CTX" -t "$THREADS" -tb "$THREADS_BATCH"
        -ub "$UBATCH" -ctk "$KV_TYPE" -ctv "$KV_TYPE" -fa on -ngl 0
        -np 1 --host "$HOST" --port "$PORT" --jinja --reasoning off
    )
    if [ "$MTP" = "1" ]; then
        args+=(--spec-type draft-mtp --spec-draft-n-max "$MTP_DRAFT_MAX")
    else
        args+=(--spec-type none)
    fi
    if [ -n "$EXTRA_ARGS" ]; then
        read -r -a extra <<< "$EXTRA_ARGS"
        args+=("${extra[@]}")
    fi
    log "model=$mp ctx=$CTX threads=$THREADS/$THREADS_BATCH kv=$KV_TYPE mtp=$MTP port=$PORT"
    if [ "$FOREGROUND" = 1 ]; then
        if [ -n "$preload" ]; then LD_PRELOAD="$preload" "$BUILD_DIR/bin/llama-server" "${args[@]}"; else "$BUILD_DIR/bin/llama-server" "${args[@]}"; fi
        return
    fi
    if [ -n "$preload" ]; then
        nohup env LD_PRELOAD="$preload" "$BUILD_DIR/bin/llama-server" "${args[@]}" >"$logf" 2>&1 &
    else
        nohup "$BUILD_DIR/bin/llama-server" "${args[@]}" >"$logf" 2>&1 &
    fi
    echo $! >"$pidf"
    log "started pid=$(cat "$pidf") log=$logf"
    sleep 1
    cmd_status || true
}

cmd_stop() {
    local pidf="$RUN_DIR/llama-server.pid"
    [ -f "$pidf" ] || { log "no PID file"; return 0; }
    local pid; pid="$(cat "$pidf")"
    if kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null || true
        for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
        kill -9 "$pid" 2>/dev/null || true
        log "stopped pid=$pid"
    else
        log "pid=$pid not running"
    fi
    rm -f "$pidf"
}

cmd_status() {
    local pidf="$RUN_DIR/llama-server.pid"
    if [ -f "$pidf" ] && kill -0 "$(cat "$pidf")" 2>/dev/null; then
        log "pid=$(cat "$pidf") running"
    else
        log "not running"
    fi
    if command -v curl >/dev/null 2>&1; then
        curl -sf "http://$HOST:$PORT/health" >/dev/null 2>&1 && log "health: ok" || log "health: unavailable"
    fi
}

cmd_bench() {
    [ -x "$BUILD_DIR/bin/llama-bench" ] || die "run './deploy-vm.sh build' first"
    local mp; mp="$(model_path)"
    [ -f "$mp" ] || die "model not found: $mp"
    "$BUILD_DIR/bin/llama-bench" -m "$mp" -p 512 -n 128 -r 2 \
        -t "$THREADS" -ub "$UBATCH" -ctk "$KV_TYPE" -ctv "$KV_TYPE" -fa on -ngl 0
}

cmd_doctor() {
    log "root=$ROOT arch=$ARCH nproc=$NPROC"
    log "profile=$PROFILE model=$MODEL dir=$MODEL_DIR"
    log "source_tarball=$SOURCE_TARBALL source_dir=${SOURCE_DIR:-<none>}"
    log "build_dir=$BUILD_DIR run_dir=$RUN_DIR"
    log "cmake=$(command -v cmake || echo missing) g++=$(command -v g++ || echo missing)"
    [ -f "$SOURCE_TARBALL" ] && log "source tarball: present" || log "source tarball: missing"
    [ -f "$(model_path)" ] && log "model: present" || log "model: missing"
    [ -x "$BUILD_DIR/bin/llama-server" ] && log "binary: present" || log "binary: missing"
    [ "$ARCH" = "riscv64" ] || log "NOTE: non-RISC-V VM; GDN/SHORTLIST unavailable, performance not K1-representative"
}

COMMAND="${1:-help}"; shift || true
while [ $# -gt 0 ]; do
    case "$1" in
        --install) SETUP_INSTALL="--install"; shift ;;
        --profile) PROFILE="$2"; shift 2 ;;
        --model) OPT_MODEL="$2"; shift 2 ;;
        --model-dir) MODEL_DIR="$2"; shift 2 ;;
        --source)
            if [ -d "$2" ]; then SOURCE_DIR="$2"; else SOURCE_TARBALL="$2"; fi
            shift 2 ;;
        --build-dir) BUILD_DIR="$2"; shift 2 ;;
        --threads) THREADS="$2"; shift 2 ;;
        --threads-batch) THREADS_BATCH="$2"; shift 2 ;;
        --ctx) CTX="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --kv) KV_TYPE="$2"; shift 2 ;;
        --ubatch) UBATCH="$2"; shift 2 ;;
        --mtp) MTP=1; shift ;;
        --no-mtp) MTP=0; shift ;;
        --mtp-draft-max) MTP_DRAFT_MAX="$2"; shift 2 ;;
        --gdn) GDN=1; shift ;;
        --no-gdn) GDN=0; shift ;;
        --shortlist) SHORTLIST=1; shift ;;
        --no-shortlist) SHORTLIST=0; shift ;;
        --extra) EXTRA_ARGS="$2"; shift 2 ;;
        --foreground) FOREGROUND=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option: $1" ;;
    esac
done

MODEL_DIR="$(abs_path "$MODEL_DIR")"
BUILD_DIR="$(abs_path "$BUILD_DIR")"
RUN_DIR="$(abs_path "$RUN_DIR")"
[ -n "$SOURCE_DIR" ] && SOURCE_DIR="$(abs_path "$SOURCE_DIR")"
[ -n "$SOURCE_TARBALL" ] && SOURCE_TARBALL="$(abs_path "$SOURCE_TARBALL")"
profile_defaults

case "$COMMAND" in
    setup)   cmd_setup "$SETUP_INSTALL" ;;
    build)   cmd_build ;;
    run)     cmd_run ;;
    stop)    cmd_stop ;;
    status)  cmd_status ;;
    bench)   cmd_bench ;;
    doctor)  cmd_doctor ;;
    help|-h|--help) usage ;;
    *) usage; die "unknown command: $COMMAND" ;;
esac
