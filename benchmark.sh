#!/usr/bin/env bash
# Build the contestant solver and run the trusted harness for one track.
#
#   ./benchmark.sh [--track <name>] [--note "what I tried"] [extra tpow-bench args]
#
# Tracks: leaderboards/<name>.json (h100-sxm, h100-nvl, h200-sxm, h100-sxm-gpucpu, local-gpu, dev-cpu).
# Env:    TPOW_TRACK          default track (h100-sxm)
#         TPOW_SOLVER_SRC     solver source dir (default solvers/<track>, or solvers/h100-sxm for local-gpu)
#         NVCC                path to nvcc (default: PATH, then /usr/local/cuda/bin/nvcc)
#         TPOW_GPU_INDEX      GPU index (default 0; overridden by --gpu-index)
#         TPOW_BUILD_SANDBOX  auto|required|off: compile the untrusted solver in bubblewrap
#         TPOW_QUIET_WORKER   1 = drop worker stderr (ranked CI; logs may be public)
#         TPOW_ALLOW_FORK     1 = let workers create processes (debug only, never official)
#
# Steps:
#   1. clean stale outputs (a submission can never pre-seed a score)
#   2. build the TRUSTED harness offline (never links solver code)
#   3. build the UNTRUSTED solver with fixed flags (tools/build-solver.sh)
#   4. best-effort public beacon (drand quicknet) for auditability
#   5. on GPU tracks, take the per-GPU flock and run tpow-bench, which sandboxes
#      the solver, times it externally, audits outputs on the CPU and writes the score.
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")"
ROOT="$(pwd -P)"

resolve_path() {
  local target="$1"
  if command -v readlink >/dev/null 2>&1 && readlink -f "$target" >/dev/null 2>&1; then
    readlink -f "$target"
  elif command -v python3 >/dev/null 2>&1; then
    python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$target"
  else
    printf '%s/%s\n' "$(cd "$(dirname "$target")" && pwd -P)" "$(basename "$target")"
  fi
}

TRACK="${TPOW_TRACK:-h100-sxm}"
GPU_IDX="${TPOW_GPU_INDEX:-0}"
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --track)
      [[ $# -ge 2 ]] || { echo "benchmark.sh: --track requires an argument" >&2; exit 2; }
      TRACK="$2"; shift 2 ;;
    --track=*) TRACK="${1#--track=}"; shift ;;
    --gpu-index)
      [[ $# -ge 2 ]] || { echo "benchmark.sh: --gpu-index requires an argument" >&2; exit 2; }
      GPU_IDX="$2"; ARGS+=("$1" "$2"); shift 2 ;;
    --gpu-index=*)
      GPU_IDX="${1#--gpu-index=}"; ARGS+=("$1"); shift ;;
    --note|--beacon|--out-dir|--units|--warmup|--trials|--audit|--leaderboard|--solver)
      [[ $# -ge 2 ]] || { echo "benchmark.sh: $1 requires an argument" >&2; exit 2; }
      ARGS+=("$1" "$2"); shift 2 ;;
    --note=*|--beacon=*|--out-dir=*|--units=*|--warmup=*|--trials=*|--audit=*|--leaderboard=*|--solver=*)
      ARGS+=("$1"); shift ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

if [[ ! "$TRACK" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "benchmark.sh: invalid track name '$TRACK'" >&2; exit 2
fi
if [[ ! "$GPU_IDX" =~ ^[0-9]+$ ]]; then
  echo "benchmark.sh: invalid GPU index '$GPU_IDX'" >&2; exit 2
fi

LB="leaderboards/${TRACK}.json"
[[ -f "$LB" ]] || { echo "benchmark.sh: no leaderboard config $LB" >&2; exit 2; }
OUT="results/${TRACK}"
BUILD="build/${TRACK}"
mkdir -p "$OUT" "$BUILD"

# 1. Clean slate.
rm -rf -- "$BUILD/solver"
rm -f -- "$OUT/score.json" "$OUT/run.json" "$BUILD/beacon.json"

# shellcheck disable=SC1091
. "$HOME/.cargo/env" 2>/dev/null || true
export CARGO_NET_OFFLINE=true

# 2. Trusted harness.
if ! cargo build --release --locked --offline --bin tpow-bench --bin tpow-cpu-solver; then
  echo "benchmark.sh: offline cargo build failed (run ./setup.sh --track $TRACK first)" >&2
  exit 1
fi

# 3. Untrusted solver.
ARCH="$(jq -r '.cuda_arch // empty' "$LB")"
OFFICIAL="$(jq -r '.official // false' "$LB")"
if [[ -z "$ARCH" ]]; then
  SOLVER="$ROOT/target/release/tpow-cpu-solver"      # CPU-only development track
else
  if [[ -n "${TPOW_SOLVER_SRC:-}" ]]; then
    SRC="$TPOW_SOLVER_SRC"
    [[ -d "$SRC" ]] || { echo "benchmark.sh: TPOW_SOLVER_SRC '$SRC' does not exist" >&2; exit 1; }
  elif [[ -d "solvers/${TRACK}" ]]; then
    SRC="solvers/${TRACK}"
  elif [[ "$TRACK" == "local-gpu" ]]; then
    SRC="solvers/h100-sxm"
  else
    echo "benchmark.sh: missing solver directory solvers/${TRACK}" >&2
    exit 1
  fi
  NVCC="${NVCC:-$(command -v nvcc || true)}"
  if [[ -n "$NVCC" && "$NVCC" != */* ]]; then
    NVCC="$(command -v "$NVCC" || true)"
  fi
  [[ -z "$NVCC" && -x /usr/local/cuda/bin/nvcc ]] && NVCC=/usr/local/cuda/bin/nvcc
  [[ -n "$NVCC" && -x "$NVCC" ]] || { echo "benchmark.sh: nvcc not found (run ./setup.sh --track $TRACK)" >&2; exit 1; }
  NVCC_ABS="$(resolve_path "$NVCC")"
  NVCC="$NVCC_ABS" tools/build-solver.sh "$SRC" "$ARCH" "$BUILD/solver"
  SOLVER="$ROOT/$BUILD/solver"
  CUDA_LIB="$(dirname "$(dirname "$NVCC_ABS")")/lib64"
  if [[ -d "$CUDA_LIB" ]]; then
    CUDA_LIB="$(cd "$CUDA_LIB" && pwd -P)"
    # The sandbox shows only an allow-list of system paths; also bind the CUDA libs the solver links.
    export TPOW_WORKER_LD_LIBRARY_PATH="${TPOW_WORKER_LD_LIBRARY_PATH:-$CUDA_LIB}"
  fi
fi

# 4. Public randomness beacon (best effort; harness randomness is always mixed in).
BEACON_ARGS=()
DRAND_CHAIN="52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
for host in api.drand.sh api2.drand.sh api3.drand.sh; do
  if curl --proto '=https' --tlsv1.2 -fsS --connect-timeout 3 --max-time 5 --max-filesize 65536 \
       "https://${host}/${DRAND_CHAIN}/public/latest" \
       -o "$BUILD/beacon.json" 2>/dev/null \
     && [[ "$(wc -c < "$BUILD/beacon.json" | tr -d '[:space:]')" -le 65536 ]] \
     && jq -e '(.round | type == "number" and . > 0) and (.randomness | type == "string" and test("^[0-9a-fA-F]{64}$"))' \
          "$BUILD/beacon.json" >/dev/null 2>&1; then
    BEACON_ARGS=(--beacon "$BUILD/beacon.json")
    break
  fi
  rm -f -- "$BUILD/beacon.json"
done

# 5. On GPU tracks, serialise runs on this GPU with flock; CPU-only dev tracks
# need no GPU lock (and run cleanly on macOS where flock is absent).
LOCK_HELD=0
if [[ -n "$ARCH" ]]; then
  if command -v flock >/dev/null 2>&1; then
    LOCK="${TPOW_LOCK_FILE:-${TPOW_LOCK_DIR:-/tmp}/tpow-gpu-${GPU_IDX}-uid$(id -u).lock}"
    old_umask="$(umask)"
    umask 077
    exec 9>"$LOCK"
    umask "$old_umask"
    flock 9
    LOCK_HELD=1
  elif [[ "$OFFICIAL" == "true" ]]; then
    echo "benchmark.sh: flock is required for official GPU track $TRACK" >&2
    exit 1
  else
    echo "benchmark.sh: warning: flock not found; running without GPU lock" >&2
  fi
fi

# Close FD 9 in tpow-bench (and its sandboxed workers) while keeping it open in
# benchmark.sh so the GPU flock stays held until tpow-bench exits (Pass 4).
if [[ $LOCK_HELD -eq 1 ]]; then
  ./target/release/tpow-bench --leaderboard "$LB" --solver "$SOLVER" --out-dir "$OUT" \
    ${BEACON_ARGS[@]+"${BEACON_ARGS[@]}"} ${ARGS[@]+"${ARGS[@]}"} 9>&-
else
  ./target/release/tpow-bench --leaderboard "$LB" --solver "$SOLVER" --out-dir "$OUT" \
    ${BEACON_ARGS[@]+"${BEACON_ARGS[@]}"} ${ARGS[@]+"${ARGS[@]}"}
fi
