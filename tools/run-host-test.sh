#!/usr/bin/env bash
# Compile and run tools/cuda-host-test/host_test.cu against a solver's
# tpow_device.cuh inside bubblewrap (when available / required), so untrusted
# solver headers are never compiled or executed unconfined on CI runners.
#
#   tools/run-host-test.sh <solver-dir> <vectors.json> [max_units]
#
# Env: NVCC                     path to nvcc (or set TPOW_HOST_CXX=1 for host C++)
#      TPOW_BUILD_SANDBOX       auto (default) | required | off
#      TPOW_HOST_TEST_TIMEOUT_S timeout in seconds for compile and run (default: 300)
#      TPOW_MAX_SOLVER_BYTES    max compiled binary size in bytes (default: 268435456)
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
ROOT="$(pwd -P)"

[[ $# -eq 2 || $# -eq 3 ]] || { echo "usage: tools/run-host-test.sh <solver-dir> <vectors.json> [max_units]" >&2; exit 2; }
SRC="$1"
VECTORS="$2"
MAX_UNITS="${3:-}"

MODE="${TPOW_BUILD_SANDBOX:-auto}"
case "$MODE" in
  auto|required|off) ;;
  *) echo "run-host-test.sh: invalid TPOW_BUILD_SANDBOX='$MODE'" >&2; exit 2 ;;
esac

HOST_TIMEOUT_S="${TPOW_HOST_TEST_TIMEOUT_S:-300}"
if [[ ! "$HOST_TIMEOUT_S" =~ ^[1-9][0-9]*$ ]]; then
  echo "run-host-test.sh: invalid TPOW_HOST_TEST_TIMEOUT_S='$HOST_TIMEOUT_S'" >&2; exit 2
fi

MAX_SOLVER_BYTES="${TPOW_MAX_SOLVER_BYTES:-268435456}"
if [[ ! "$MAX_SOLVER_BYTES" =~ ^[1-9][0-9]*$ ]]; then
  echo "run-host-test.sh: invalid TPOW_MAX_SOLVER_BYTES='$MAX_SOLVER_BYTES'" >&2; exit 2
fi

if [[ -L "$SRC" || ! -d "$SRC" ]]; then
  echo "run-host-test.sh: solver dir '$SRC' missing or is a symlink" >&2; exit 1
fi
if [[ -L "$VECTORS" || ! -f "$VECTORS" ]]; then
  echo "run-host-test.sh: vector file '$VECTORS' missing or is a symlink" >&2; exit 1
fi

SRC_ABS="$(cd "$SRC" && pwd -P)"
if [[ "$SRC_ABS" == "/" ]]; then
  echo "run-host-test.sh: refusing '/' as solver directory" >&2; exit 1
fi
VEC_DIR="$(cd "$(dirname "$VECTORS")" && pwd -P)"
VEC_ABS="$VEC_DIR/$(basename "$VECTORS")"

# Validate the entire solver tree identically to build-solver.sh (regular files/dirs
# only, safe ASCII path charset, no leading '-', entry cap).
file_count=0
while IFS= read -r -d '' entry; do
  file_count=$((file_count + 1))
  if (( file_count > 512 )); then
    echo "run-host-test.sh: too many entries in $SRC (> 512)" >&2; exit 1
  fi
  if [[ -L "$entry" || ( ! -f "$entry" && ! -d "$entry" ) ]]; then
    echo "run-host-test.sh: solver tree may only contain regular files and directories" >&2; exit 1
  fi
  rel="${entry#"$SRC_ABS"/}"
  if [[ ! "$rel" =~ ^[A-Za-z0-9._/-]+$ ]]; then
    echo "run-host-test.sh: disallowed character in solver path (allowed: [A-Za-z0-9._/-])" >&2; exit 1
  fi
  IFS=/ read -r -a segs <<< "$rel"
  for seg in "${segs[@]}"; do
    if [[ -z "$seg" || "$seg" == "." || "$seg" == ".." || "$seg" == -* ]]; then
      echo "run-host-test.sh: disallowed path segment '$seg' in solver tree" >&2; exit 1
    fi
  done
done < <(find "$SRC_ABS" -mindepth 1 -print0)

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

WORK="$(mktemp -d)"
trap 'rm -rf -- "$WORK"' EXIT

CUDA_ROOT=""
CUDA_ROOT_REAL=""
CUDA_LIB=""
if [[ "${TPOW_HOST_CXX:-0}" == "1" ]]; then
  CXX="${CXX:-$(command -v clang++ || command -v g++ || command -v c++ || true)}"
  [[ -n "$CXX" ]] || { echo "run-host-test.sh: C++ compiler not found" >&2; exit 1; }
  CXX_ABS="$(resolve_path "$CXX")"
  COMP_DIR="$(dirname "$CXX_ABS")"
  COMPILE_CMD=("$CXX_ABS" -x c++ -O3 -std=c++17 -I "$SRC_ABS" "$ROOT/tools/cuda-host-test/host_test.cu" -o "$WORK/host_test")
else
  NVCC="${NVCC:-$(command -v nvcc || true)}"
  if [[ -n "$NVCC" && "$NVCC" != */* ]]; then
    NVCC="$(command -v "$NVCC" || true)"
  fi
  [[ -n "$NVCC" && -x "$NVCC" ]] || { echo "run-host-test.sh: nvcc not found" >&2; exit 1; }
  NVCC_ABS="$(resolve_path "$NVCC")"
  COMP_DIR="$(dirname "$NVCC_ABS")"
  LIB_ARGS=()
  if [[ "$(basename "$COMP_DIR")" == "bin" ]]; then
    cand="$(dirname "$COMP_DIR")"
    if [[ "$cand" != "/" ]]; then
      CUDA_ROOT="$cand"
      CUDA_ROOT_REAL="$(cd "$CUDA_ROOT" && pwd -P)"
      if [[ -d "$CUDA_ROOT/lib64" ]]; then
        CUDA_LIB="$(cd "$CUDA_ROOT/lib64" && pwd -P)"
        LIB_ARGS=(-L "$CUDA_ROOT/lib64")
      fi
    fi
  fi
  COMPILE_CMD=("$NVCC_ABS" -O3 -std=c++17 -arch=sm_90a -I "$SRC_ABS" "$ROOT/tools/cuda-host-test/host_test.cu"
    ${LIB_ARGS[@]+"${LIB_ARGS[@]}"} -o "$WORK/host_test")
fi

RUN_CMD=("$WORK/host_test" "$VEC_ABS")
if [[ -n "$MAX_UNITS" ]]; then
  RUN_CMD+=("$MAX_UNITS")
fi

BWRAP_HAS_SIZE=0
USE_SANDBOX=0
if [[ "$MODE" != off ]]; then
  if command -v bwrap >/dev/null 2>&1 && bwrap --unshare-all --ro-bind / / true 2>/dev/null; then
    USE_SANDBOX=1
    if bwrap --unshare-all --ro-bind / / --size 67108864 --tmpfs /tmp true 2>/dev/null; then
      BWRAP_HAS_SIZE=1
    fi
  elif [[ "$MODE" == required ]]; then
    echo "run-host-test.sh: TPOW_BUILD_SANDBOX=required but bubblewrap is unavailable" >&2; exit 1
  else
    echo "run-host-test.sh: WARNING: running host_test without bubblewrap" >&2
  fi
fi

bwrap_args() {
  local extra_paths=("$@")
  local a=(bwrap --unshare-all --die-with-parent --new-session --cap-drop ALL --clearenv
    --setenv PATH /usr/local/bin:/usr/bin:/bin --setenv HOME "$WORK" --setenv TMPDIR "$WORK" --setenv LANG C)
  if [[ -n "$CUDA_LIB" ]]; then
    a+=(--setenv LD_LIBRARY_PATH "$CUDA_LIB")
  fi
  local p existing dup
  for p in /usr /bin /sbin /lib /lib32 /lib64 /libx32; do
    if [[ -L "$p" ]]; then a+=(--symlink "$(readlink "$p")" "$p")
    elif [[ -d "$p" ]]; then a+=(--ro-bind "$p" "$p"); fi
  done
  for p in /etc/ld.so.cache /etc/ld.so.conf /etc/ld.so.conf.d /etc/alternatives; do
    [[ -e "$p" ]] && a+=(--ro-bind "$p" "$p")
  done
  a+=(--dev /dev --proc /proc)
  if [[ $BWRAP_HAS_SIZE -eq 1 ]]; then
    a+=(--size 536870912 --tmpfs /tmp)
  else
    a+=(--tmpfs /tmp)
  fi
  local seen=()
  for p in ${extra_paths[@]+"${extra_paths[@]}"}; do
    case "$p" in
      ""|"/"|/usr|/usr/*|/bin|/bin/*|/sbin|/sbin/*|/lib|/lib/*|/lib32|/lib32/*|/lib64|/lib64/*|/libx32|/libx32/*) continue ;;
    esac
    [[ -e "$p" ]] || continue
    dup=0
    for existing in ${seen[@]+"${seen[@]}"}; do
      [[ "$existing" == "$p" ]] && { dup=1; break; }
    done
    [[ $dup -eq 1 ]] && continue
    seen+=("$p")
    a+=(--ro-bind "$p" "$p")
  done
  a+=(--bind "$WORK" "$WORK" --remount-ro / --chdir "$WORK")
  printf '%s\0' "${a[@]}"
}

RUN_PREFIX=()
if command -v timeout >/dev/null 2>&1; then
  RUN_PREFIX=(timeout -k 10 "$HOST_TIMEOUT_S")
fi
MAX_BLOCKS=$(( (MAX_SOLVER_BYTES + 511) / 512 ))

if [[ $USE_SANDBOX -eq 1 ]]; then
  SB_COMP=()
  while IFS= read -r -d '' arg; do SB_COMP+=("$arg"); done < <(
    bwrap_args "$CUDA_ROOT_REAL" "$CUDA_ROOT" "$COMP_DIR" "$ROOT/tools/cuda-host-test" "$SRC_ABS"
  )
  (
    ulimit -f "$MAX_BLOCKS"
    "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${SB_COMP[@]}" -- "${COMPILE_CMD[@]}"
  )

  SB_RUN=()
  while IFS= read -r -d '' arg; do SB_RUN+=("$arg"); done < <(
    bwrap_args "$CUDA_ROOT_REAL" "$CUDA_ROOT" "$CUDA_LIB" "$VEC_DIR"
  )
  "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${SB_RUN[@]}" -- "${RUN_CMD[@]}"
else
  (
    ulimit -f "$MAX_BLOCKS"
    "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${COMPILE_CMD[@]}"
  )
  if [[ -n "$CUDA_LIB" ]]; then
    LD_LIBRARY_PATH="${CUDA_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
      "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${RUN_CMD[@]}"
  else
    "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${RUN_CMD[@]}"
  fi
fi
