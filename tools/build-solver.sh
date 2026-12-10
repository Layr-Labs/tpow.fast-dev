#!/usr/bin/env bash
# Compile a solver with the fixed ranked flags. Used by benchmark.sh and CI, so
# what CI checks is exactly what the benchmark builds.
#
#   tools/build-solver.sh <solver-dir> <cuda-arch> <output>
#
# Env: NVCC                   path to nvcc (default: PATH).
#      TPOW_BUILD_SANDBOX     auto (default): compile inside bubblewrap when it works, else warn;
#                             required: fail without the sandbox (ranked CI); off: never sandbox.
#      TPOW_BUILD_TIMEOUT_S   compile timeout in seconds (default: 300).
#      TPOW_MAX_SOLVER_BYTES  max compiled binary size in bytes (default: 268435456 = 256 MiB).
#
# The solver sources are UNTRUSTED. A compiler runs no code, but the preprocessor
# (#include "/abs/path") and the assembler (asm(".incbin \"/abs/path\"")) read any
# file the build user can read into the binary (docs/SECURITY-REVIEW.md H2), and
# unsanitised filenames could inject compiler flags (H8). We therefore validate
# the solver tree strictly (regular files/dirs only, safe charset, no leading '-',
# entry cap) and compile inside bubblewrap with only the toolchain, CUTLASS,
# worker/ and the solver directory visible read-only and without network.
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
ROOT="$(pwd -P)"

[[ $# -eq 3 ]] || { echo "usage: tools/build-solver.sh <solver-dir> <cuda-arch> <output>" >&2; exit 2; }
SRC="$1" ARCH="$2" OUT="$3"

MODE="${TPOW_BUILD_SANDBOX:-auto}"
case "$MODE" in
  auto|required|off) ;;
  *) echo "build-solver.sh: invalid TPOW_BUILD_SANDBOX='$MODE' (expected auto|required|off)" >&2; exit 2 ;;
esac

if [[ ! "$ARCH" =~ ^(sm_[0-9]+[a-z]?|compute_[0-9]+[a-z]?|native|all|all-major)$ ]]; then
  echo "build-solver.sh: invalid cuda_arch '$ARCH'" >&2; exit 2
fi

BUILD_TIMEOUT_S="${TPOW_BUILD_TIMEOUT_S:-300}"
if [[ ! "$BUILD_TIMEOUT_S" =~ ^[1-9][0-9]*$ ]]; then
  echo "build-solver.sh: invalid TPOW_BUILD_TIMEOUT_S='$BUILD_TIMEOUT_S'" >&2; exit 2
fi

MAX_SOLVER_BYTES="${TPOW_MAX_SOLVER_BYTES:-268435456}"
if [[ ! "$MAX_SOLVER_BYTES" =~ ^[1-9][0-9]*$ ]]; then
  echo "build-solver.sh: invalid TPOW_MAX_SOLVER_BYTES='$MAX_SOLVER_BYTES'" >&2; exit 2
fi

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

NVCC="${NVCC:-$(command -v nvcc || true)}"
if [[ -n "$NVCC" && "$NVCC" != */* ]]; then
  NVCC="$(command -v "$NVCC" || true)"
fi
[[ -n "$NVCC" && -x "$NVCC" ]] || { echo "build-solver.sh: nvcc not found or not executable" >&2; exit 1; }
[[ -d "$ROOT/third_party/cutlass/include" ]] || { echo "build-solver.sh: run tools/fetch-cutlass.sh first" >&2; exit 1; }

if [[ -L "$SRC" || ! -d "$SRC" ]]; then
  echo "build-solver.sh: solver dir '$SRC' does not exist or is a symlink" >&2; exit 1
fi
SRC_ABS="$(cd "$SRC" && pwd -P)"
if [[ "$SRC_ABS" == "/" ]]; then
  echo "build-solver.sh: refusing '/' as solver directory" >&2; exit 1
fi

# Validate the entire solver tree using NUL-delimited traversal (fixes H8 newline
# flag injection and blocks symlinks/special files/inode bombs).
REL_SOURCES=()
file_count=0
while IFS= read -r -d '' entry; do
  file_count=$((file_count + 1))
  if (( file_count > 512 )); then
    echo "build-solver.sh: too many entries in $SRC (> 512)" >&2; exit 1
  fi
  if [[ -L "$entry" || ( ! -f "$entry" && ! -d "$entry" ) ]]; then
    echo "build-solver.sh: solver tree may only contain regular files and directories" >&2; exit 1
  fi
  rel="${entry#"$SRC_ABS"/}"
  if [[ ! "$rel" =~ ^[A-Za-z0-9._/-]+$ ]]; then
    echo "build-solver.sh: disallowed character in solver path (allowed: [A-Za-z0-9._/-])" >&2; exit 1
  fi
  IFS=/ read -r -a segs <<< "$rel"
  for seg in "${segs[@]}"; do
    if [[ -z "$seg" || "$seg" == "." || "$seg" == ".." || "$seg" == -* ]]; then
      echo "build-solver.sh: disallowed path segment '$seg' in solver tree" >&2; exit 1
    fi
  done
  if [[ -f "$entry" && "$rel" != */* ]]; then
    case "$rel" in
      *.cu|*.cpp) REL_SOURCES+=("$rel") ;;
    esac
  fi
done < <(find "$SRC_ABS" -mindepth 1 -print0)

[[ ${#REL_SOURCES[@]} -gt 0 ]] || { echo "build-solver.sh: no top-level .cu/.cpp sources in $SRC" >&2; exit 1; }

# REL_SOURCES entries are strictly [A-Za-z0-9._-]+ (no newlines or spaces), so
# sorting them deterministically is portable across GNU and BSD sort.
SOURCES=()
while IFS= read -r rel; do
  SOURCES+=("$SRC_ABS/$rel")
done < <(printf '%s\n' "${REL_SOURCES[@]}" | LC_ALL=C sort)

NVCC_ABS="$(resolve_path "$NVCC")"
NVCC_DIR="$(dirname "$NVCC_ABS")"
CUDA_ROOT=""
CUDA_ROOT_REAL=""
LIB_ARGS=()
if [[ "$(basename "$NVCC_DIR")" == "bin" ]]; then
  cand="$(dirname "$NVCC_DIR")"
  if [[ "$cand" != "/" ]]; then
    CUDA_ROOT="$cand"
    CUDA_ROOT_REAL="$(cd "$CUDA_ROOT" && pwd -P)"
    LIB_ARGS=(-L "$CUDA_ROOT/lib64")
  fi
fi

WORK="$(mktemp -d)"
OUT_TMP=""
cleanup() {
  rm -rf -- "$WORK"
  if [[ -n "$OUT_TMP" ]]; then rm -f -- "$OUT_TMP"; fi
}
trap cleanup EXIT

NVCC_CMD=("$NVCC_ABS" -O3 -std=c++17 -arch="$ARCH" -lineinfo
  -I "$ROOT/worker" -I "$SRC_ABS" -I "$ROOT/third_party/cutlass/include" -I "$ROOT/third_party/cutlass/tools/util/include"
  --expt-relaxed-constexpr
  "$ROOT/worker/main.cpp" "${SOURCES[@]}"
  ${LIB_ARGS[@]+"${LIB_ARGS[@]}"} -lcublasLt -lcublas
  -o "$WORK/solver")

BWRAP_HAS_SIZE=0
USE_SANDBOX=0
if [[ "$MODE" != off ]]; then
  if command -v bwrap >/dev/null 2>&1 && bwrap --unshare-all --ro-bind / / true 2>/dev/null; then
    USE_SANDBOX=1
    if bwrap --unshare-all --ro-bind / / --size 67108864 --tmpfs /tmp true 2>/dev/null; then
      BWRAP_HAS_SIZE=1
    fi
  elif [[ "$MODE" == required ]]; then
    echo "build-solver.sh: TPOW_BUILD_SANDBOX=required but bubblewrap is unavailable or not permitted" >&2; exit 1
  else
    echo "build-solver.sh: WARNING: compiling untrusted solver code WITHOUT a sandbox (install bubblewrap)" >&2
  fi
fi

sandbox_cmd() {
  local a=(bwrap --unshare-all --die-with-parent --new-session --cap-drop ALL --clearenv
    --setenv PATH /usr/local/bin:/usr/bin:/bin --setenv HOME "$WORK" --setenv TMPDIR "$WORK" --setenv LANG C)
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
    a+=(--size 1073741824 --tmpfs /tmp)
  else
    a+=(--tmpfs /tmp)
  fi
  # Toolchain and inputs, read-only, at their paths (CUDA may live outside /usr).
  # Never bind "/" and skip paths already covered by a bound system directory.
  local seen=()
  for p in "$CUDA_ROOT_REAL" "$CUDA_ROOT" "$NVCC_DIR" "$ROOT/worker" "$ROOT/third_party/cutlass" "$SRC_ABS"; do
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

sandbox_label="none"
if [[ $USE_SANDBOX -eq 1 ]]; then
  sandbox_label="bwrap"
fi
echo "-- building solver from $SRC (${#SOURCES[@]} files, -arch=$ARCH, sandbox: $sandbox_label)"
RUN_PREFIX=()
if command -v timeout >/dev/null 2>&1; then
  RUN_PREFIX=(timeout -k 10 "$BUILD_TIMEOUT_S")
fi
MAX_BLOCKS=$(( (MAX_SOLVER_BYTES + 511) / 512 ))

if [[ $USE_SANDBOX -eq 1 ]]; then
  SB=()
  while IFS= read -r -d '' arg; do
    SB+=("$arg")
  done < <(sandbox_cmd)
  (
    ulimit -f "$MAX_BLOCKS"
    "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${SB[@]}" -- "${NVCC_CMD[@]}"
  )
else
  (
    cd "$WORK"
    ulimit -f "$MAX_BLOCKS"
    "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${NVCC_CMD[@]}"
  )
fi

if [[ -L "$WORK/solver" || ! -f "$WORK/solver" ]]; then
  echo "build-solver.sh: compiler did not produce a regular output file" >&2; exit 1
fi
solver_bytes="$(wc -c < "$WORK/solver" | tr -d '[:space:]')"
if (( solver_bytes > MAX_SOLVER_BYTES )); then
  echo "build-solver.sh: compiled solver too large ($solver_bytes > $MAX_SOLVER_BYTES bytes)" >&2; exit 1
fi

out_dir="$(dirname "$OUT")"
mkdir -p "$out_dir"
OUT_TMP="$(mktemp "$out_dir/.solver.tmp.XXXXXX")"
cp "$WORK/solver" "$OUT_TMP"
chmod 0755 "$OUT_TMP"
mv -f "$OUT_TMP" "$OUT"
OUT_TMP=""
