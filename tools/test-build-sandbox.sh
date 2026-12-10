#!/usr/bin/env bash
# Negative and positive security regression tests for tools/build-solver.sh.
#
# Verifies:
#   - H8: newline-in-filename compiler-flag injection is rejected
#   - leading-dash filenames and disallowed characters are rejected
#   - symlinks inside the solver dir (and symlink as solver dir) are rejected
#   - invalid TPOW_BUILD_SANDBOX values fail closed
#   - H2 (when bwrap is available): .incbin "/etc/passwd" and #include "/etc/passwd"
#     fail under TPOW_BUILD_SANDBOX=required, while a benign solver succeeds.
#
# Usage:
#   [NVCC=/path/to/nvcc] tools/test-build-sandbox.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd -P)"

TMP="$(mktemp -d)"
trap 'rm -rf -- "$TMP"' EXIT

# Minimal stub CUTLASS dir if real CUTLASS hasn't been fetched (e.g. local macOS runs).
CREATED_STUB_CUTLASS=0
if [[ ! -d "$ROOT/third_party/cutlass/include" ]]; then
  mkdir -p "$ROOT/third_party/cutlass/include" "$ROOT/third_party/cutlass/tools/util/include"
  CREATED_STUB_CUTLASS=1
  trap 'rm -rf -- "$TMP" "$ROOT/third_party/cutlass"' EXIT
fi

# Choose compiler: use caller-provided NVCC if set, else build a tiny nvcc wrapper
# forwarding to c++ so every security check (including H2 under bwrap) is testable
# even without the CUDA toolkit.
MOCK_MODE=0
if [[ -z "${NVCC:-}" ]]; then
  MOCK_MODE=1
  mkdir -p "$TMP/mock-cuda/bin" "$TMP/mock-cuda/lib64"
  cat > "$TMP/mock-cuda/bin/nvcc" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
CXX="$(command -v g++ || command -v clang++ || command -v c++)"
args=()
skip_next=0
for a in "$@"; do
  if [[ $skip_next -eq 1 ]]; then skip_next=0; continue; fi
  case "$a" in
    -arch=*|-lineinfo|--expt-relaxed-constexpr|-lcublasLt|-lcublas) ;;
    -L) skip_next=1 ;;
    *) args+=("$a") ;;
  esac
done
exec "$CXX" "${args[@]}"
EOF
  chmod 0755 "$TMP/mock-cuda/bin/nvcc"
  NVCC="$TMP/mock-cuda/bin/nvcc"
fi

HAVE_BWRAP=0
if command -v bwrap >/dev/null 2>&1 && bwrap --unshare-all --ro-bind / / true 2>/dev/null; then
  HAVE_BWRAP=1
fi

write_benign_solver() {
  local d="$1"
  mkdir -p "$d"
  cat > "$d/solver.cpp" <<'EOF'
#include "tpow_solver.h"
extern "C" int tpow_init(const tpow_params_t*) { return 0; }
extern "C" int tpow_run(const uint8_t[32], uint64_t, uint64_t, tpow_emit_fn, void*) { return 0; }
EOF
}

expect_fail() {
  local label="$1"
  shift
  local out rc=0
  out="$("$@" 2>&1)" || rc=$?
  if [[ $rc -eq 0 ]]; then
    echo "FAIL: $label unexpectedly succeeded" >&2
    echo "$out" >&2
    exit 1
  fi
  echo "ok   $label (blocked, exit $rc)"
}

# 1. H8: newline-in-filename compiler-flag injection.
d_nl="$TMP/solver-newline"
write_benign_solver "$d_nl"
: > "$d_nl/e.c"
: > "$d_nl/e.c"$'\n'"-Xcompiler=-O0"$'\n'"-DLAST=.cu"
expect_fail "H8 newline filename injection" \
  env NVCC="$NVCC" TPOW_BUILD_SANDBOX=off tools/build-solver.sh "$d_nl" sm_90a "$TMP/out-nl"

# 2. Leading-dash filename and non-ASCII UTF-8 filename.
d_dash="$TMP/solver-dash"
write_benign_solver "$d_dash"
: > "$d_dash/-evil.cu"
expect_fail "leading-dash filename" \
  env NVCC="$NVCC" TPOW_BUILD_SANDBOX=off tools/build-solver.sh "$d_dash" sm_90a "$TMP/out-dash"

d_utf8="$TMP/solver-utf8"
write_benign_solver "$d_utf8"
: > "$d_utf8/caf"$'\xc3\xa9'".cu"
expect_fail "non-ASCII UTF-8 filename (LC_ALL=C)" \
  env LC_ALL=en_US.UTF-8 NVCC="$NVCC" TPOW_BUILD_SANDBOX=off tools/build-solver.sh "$d_utf8" sm_90a "$TMP/out-utf8"

# 3. Symlink inside solver dir.
d_sym="$TMP/solver-symlink"
write_benign_solver "$d_sym"
ln -s /etc/passwd "$d_sym/secret.h"
expect_fail "symlink inside solver dir" \
  env NVCC="$NVCC" TPOW_BUILD_SANDBOX=off tools/build-solver.sh "$d_sym" sm_90a "$TMP/out-sym"

# 4. Symlink as solver dir itself.
d_real="$TMP/solver-real"
write_benign_solver "$d_real"
ln -s "$d_real" "$TMP/solver-dir-link"
expect_fail "symlink as solver dir" \
  env NVCC="$NVCC" TPOW_BUILD_SANDBOX=off tools/build-solver.sh "$TMP/solver-dir-link" sm_90a "$TMP/out-dir-link"

# 5. Typo in TPOW_BUILD_SANDBOX fails closed.
expect_fail "invalid TPOW_BUILD_SANDBOX value" \
  env NVCC="$NVCC" TPOW_BUILD_SANDBOX=require tools/build-solver.sh "$d_real" sm_90a "$TMP/out-typo"

# 6. Invalid cuda_arch fails closed.
expect_fail "invalid cuda_arch value" \
  env NVCC="$NVCC" TPOW_BUILD_SANDBOX=off tools/build-solver.sh "$d_real" "sm_90a --run" "$TMP/out-arch"

# 7. Output binary size cap fails closed.
expect_fail "TPOW_MAX_SOLVER_BYTES cap enforced" \
  env NVCC="$NVCC" TPOW_BUILD_SANDBOX=off TPOW_MAX_SOLVER_BYTES=1024 tools/build-solver.sh "$d_real" sm_90a "$TMP/out-small"

# 8. Benign build succeeds and speaks READY protocol.
if [[ $HAVE_BWRAP -eq 1 ]]; then
  NVCC="$NVCC" TPOW_BUILD_SANDBOX=required tools/build-solver.sh "$d_real" sm_90a "$TMP/out-ok" >/dev/null
  echo "ok   benign solver builds under bwrap (TPOW_BUILD_SANDBOX=required)"

  # 9. H2: .incbin "/etc/passwd" blocked inside bwrap.
  d_incbin="$TMP/solver-incbin"
  write_benign_solver "$d_incbin"
  cat > "$d_incbin/exfil.cpp" <<'EOF'
asm(".section .rodata\n.incbin \"/etc/passwd\"\n.text\n");
EOF
  expect_fail "H2 .incbin /etc/passwd under bwrap" \
    env NVCC="$NVCC" TPOW_BUILD_SANDBOX=required tools/build-solver.sh "$d_incbin" sm_90a "$TMP/out-incbin"

  # 10. H2: #include "/etc/passwd" blocked inside bwrap.
  d_inc="$TMP/solver-include"
  write_benign_solver "$d_inc"
  cat > "$d_inc/exfil.cpp" <<'EOF'
#include "/etc/passwd"
EOF
  expect_fail "H2 #include /etc/passwd under bwrap" \
    env NVCC="$NVCC" TPOW_BUILD_SANDBOX=required tools/build-solver.sh "$d_inc" sm_90a "$TMP/out-inc"
else
  NVCC="$NVCC" TPOW_BUILD_SANDBOX=off tools/build-solver.sh "$d_real" sm_90a "$TMP/out-ok" >/dev/null
  echo "ok   benign solver builds (mock=$MOCK_MODE, bwrap unavailable on this host; H2 bwrap checks skipped)"
fi

if [[ $MOCK_MODE -eq 1 ]]; then
  ready="$(printf 'PARAMS d=256 L=2 e=64 h=32 m=4\n' | "$TMP/out-ok")"
  if [[ "$ready" != "READY tpow-v1" ]]; then
    echo "FAIL: built benign solver replied '$ready' instead of 'READY tpow-v1'" >&2
    exit 1
  fi
  echo "ok   benign solver speaks READY protocol"
fi

if [[ $CREATED_STUB_CUTLASS -eq 1 ]]; then
  rm -rf -- "$ROOT/third_party/cutlass"
fi
echo "BUILD SANDBOX TESTS OK"
