#!/usr/bin/env bash
# Negative and positive security regression tests for tools/build-solver.sh,
# tools/run-host-test.sh, and tools/fetch-cutlass.sh.
#
# Verifies:
#   - H8: newline-in-filename compiler-flag injection is rejected
#   - leading-dash filenames and disallowed characters are rejected
#   - symlinks inside the solver dir (and symlink as solver dir) are rejected
#   - invalid TPOW_BUILD_SANDBOX / cuda_arch / memory / log cap values fail closed
#   - Pass 4 HIGH-3: TPOW_REQUIRE_CGROUP=1 fails closed even without TPOW_CGROUP_PARENT
#   - Pass 4 MED-3: compiler ::add-mask:: / ::error:: diagnostics are prefixed ([build]) & log-capped
#   - Pass 4 LOW-4: solver unistd.h cannot shadow standard headers during worker/main.cpp compile
#   - Pass 4 LOW-3: inherited extra FDs (>= 3) are closed before invoking compiler (Linux)
#   - Pass 4 MED-2: run-host-test.sh fails closed on bad caps / TPOW_REQUIRE_CGROUP=1
#   - Pass 4 HIGH-6: fetch-cutlass.sh rejects symlinks & tampered header trees offline
#   - H2 & HIGH-4 (when bwrap is available): .incbin / #include "/etc/passwd" fail,
#     multi-TU intermediates hit the 2 GiB /tmp tmpfs cap (not host disk),
#     and build seccomp + benign solver succeed under TPOW_BUILD_SANDBOX=required.
#
# Usage:
#   [NVCC=/path/to/nvcc] tools/test-build-sandbox.sh
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
ROOT="$(pwd -P)"

TMP="$(mktemp -d)"
CREATED_STUB_CUTLASS=0
cleanup() {
  rm -rf -- "$TMP"
  if [[ $CREATED_STUB_CUTLASS -eq 1 ]]; then
    rm -rf -- "$ROOT/third_party/cutlass"
  fi
}
trap cleanup EXIT

# Minimal stub CUTLASS dir if real CUTLASS hasn't been fetched (e.g. local macOS runs).
if [[ ! -d "$ROOT/third_party/cutlass/include" ]]; then
  mkdir -p "$ROOT/third_party/cutlass/include" "$ROOT/third_party/cutlass/tools/util/include"
  CREATED_STUB_CUTLASS=1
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
OS="$(uname -s)"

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

# 7b. Compiler memory cap (Pass 3 H19): enforced on Linux (macOS returns EINVAL for ulimit -v);
#     bad values always fail closed on all platforms.
if [[ "$OS" == Linux ]]; then
  expect_fail "TPOW_BUILD_MAX_VMEM_KB cap enforced" \
    env NVCC="$NVCC" TPOW_BUILD_SANDBOX=off TPOW_BUILD_MAX_VMEM_KB=65536 tools/build-solver.sh "$d_real" sm_90a "$TMP/out-vmem"
else
  echo "ok   TPOW_BUILD_MAX_VMEM_KB enforcement skipped on $OS (ulimit -v unsupported on Darwin)"
fi
expect_fail "invalid TPOW_BUILD_MAX_VMEM_KB value" \
  env NVCC="$NVCC" TPOW_BUILD_SANDBOX=off TPOW_BUILD_MAX_VMEM_KB=lots tools/build-solver.sh "$d_real" sm_90a "$TMP/out-vmem2"

# 7c. Pass 4 HIGH-3: TPOW_REQUIRE_CGROUP=1 must fail closed even when TPOW_CGROUP_PARENT is unset.
expect_fail "TPOW_REQUIRE_CGROUP=1 without TPOW_CGROUP_PARENT (build-solver.sh)" \
  env -u TPOW_CGROUP_PARENT NVCC="$NVCC" TPOW_BUILD_SANDBOX=off TPOW_REQUIRE_CGROUP=1 \
  tools/build-solver.sh "$d_real" sm_90a "$TMP/out-cg"
expect_fail "TPOW_REQUIRE_CGROUP=1 without TPOW_CGROUP_PARENT (run-host-test.sh)" \
  env -u TPOW_CGROUP_PARENT TPOW_HOST_CXX=1 TPOW_BUILD_SANDBOX=off TPOW_REQUIRE_CGROUP=1 \
  tools/run-host-test.sh solvers/h100-sxm tests/vectors/tpow-tiny.json 1

# 7d. Pass 4 MED-3: compiler diagnostic ::add-mask:: / ::error:: injection is prefixed ([build]) and log-capped.
d_cmd="$TMP/solver-actions-cmd"
mkdir -p "$d_cmd"
cat > "$d_cmd/solver.cpp" <<'EOF'
#include "tpow_solver.h"
[[deprecated("x\n::add-mask::0\n::error::INJECTED\n")]] static int trigger() { return 0; }
extern "C" int tpow_init(const tpow_params_t*) { return trigger(); }
extern "C" int tpow_run(const uint8_t[32], uint64_t, uint64_t, tpow_emit_fn, void*) { return 0; }
EOF
cmd_out="$(NVCC="$NVCC" TPOW_BUILD_SANDBOX=off TPOW_BUILD_MAX_LOG_BYTES=512 \
  tools/build-solver.sh "$d_cmd" sm_90a "$TMP/out-cmd" 2>&1)"
if printf '%s\n' "$cmd_out" | grep -qE '^::'; then
  echo "FAIL: column-0 GitHub Actions command leaked from compiler output:" >&2
  echo "$cmd_out" >&2
  exit 1
fi
echo "ok   compiler Actions workflow-command injection neutralized ([build] prefix + log cap)"

# 7e. Pass 4 LOW-4: untrusted solver unistd.h cannot shadow standard headers in worker/main.cpp.
d_shadow="$TMP/solver-shadow"
write_benign_solver "$d_shadow"
cat > "$d_shadow/unistd.h" <<'EOF'
#error "SHADOWED_WORKER_MAIN_CPP"
EOF
NVCC="$NVCC" TPOW_BUILD_SANDBOX=off tools/build-solver.sh "$d_shadow" sm_90a "$TMP/out-shadow" >/dev/null
echo "ok   worker/main.cpp compiled separately (solver unistd.h cannot shadow it)"

# 7f. Pass 4 LOW-3: inherited extra FDs (>= 3) are closed before invoking compiler on Linux.
if [[ "$OS" == Linux && $MOCK_MODE -eq 1 ]]; then
  mkdir -p "$TMP/fd-cuda/bin" "$TMP/fd-cuda/lib64"
  cat > "$TMP/fd-cuda/bin/nvcc" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [[ -e /proc/self/fd/7 ]]; then
  echo "LEAKED_FD_7" >&2
  exit 99
fi
exec "$REAL_MOCK_NVCC" "$@"
EOF
  chmod 0755 "$TMP/fd-cuda/bin/nvcc"
  canary="$TMP/fd7-canary"
  : > "$canary"
  orig_nvcc="$NVCC"
  REAL_MOCK_NVCC="$orig_nvcc" NVCC="$TMP/fd-cuda/bin/nvcc" TPOW_BUILD_SANDBOX=off \
    tools/build-solver.sh "$d_real" sm_90a "$TMP/out-fd" 7>"$canary" >/dev/null
  echo "ok   inherited FD 7 closed before invoking compiler"
fi

# 7g. Pass 4 HIGH-6: fetch-cutlass.sh rejects symlinks & tampered header trees offline.
d_fake_cutlass="$TMP/fake-cutlass"
mkdir -p "$d_fake_cutlass/include" "$d_fake_cutlass/tools/util/include"
echo "// tampered" > "$d_fake_cutlass/include/tampered.h"
ln -s "$d_fake_cutlass" "$TMP/fake-cutlass-link"
expect_fail "fetch-cutlass.sh rejects symlink TPOW_CUTLASS_DIR" \
  env TPOW_CUTLASS_DIR="$TMP/fake-cutlass-link" TPOW_OFFLINE_SETUP=1 tools/fetch-cutlass.sh
expect_fail "fetch-cutlass.sh rejects tampered tree SHA-256" \
  env TPOW_CUTLASS_DIR="$d_fake_cutlass" TPOW_OFFLINE_SETUP=1 tools/fetch-cutlass.sh

# 8. Benign build succeeds and speaks READY protocol.
if [[ $HAVE_BWRAP -eq 1 ]]; then
  NVCC="$NVCC" TPOW_BUILD_SANDBOX=required tools/build-solver.sh "$d_real" sm_90a "$TMP/out-ok" >/dev/null
  echo "ok   benign solver builds under bwrap+seccomp (TPOW_BUILD_SANDBOX=required)"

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

  # 11. Pass 4 HIGH-4: multi-TU intermediates stay in bounded 2 GiB /tmp tmpfs (not host disk).
  d_multi="$TMP/solver-multi-tu"
  write_benign_solver "$d_multi"
  for i in 1 2 3 4 5 6 7 8 9 10; do
    cat > "$d_multi/pad_${i}.cpp" <<'EOF'
asm(".section .rodata\n.fill 240000000, 1, 1\n.text\n");
EOF
  done
  expect_fail "Pass 4 HIGH-4 multi-TU intermediates bounded by /tmp tmpfs cap" \
    env NVCC="$NVCC" TPOW_BUILD_SANDBOX=required tools/build-solver.sh "$d_multi" sm_90a "$TMP/out-multi"
else
  NVCC="$NVCC" TPOW_BUILD_SANDBOX=off tools/build-solver.sh "$d_real" sm_90a "$TMP/out-ok" >/dev/null
  echo "ok   benign solver builds (mock=$MOCK_MODE, bwrap unavailable on $OS; live bwrap checks skipped)"
fi

if [[ $MOCK_MODE -eq 1 ]]; then
  ready="$(printf 'PARAMS d=256 L=2 e=64 h=32 m=4\n' | "$TMP/out-ok")"
  if [[ "$ready" != "READY tpow-v1" ]]; then
    echo "FAIL: built benign solver replied '$ready' instead of 'READY tpow-v1'" >&2
    exit 1
  fi
  echo "ok   benign solver speaks READY protocol"
fi

echo "BUILD SANDBOX TESTS OK"
