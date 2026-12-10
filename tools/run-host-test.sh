#!/usr/bin/env bash
# Compile and run tools/cuda-host-test/host_test.cu against a solver's
# tpow_device.cuh inside bubblewrap + seccomp (when available / required), so
# untrusted solver headers are never compiled or executed unconfined on CI runners.
#
#   tools/run-host-test.sh <solver-dir> <vectors.json> [max_units]
#
# Env: NVCC                          path to nvcc (or set TPOW_HOST_CXX=1 for host C++)
#      TPOW_BUILD_SANDBOX            auto (default) | required | off
#      TPOW_HOST_TEST_TIMEOUT_S      timeout in seconds for compile and run (default: 300)
#      TPOW_MAX_SOLVER_BYTES         max compiled binary size in bytes (default: 268435456)
#      TPOW_BUILD_MAX_VMEM_KB        compile address-space cap in KiB (default: 33554432 = 32 GiB)
#      TPOW_HOST_TEST_MAX_VMEM_KB    run address-space cap in KiB (default: 4194304 = 4 GiB)
#      TPOW_HOST_TEST_MAX_LOG_BYTES  max output bytes per phase (default: 65536 = 64 KiB)
#      TPOW_CGROUP_PARENT            optional writable cgroup v2 dir
#      TPOW_REQUIRE_CGROUP           1 = fail closed if cgroup memory/pids controllers unavailable
#      TPOW_SANDBOX_HIDE             optional colon-separated host paths under system dirs to mask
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

COMPILE_VMEM_KB="${TPOW_BUILD_MAX_VMEM_KB:-33554432}"
if [[ ! "$COMPILE_VMEM_KB" =~ ^[1-9][0-9]*$ ]]; then
  echo "run-host-test.sh: invalid TPOW_BUILD_MAX_VMEM_KB='$COMPILE_VMEM_KB'" >&2; exit 2
fi

RUN_VMEM_KB="${TPOW_HOST_TEST_MAX_VMEM_KB:-4194304}"
if [[ ! "$RUN_VMEM_KB" =~ ^[1-9][0-9]*$ ]]; then
  echo "run-host-test.sh: invalid TPOW_HOST_TEST_MAX_VMEM_KB='$RUN_VMEM_KB'" >&2; exit 2
fi

MAX_LOG_BYTES="${TPOW_HOST_TEST_MAX_LOG_BYTES:-65536}"
if [[ ! "$MAX_LOG_BYTES" =~ ^[1-9][0-9]*$ ]]; then
  echo "run-host-test.sh: invalid TPOW_HOST_TEST_MAX_LOG_BYTES='$MAX_LOG_BYTES'" >&2; exit 2
fi

if [[ -n "$MAX_UNITS" && ! "$MAX_UNITS" =~ ^[1-9][0-9]*$ ]]; then
  echo "run-host-test.sh: invalid max_units '$MAX_UNITS'" >&2; exit 2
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

is_unsafe_parent() {
  local p="$1" home_real=""
  [[ -n "${HOME:-}" && -d "${HOME:-}" ]] && home_real="$(cd "$HOME" && pwd -P)"
  case "$p" in
    ""|"/"|/home|/root|/opt|/var|/etc|/srv|/tmp|/run) return 0 ;;
  esac
  [[ -n "$home_real" && "$p" == "$home_real" ]] && return 0
  [[ "$p" == "$ROOT" ]] && return 0
  return 1
}

WORK="$(mktemp -d)"
META_DIR="$(mktemp -d)"
HOST_CG=""
COMP_SECCOMP=""
RUN_SECCOMP=""
cleanup_cg() {
  [[ -n "$HOST_CG" && -d "$HOST_CG" ]] || return 0
  echo 1 > "$HOST_CG/cgroup.kill" 2>/dev/null || true
  local pid
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    if [[ -f "$HOST_CG/cgroup.procs" ]]; then
      while IFS= read -r pid; do
        if [[ "$pid" =~ ^[0-9]+$ ]]; then
          kill -9 "$pid" 2>/dev/null || true
        fi
      done < "$HOST_CG/cgroup.procs"
    fi
    rmdir "$HOST_CG" 2>/dev/null && { HOST_CG=""; return 0; }
    sleep 0.2
  done
  echo "run-host-test.sh: warning: could not remove $HOST_CG" >&2
  HOST_CG=""
}
cleanup() {
  chmod -R u+rwX -- "$WORK" 2>/dev/null || true
  rm -rf -- "$WORK"
  chmod -R u+rwX -- "$META_DIR" 2>/dev/null || true
  rm -rf -- "$META_DIR"
  cleanup_cg
}
trap cleanup EXIT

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
    if [[ -d "$cand" ]]; then
      cand_real="$(cd "$cand" && pwd -P)"
      if ! is_unsafe_parent "$cand" && ! is_unsafe_parent "$cand_real"; then
        CUDA_ROOT="$cand"
        CUDA_ROOT_REAL="$cand_real"
        if [[ -d "$CUDA_ROOT/lib64" ]]; then
          CUDA_LIB="$(cd "$CUDA_ROOT/lib64" && pwd -P)"
          LIB_ARGS=(-L "$CUDA_ROOT/lib64")
        elif [[ -d "$CUDA_ROOT/lib" ]]; then
          CUDA_LIB="$(cd "$CUDA_ROOT/lib" && pwd -P)"
          LIB_ARGS=(-L "$CUDA_ROOT/lib")
        fi
      fi
    fi
  fi
  COMPILE_CMD=("$NVCC_ABS" -O3 -std=c++17 -arch=sm_90a -I "$SRC_ABS" "$ROOT/tools/cuda-host-test/host_test.cu"
    ${LIB_ARGS[@]+"${LIB_ARGS[@]}"} -o "$WORK/host_test")
fi

# Generate classic-BPF seccomp filters (mode="build" allows compiler fork/vfork/non-namespace clone;
# mode="run" additionally forbids fork/vfork and non-thread clone, matching src/harness/seccomp.rs).
generate_seccomp() {
  local mode="$1" out_file="$2"
  command -v python3 >/dev/null 2>&1 || return 1
  python3 - "$mode" "$out_file" <<'PY'
import platform, struct, sys

mode, out_path = sys.argv[1], sys.argv[2]
mach = platform.machine().lower()
if mach in ("x86_64", "amd64"):
    audit_arch = 0xC000003E
    x32_check = True
    clone_nr = 56
    clone3_nr = 435
    proc_nrs = (57, 58)
    socket_nrs = (41, 53)
    deny_nrs = (
        101, 103, 135, 154, 155, 161, 165, 166, 175, 176, 179,
        246, 248, 249, 250, 253, 272, 294, 298, 300, 301, 303, 304,
        308, 310, 311, 312, 313, 317, 320, 321, 322, 323,
        425, 426, 427, 428, 429, 430, 431, 432, 433, 442, 443,
    )
elif mach in ("aarch64", "arm64"):
    audit_arch = 0xC00000B7
    x32_check = False
    clone_nr = 220
    clone3_nr = 435
    proc_nrs = ()
    socket_nrs = (198, 199)
    deny_nrs = (
        26, 39, 40, 41, 51, 60, 92, 97, 104, 105, 106, 116, 117,
        217, 218, 219, 241, 262, 263, 264, 265, 268, 270, 271, 272,
        273, 277, 280, 281, 282, 294,
        425, 426, 427, 428, 429, 430, 431, 432, 433, 442, 443,
    )
else:
    sys.exit(1)

BPF_LD_W_ABS = 0x20
BPF_JEQ_K = 0x15
BPF_JGE_K = 0x35
BPF_JSET_K = 0x45
BPF_RET_K = 0x06

SECCOMP_RET_ALLOW = 0x7FFF0000
SECCOMP_RET_ERRNO = 0x00050000
EPERM = 1
ENOSYS = 38
AF_UNIX = 1
CLONE_THREAD = 0x00010000
CLONE_NEW_MASK = 0x7E020000

OFF_NR = 0
OFF_ARCH = 4
OFF_ARG0_LO = 16

prog = []
prog.append(("ld", OFF_ARCH))
prog.append(("j", BPF_JEQ_K, audit_arch, "next", "deny"))
prog.append(("ld", OFF_NR))
if x32_check:
    prog.append(("j", BPF_JGE_K, 0x40000000, "deny", "next"))
all_deny = list(deny_nrs) + (list(proc_nrs) if mode == "run" else [])
for nr in all_deny:
    prog.append(("j", BPF_JEQ_K, nr, "deny", "next"))
prog.append(("j", BPF_JEQ_K, clone3_nr, "nosys", "next"))
prog.append(("j", BPF_JEQ_K, clone_nr, "check_clone", "next"))
for snr in socket_nrs:
    prog.append(("j", BPF_JEQ_K, snr, "check_sock", "next"))
prog.append(("ret", SECCOMP_RET_ALLOW))
prog.append(("label", "check_clone"))
prog.append(("ld", OFF_ARG0_LO))
if mode == "run":
    prog.append(("j", BPF_JSET_K, CLONE_NEW_MASK, "deny", "next"))
    prog.append(("j", BPF_JSET_K, CLONE_THREAD, "allow", "deny"))
else:
    prog.append(("j", BPF_JSET_K, CLONE_NEW_MASK, "deny", "allow"))
prog.append(("label", "check_sock"))
prog.append(("ld", OFF_ARG0_LO))
prog.append(("j", BPF_JEQ_K, AF_UNIX, "allow", "deny"))
prog.append(("label", "allow"))
prog.append(("ret", SECCOMP_RET_ALLOW))
prog.append(("label", "deny"))
prog.append(("ret", SECCOMP_RET_ERRNO | EPERM))
prog.append(("label", "nosys"))
prog.append(("ret", SECCOMP_RET_ERRNO | ENOSYS))

labels = {}
idx = 0
for ins in prog:
    if ins[0] == "label":
        labels[ins[1]] = idx
    else:
        idx += 1

out = bytearray()
pc = 0
for ins in prog:
    kind = ins[0]
    if kind == "label":
        continue
    if kind == "ld":
        code, jt, jf, k = BPF_LD_W_ABS, 0, 0, ins[1]
    elif kind == "ret":
        code, jt, jf, k = BPF_RET_K, 0, 0, ins[1]
    else:
        _, code, k, t_lbl, f_lbl = ins
        def rel(lbl):
            if lbl == "next":
                return 0
            d = labels[lbl] - pc - 1
            if not (0 <= d <= 255):
                raise ValueError(f"BPF jump out of range: {d}")
            return d
        jt, jf = rel(t_lbl), rel(f_lbl)
    out.extend(struct.pack("=HBBI", code, jt, jf, k))
    pc += 1

with open(out_path, "wb") as f:
    f.write(out)
PY
}

BWRAP_HAS_SIZE=0
BWRAP_HAS_DEV_RO=0
BWRAP_HAS_UID_MAP=0
USE_SANDBOX=0
USE_SECCOMP=0
if [[ "$MODE" != off ]]; then
  if command -v bwrap >/dev/null 2>&1 && bwrap --unshare-all --ro-bind / / true 2>/dev/null; then
    USE_SANDBOX=1
    if bwrap --unshare-all --ro-bind / / --size 67108864 --tmpfs /tmp true 2>/dev/null; then
      BWRAP_HAS_SIZE=1
    elif [[ "$MODE" == required ]]; then
      echo "run-host-test.sh: TPOW_BUILD_SANDBOX=required but bwrap --size tmpfs cap is unavailable" >&2; exit 1
    fi
    if bwrap --unshare-all --ro-bind / / --dev /dev --size 67108864 --tmpfs /dev/shm --remount-ro /dev true 2>/dev/null; then
      BWRAP_HAS_DEV_RO=1
    fi
    if bwrap --unshare-all --unshare-user --uid 65534 --gid 65534 --ro-bind / / true 2>/dev/null; then
      BWRAP_HAS_UID_MAP=1
    fi
    if [[ "$(uname -s)" == Linux ]]; then
      COMP_SECCOMP="$META_DIR/comp-seccomp.bpf"
      RUN_SECCOMP="$META_DIR/run-seccomp.bpf"
      if generate_seccomp build "$COMP_SECCOMP" \
        && generate_seccomp run "$RUN_SECCOMP" \
        && bwrap --unshare-all --ro-bind / / --seccomp 8 true 8<"$COMP_SECCOMP" 2>/dev/null \
        && bwrap --unshare-all --ro-bind / / --seccomp 8 true 8<"$RUN_SECCOMP" 2>/dev/null; then
        USE_SECCOMP=1
      elif [[ "$MODE" == required ]]; then
        echo "run-host-test.sh: TPOW_BUILD_SANDBOX=required but seccomp BPF filter could not be installed" >&2; exit 1
      else
        rm -f -- "$COMP_SECCOMP" "$RUN_SECCOMP"
        COMP_SECCOMP=""
        RUN_SECCOMP=""
      fi
    fi
  elif [[ "$MODE" == required ]]; then
    echo "run-host-test.sh: TPOW_BUILD_SANDBOX=required but bubblewrap is unavailable" >&2; exit 1
  else
    echo "run-host-test.sh: WARNING: running host_test without bubblewrap" >&2
  fi
fi

# Emit bubblewrap argv (NUL-delimited).
# Usage: bwrap_args <phase:compile|run> <extra-ro-paths...>
bwrap_args() {
  local phase="$1"
  shift
  local extra_paths=("$@")
  local a=(bwrap --unshare-all --die-with-parent --new-session --cap-drop ALL --clearenv)
  if [[ "$phase" == run && $BWRAP_HAS_UID_MAP -eq 1 ]]; then
    a+=(--unshare-user --uid 65534 --gid 65534)
  fi
  if [[ "$phase" == run ]]; then
    a+=(--setenv PATH /usr/local/bin:/usr/bin:/bin --setenv HOME /work --setenv TMPDIR /tmp --setenv LANG C)
  else
    a+=(--setenv PATH /usr/local/bin:/usr/bin:/bin --setenv HOME /tmp --setenv TMPDIR /tmp --setenv LANG C)
  fi
  if [[ $USE_SECCOMP -eq 1 ]]; then
    a+=(--seccomp 8)
  fi
  if [[ -n "$CUDA_LIB" ]]; then
    a+=(--setenv LD_LIBRARY_PATH "$CUDA_LIB")
  fi
  local p existing dup bound=()
  for p in /usr /bin /sbin /lib /lib32 /lib64 /libx32; do
    if [[ -L "$p" ]]; then
      a+=(--symlink "$(readlink "$p")" "$p")
    elif [[ -d "$p" ]]; then
      a+=(--ro-bind "$p" "$p")
      bound+=("$p")
    fi
  done
  for p in /etc/ld.so.cache /etc/ld.so.conf /etc/ld.so.conf.d /etc/alternatives; do
    if [[ -e "$p" ]]; then
      a+=(--ro-bind "$p" "$p")
      bound+=("$p")
    fi
  done
  a+=(--dev /dev --proc /proc)
  if [[ $BWRAP_HAS_SIZE -eq 1 ]]; then
    if [[ "$phase" == run ]]; then
      a+=(--size 268435456 --tmpfs /tmp --size 67108864 --tmpfs /dev/shm --size 268435456 --tmpfs /work)
    else
      a+=(--size 1073741824 --tmpfs /tmp --size 67108864 --tmpfs /dev/shm)
    fi
  else
    if [[ "$phase" == run ]]; then
      a+=(--tmpfs /tmp --tmpfs /dev/shm --tmpfs /work)
    else
      a+=(--tmpfs /tmp --tmpfs /dev/shm)
    fi
  fi
  if [[ $BWRAP_HAS_DEV_RO -eq 1 ]]; then
    a+=(--remount-ro /dev)
  fi
  for p in /proc/cmdline /proc/modules /proc/kallsyms /proc/keys /proc/kcore /proc/timer_list /proc/sched_debug; do
    [[ -e "$p" ]] && a+=(--ro-bind /dev/null "$p")
  done
  local cuda_binds=() sub
  if [[ -n "$CUDA_ROOT_REAL" ]]; then
    for sub in bin include lib64 lib nvvm targets share extras; do
      if [[ -e "$CUDA_ROOT_REAL/$sub" ]]; then
        cuda_binds+=("$CUDA_ROOT_REAL/$sub")
      fi
      if [[ -n "$CUDA_ROOT" && "$CUDA_ROOT" != "$CUDA_ROOT_REAL" && -e "$CUDA_ROOT/$sub" ]]; then
        cuda_binds+=("$CUDA_ROOT/$sub")
      fi
    done
  fi
  local seen=()
  for p in ${cuda_binds[@]+"${cuda_binds[@]}"} ${extra_paths[@]+"${extra_paths[@]}"}; do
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
    if [[ -L "$p" ]]; then
      a+=(--symlink "$(readlink "$p")" "$p")
    else
      a+=(--ro-bind "$p" "$p")
      bound+=("$p")
    fi
  done
  if [[ -n "${TPOW_SANDBOX_HIDE:-}" ]]; then
    local hide_arr=() h h_real covered b
    IFS=: read -r -a hide_arr <<< "$TPOW_SANDBOX_HIDE"
    for h in ${hide_arr[@]+"${hide_arr[@]}"}; do
      [[ -n "$h" && "$h" == /* && -e "$h" ]] || continue
      h_real="$(resolve_path "$h")"
      covered=0
      for b in ${bound[@]+"${bound[@]}"}; do
        if [[ "$h_real" == "$b" || "$h_real" == "$b"/* ]]; then
          covered=1; break
        fi
      done
      [[ $covered -eq 1 ]] || continue
      if [[ -d "$h_real" ]]; then
        if [[ $BWRAP_HAS_SIZE -eq 1 ]]; then
          a+=(--size 67108864 --tmpfs "$h_real")
        else
          a+=(--tmpfs "$h_real")
        fi
      else
        a+=(--ro-bind /dev/null "$h_real")
      fi
    done
  fi
  if [[ "$phase" == run ]]; then
    # Run phase: ZERO writable host directory binds; bind only the compiled binary RO.
    a+=(--ro-bind "$WORK/host_test" /work/host_test --remount-ro / --chdir /work)
  else
    a+=(--bind "$WORK" "$WORK" --remount-ro / --chdir /tmp)
  fi
  printf '%s\0' "${a[@]}"
}

sanitize_stream() {
  local prefix="$1" max_bytes="$2"
  if command -v python3 >/dev/null 2>&1; then
    python3 -u -c '
import sys

prefix = sys.argv[1]
limit = int(sys.argv[2])
written = 0
truncated = False
buf = bytearray()
line_cap = 1024
line_trunc = False

def emit(raw):
    global written, truncated
    if truncated:
        return
    s = raw.decode("utf-8", "replace")
    cleaned = "".join(ch if (ch == "\t" or (ord(ch) >= 32 and ord(ch) != 127)) else "?" for ch in s)
    if line_trunc:
        cleaned += "..."
    out = f"{prefix} {cleaned}\n"
    b = out.encode("utf-8")
    if written + len(b) > limit:
        truncated = True
        sys.stdout.write(f"{prefix} (output truncated after {limit} bytes)\n")
        sys.stdout.flush()
        return
    sys.stdout.write(out)
    sys.stdout.flush()
    written += len(b)

stdin = sys.stdin.buffer
while True:
    chunk = stdin.read(4096)
    if not chunk:
        break
    if truncated:
        continue
    for byte in chunk:
        if byte == 10:
            emit(bytes(buf))
            buf.clear()
            line_trunc = False
        else:
            if len(buf) < line_cap:
                buf.append(byte)
            else:
                line_trunc = True
if buf and not truncated:
    emit(bytes(buf))
' "$prefix" "$max_bytes"
  else
    tr '\000-\010\013-\037\177' '?' | awk -v pfx="$prefix" -v lim="$max_bytes" '
      BEGIN { n = 0; trunc = 0 }
      {
        if (trunc) next
        line = substr($0, 1, 1024)
        out = pfx " " line
        n += length(out) + 1
        if (n > lim) {
          printf "%s (output truncated after %d bytes)\n", pfx, lim
          trunc = 1
          next
        }
        print out
      }
    '
  fi
}

close_extra_fds() {
  local fd
  if [[ -d /proc/self/fd ]]; then
    for fd in /proc/self/fd/*; do
      fd="${fd##*/}"
      [[ "$fd" =~ ^[0-9]+$ ]] || continue
      if (( fd >= 3 )); then
        eval "exec ${fd}>&-" 2>/dev/null || true
      fi
    done
  fi
}

setup_phase_cg() {
  local mem_kb="$1" pids_cap="$2"
  cleanup_cg
  if [[ -n "${TPOW_CGROUP_PARENT:-}" ]]; then
    if [[ ! -f "$TPOW_CGROUP_PARENT/cgroup.procs" ]]; then
      echo "run-host-test.sh: TPOW_CGROUP_PARENT is not a cgroup v2 directory" >&2; exit 1
    fi
    HOST_CG="$TPOW_CGROUP_PARENT/tpow-hosttest-$$-$RANDOM"
    mkdir "$HOST_CG"
    local have_mem=0 have_pids=0
    if [[ -f "$HOST_CG/memory.max" ]]; then
      echo $(( mem_kb * 1024 )) > "$HOST_CG/memory.max"
      [[ -f "$HOST_CG/memory.swap.max" ]] && echo 0 > "$HOST_CG/memory.swap.max"
      [[ -f "$HOST_CG/memory.oom.group" ]] && echo 1 > "$HOST_CG/memory.oom.group"
      have_mem=1
    fi
    if [[ -f "$HOST_CG/pids.max" ]]; then
      echo "$pids_cap" > "$HOST_CG/pids.max"
      have_pids=1
    fi
    if [[ "${TPOW_REQUIRE_CGROUP:-0}" == "1" && ( $have_mem -eq 0 || $have_pids -eq 0 ) ]]; then
      rmdir "$HOST_CG" 2>/dev/null || true
      HOST_CG=""
      echo "run-host-test.sh: TPOW_REQUIRE_CGROUP=1 but memory/pids controllers are not both enabled" >&2; exit 1
    fi
  elif [[ "${TPOW_REQUIRE_CGROUP:-0}" == "1" ]]; then
    echo "run-host-test.sh: TPOW_REQUIRE_CGROUP=1 but TPOW_CGROUP_PARENT is not set" >&2; exit 1
  fi
}

apply_phase_limits() {
  local max_blocks="$1" max_nofile="$2" vmem_kb="$3"
  if [[ -n "$HOST_CG" ]]; then
    echo "$BASHPID" > "$HOST_CG/cgroup.procs"
  fi
  ulimit -f "$max_blocks"
  ulimit -c 0
  local cur_nofile
  cur_nofile="$(ulimit -Hn 2>/dev/null || echo unlimited)"
  if [[ "$cur_nofile" == "unlimited" ]] || { [[ "$cur_nofile" =~ ^[0-9]+$ ]] && (( cur_nofile > max_nofile )); }; then
    ulimit -n "$max_nofile" 2>/dev/null || true
  fi
  if [[ "$(uname -s)" == Linux ]]; then
    ulimit -v "$vmem_kb"
  fi
}

RUN_PREFIX=()
if command -v timeout >/dev/null 2>&1; then
  RUN_PREFIX=(timeout -k 10 "$HOST_TIMEOUT_S")
fi
MAX_BLOCKS=$(( (MAX_SOLVER_BYTES + 511) / 512 ))
RUN_MAX_BLOCKS=131072  # 64 MiB

# Phase 1: compile host_test.cu with untrusted solver header.
setup_phase_cg "$COMPILE_VMEM_KB" 512
comp_rc=0
if [[ $USE_SANDBOX -eq 1 ]]; then
  SB_COMP=()
  while IFS= read -r -d '' arg; do SB_COMP+=("$arg"); done < <(
    bwrap_args compile "$COMP_DIR" "$ROOT/tools/cuda-host-test" "$SRC_ABS"
  )
  (
    apply_phase_limits "$MAX_BLOCKS" 4096 "$COMPILE_VMEM_KB"
    close_extra_fds
    if [[ $USE_SECCOMP -eq 1 ]]; then
      "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${SB_COMP[@]}" -- "${COMPILE_CMD[@]}" </dev/null 8<"$COMP_SECCOMP"
    else
      "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${SB_COMP[@]}" -- "${COMPILE_CMD[@]}" </dev/null
    fi
  ) 2>&1 | sanitize_stream "[host-test]" "$MAX_LOG_BYTES" || comp_rc=$?
else
  (
    apply_phase_limits "$MAX_BLOCKS" 4096 "$COMPILE_VMEM_KB"
    close_extra_fds
    "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${COMPILE_CMD[@]}" </dev/null
  ) 2>&1 | sanitize_stream "[host-test]" "$MAX_LOG_BYTES" || comp_rc=$?
fi
cleanup_cg
if [[ $comp_rc -ne 0 ]]; then
  exit "$comp_rc"
fi

if [[ -L "$WORK/host_test" || ! -f "$WORK/host_test" ]]; then
  echo "run-host-test.sh: compiler did not produce a regular host_test binary" >&2; exit 1
fi
bin_bytes="$(wc -c < "$WORK/host_test" | tr -d '[:space:]')"
if (( bin_bytes > MAX_SOLVER_BYTES )); then
  echo "run-host-test.sh: compiled host_test too large ($bin_bytes > $MAX_SOLVER_BYTES bytes)" >&2; exit 1
fi
chmod 0555 "$WORK/host_test"

# Phase 2: execute host_test inside strict bwrap + no-new-processes seccomp + RO binary.
setup_phase_cg "$RUN_VMEM_KB" 64
run_rc=0
if [[ $USE_SANDBOX -eq 1 ]]; then
  RUN_CMD=(/work/host_test "$VEC_ABS")
  if [[ -n "$MAX_UNITS" ]]; then
    RUN_CMD+=("$MAX_UNITS")
  fi
  SB_RUN=()
  while IFS= read -r -d '' arg; do SB_RUN+=("$arg"); done < <(
    bwrap_args run "$CUDA_LIB" "$VEC_DIR"
  )
  (
    apply_phase_limits "$RUN_MAX_BLOCKS" 1024 "$RUN_VMEM_KB"
    close_extra_fds
    if [[ $USE_SECCOMP -eq 1 ]]; then
      "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${SB_RUN[@]}" -- "${RUN_CMD[@]}" </dev/null 8<"$RUN_SECCOMP"
    else
      "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${SB_RUN[@]}" -- "${RUN_CMD[@]}" </dev/null
    fi
  ) 2>&1 | sanitize_stream "[host-test]" "$MAX_LOG_BYTES" || run_rc=$?
else
  RUN_CMD=("$WORK/host_test" "$VEC_ABS")
  if [[ -n "$MAX_UNITS" ]]; then
    RUN_CMD+=("$MAX_UNITS")
  fi
  (
    apply_phase_limits "$RUN_MAX_BLOCKS" 1024 "$RUN_VMEM_KB"
    close_extra_fds
    if [[ -n "$CUDA_LIB" ]]; then
      LD_LIBRARY_PATH="${CUDA_LIB}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${RUN_CMD[@]}" </dev/null
    else
      "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${RUN_CMD[@]}" </dev/null
    fi
  ) 2>&1 | sanitize_stream "[host-test]" "$MAX_LOG_BYTES" || run_rc=$?
fi
cleanup_cg
exit "$run_rc"
