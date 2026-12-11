#!/usr/bin/env bash
# Compile a solver with the fixed ranked flags. Used by benchmark.sh and CI, so
# what CI checks is exactly what the benchmark builds.
#
#   tools/build-solver.sh <solver-dir> <cuda-arch> <output>
#
# Env: NVCC                      path to nvcc (default: PATH).
#      TPOW_CUTLASS_DIR          optional read-only pre-baked CUTLASS dir (default: third_party/cutlass).
#      TPOW_BUILD_SANDBOX        auto (default): compile inside bubblewrap when it works, else warn;
#                                required: fail without the sandbox (ranked CI); off: never sandbox.
#      TPOW_BUILD_TIMEOUT_S      compile timeout in seconds (default: 300).
#      TPOW_MAX_SOLVER_BYTES     max compiled binary size in bytes (default: 268435456 = 256 MiB).
#      TPOW_BUILD_MAX_VMEM_KB    compiler address-space cap in KiB (default: 33554432 = 32 GiB), so a
#                                template/constexpr bomb cannot exhaust host RAM (Pass 3, H19).
#      TPOW_BUILD_PIDS_MAX       max compiler processes/threads in build cgroup (default: 512).
#      TPOW_BUILD_MAX_LOG_BYTES  max compiler stdout+stderr bytes emitted (default: 65536 = 64 KiB).
#      TPOW_CGROUP_PARENT        optional writable cgroup v2 dir: the compile also runs in a child
#                                cgroup with memory.max, memory.swap.max=0, memory.oom.group=1, pids.max.
#      TPOW_REQUIRE_CGROUP       1 = fail closed if TPOW_CGROUP_PARENT or memory/pids controllers are missing.
#      TPOW_SANDBOX_HIDE         optional colon-separated host paths under system dirs to mask in bwrap.
#
# The solver sources are UNTRUSTED. The preprocessor (#include "/abs/path") and
# assembler (asm(".incbin \"/abs/path\"")) read any file the build user can read
# into the binary (H2), unsanitised filenames could inject compiler flags (H8),
# multi-TU intermediates could exhaust host /tmp, raw diagnostics can inject
# GitHub Actions commands, and closed-source compiler front-ends parse untrusted
# CUDA/PTX. We therefore validate the solver tree strictly, compile worker/main.cpp
# separately without -I <solver-dir>, and compile inside bubblewrap + seccomp with
# bounded tmpfs intermediates (/tmp 2 GiB, /dev/shm 64 MiB), no network, closed
# inherited FDs, cgroup memory+pids limits, and bounded prefixed log sanitization.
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

MAX_VMEM_KB="${TPOW_BUILD_MAX_VMEM_KB:-33554432}"
if [[ ! "$MAX_VMEM_KB" =~ ^[1-9][0-9]*$ ]]; then
  echo "build-solver.sh: invalid TPOW_BUILD_MAX_VMEM_KB='$MAX_VMEM_KB'" >&2; exit 2
fi

BUILD_PIDS_MAX="${TPOW_BUILD_PIDS_MAX:-512}"
if [[ ! "$BUILD_PIDS_MAX" =~ ^[1-9][0-9]*$ ]]; then
  echo "build-solver.sh: invalid TPOW_BUILD_PIDS_MAX='$BUILD_PIDS_MAX'" >&2; exit 2
fi

MAX_LOG_BYTES="${TPOW_BUILD_MAX_LOG_BYTES:-65536}"
if [[ ! "$MAX_LOG_BYTES" =~ ^[1-9][0-9]*$ ]]; then
  echo "build-solver.sh: invalid TPOW_BUILD_MAX_LOG_BYTES='$MAX_LOG_BYTES'" >&2; exit 2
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

CUTLASS_DIR="${TPOW_CUTLASS_DIR:-$ROOT/third_party/cutlass}"
if [[ -L "$CUTLASS_DIR" || ! -d "$CUTLASS_DIR/include" || -L "$CUTLASS_DIR/include" || ! -d "$CUTLASS_DIR/tools/util/include" || -L "$CUTLASS_DIR/tools/util/include" ]]; then
  echo "build-solver.sh: CUTLASS not found at '$CUTLASS_DIR' (run tools/fetch-cutlass.sh or set TPOW_CUTLASS_DIR)" >&2; exit 1
fi
CUTLASS_ABS="$(cd "$CUTLASS_DIR" && pwd -P)"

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
is_unsafe_cuda_root() {
  local p="$1" home_real=""
  [[ -n "${HOME:-}" && -d "${HOME:-}" ]] && home_real="$(cd "$HOME" && pwd -P)"
  case "$p" in
    ""|"/"|/home|/root|/opt|/var|/etc|/srv|/tmp|/run) return 0 ;;
  esac
  [[ -n "$home_real" && "$p" == "$home_real" ]] && return 0
  [[ "$p" == "$ROOT" ]] && return 0
  return 1
}
if [[ "$(basename "$NVCC_DIR")" == "bin" ]]; then
  cand="$(dirname "$NVCC_DIR")"
  if [[ -d "$cand" ]]; then
    cand_real="$(cd "$cand" && pwd -P)"
    if ! is_unsafe_cuda_root "$cand" && ! is_unsafe_cuda_root "$cand_real"; then
      CUDA_ROOT="$cand"
      CUDA_ROOT_REAL="$cand_real"
      if [[ -d "$CUDA_ROOT/lib64" ]]; then
        LIB_ARGS=(-L "$CUDA_ROOT/lib64")
      elif [[ -d "$CUDA_ROOT/lib" ]]; then
        LIB_ARGS=(-L "$CUDA_ROOT/lib")
      fi
    fi
  fi
fi

WORK="$(mktemp -d)"
WORK_MAIN="$(mktemp -d)"
OUT_TMP=""
BUILD_CG=""
SECCOMP_BPF=""
cleanup() {
  chmod -R u+rwX -- "$WORK" 2>/dev/null || true
  rm -rf -- "$WORK"
  chmod -R u+rwX -- "$WORK_MAIN" 2>/dev/null || true
  rm -rf -- "$WORK_MAIN"
  if [[ -n "$OUT_TMP" ]]; then rm -f -- "$OUT_TMP"; fi
  cleanup_build_cg
}
cleanup_build_cg() {
  [[ -n "$BUILD_CG" && -d "$BUILD_CG" ]] || return 0
  echo 1 > "$BUILD_CG/cgroup.kill" 2>/dev/null || true
  local pid
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    if [[ -f "$BUILD_CG/cgroup.procs" ]]; then
      while IFS= read -r pid; do
        if [[ "$pid" =~ ^[0-9]+$ ]]; then
          kill -9 "$pid" 2>/dev/null || true
        fi
      done < "$BUILD_CG/cgroup.procs"
    fi
    rmdir "$BUILD_CG" 2>/dev/null && return 0
    sleep 0.2
  done
  echo "build-solver.sh: warning: could not remove $BUILD_CG" >&2
}
trap cleanup EXIT

# Generate a classic-BPF seccomp filter for compilation (Linux x86_64/aarch64):
# allows compiler fork/vfork/non-namespace clone/execve, returns ENOSYS for clone3
# (glibc falls back to clone), restricts socket/socketpair to AF_UNIX, and denies
# nested namespaces (unshare/setns/CLONE_NEW*), mounts, io_uring, userfaultfd,
# bpf, perf_event_open, ptrace, keyctl, inotify/fanotify, execveat, modules,
# foreign/x32 ABIs with EPERM.
generate_build_seccomp() {
  local out_file="$1"
  command -v python3 >/dev/null 2>&1 || return 1
  python3 - "$out_file" <<'PY'
import platform, struct, sys

mach = platform.machine().lower()
if mach in ("x86_64", "amd64"):
    audit_arch = 0xC000003E
    x32_check = True
    clone_nr = 56
    clone3_nr = 435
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
# All 7 namespace flags accepted by clone(2): NEWNS|NEWCGROUP|NEWUTS|NEWIPC|NEWUSER|NEWPID|NEWNET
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
for nr in deny_nrs:
    prog.append(("j", BPF_JEQ_K, nr, "deny", "next"))
prog.append(("j", BPF_JEQ_K, clone3_nr, "nosys", "next"))
prog.append(("j", BPF_JEQ_K, clone_nr, "check_clone", "next"))
for snr in socket_nrs:
    prog.append(("j", BPF_JEQ_K, snr, "check_sock", "next"))
prog.append(("ret", SECCOMP_RET_ALLOW))
prog.append(("label", "check_clone"))
prog.append(("ld", OFF_ARG0_LO))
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

with open(sys.argv[1], "wb") as f:
    f.write(out)
PY
}

BWRAP_HAS_SIZE=0
BWRAP_HAS_DEV_RO=0
USE_SANDBOX=0
USE_SECCOMP=0
if [[ "$MODE" != off ]]; then
  if command -v bwrap >/dev/null 2>&1 && bwrap --unshare-all --ro-bind / / true 2>/dev/null; then
    USE_SANDBOX=1
    if bwrap --unshare-all --ro-bind / / --size 67108864 --tmpfs /tmp true 2>/dev/null; then
      BWRAP_HAS_SIZE=1
    elif [[ "$MODE" == required ]]; then
      echo "build-solver.sh: TPOW_BUILD_SANDBOX=required but bwrap --size tmpfs cap is unavailable" >&2; exit 1
    fi
    if bwrap --unshare-all --ro-bind / / --dev /dev --size 67108864 --tmpfs /dev/shm --remount-ro /dev true 2>/dev/null; then
      BWRAP_HAS_DEV_RO=1
    fi
    if [[ "$(uname -s)" == Linux ]]; then
      SECCOMP_BPF="$WORK_MAIN/build-seccomp.bpf"
      if generate_build_seccomp "$SECCOMP_BPF" \
        && bwrap --unshare-all --ro-bind / / --seccomp 8 true 8<"$SECCOMP_BPF" 2>/dev/null; then
        USE_SECCOMP=1
      elif [[ "$MODE" == required ]]; then
        echo "build-solver.sh: TPOW_BUILD_SANDBOX=required but build seccomp BPF filter could not be installed" >&2; exit 1
      else
        rm -f -- "$SECCOMP_BPF"
        SECCOMP_BPF=""
      fi
    fi
  elif [[ "$MODE" == required ]]; then
    echo "build-solver.sh: TPOW_BUILD_SANDBOX=required but bubblewrap is unavailable or not permitted" >&2; exit 1
  else
    echo "build-solver.sh: WARNING: compiling untrusted solver code WITHOUT a sandbox (install bubblewrap)" >&2
  fi
fi

# Emit bubblewrap argv (NUL-delimited).
# Usage: sandbox_cmd <writable-out-dir> <ro-bind-extra...>
sandbox_cmd() {
  local out_dir_bind="$1"
  shift
  local extra_ro=("$@")
  local a=(bwrap --unshare-all --die-with-parent --new-session --cap-drop ALL --clearenv
    --setenv PATH /usr/local/bin:/usr/bin:/bin --setenv HOME /tmp --setenv TMPDIR /tmp --setenv LANG C)
  if [[ $USE_SECCOMP -eq 1 ]]; then
    a+=(--seccomp 8)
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
    a+=(--size 2147483648 --tmpfs /tmp --size 67108864 --tmpfs /dev/shm)
  else
    a+=(--tmpfs /tmp --tmpfs /dev/shm)
  fi
  if [[ $BWRAP_HAS_DEV_RO -eq 1 ]]; then
    a+=(--remount-ro /dev)
  fi
  # Mask sensitive host kernel/proc metadata inside the build sandbox.
  for p in /proc/cmdline /proc/modules /proc/kallsyms /proc/keys /proc/kcore /proc/timer_list /proc/sched_debug; do
    [[ -e "$p" ]] && a+=(--ro-bind /dev/null "$p")
  done
  # Toolchain and explicit inputs, read-only. Never bind "/" and skip paths already
  # covered by a bound system directory. Only bind CUDA subdirs (not parent $HOME/$OPT).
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
  for p in ${cuda_binds[@]+"${cuda_binds[@]}"} "$NVCC_DIR" ${extra_ro[@]+"${extra_ro[@]}"}; do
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
  # Honor TPOW_SANDBOX_HIDE (canonicalized for merged-/usr symlinks like /lib -> /usr/lib).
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
  a+=(--bind "$out_dir_bind" "$out_dir_bind" --remount-ro / --chdir /tmp)
  printf '%s\0' "${a[@]}"
}

# Bound, prefix, and strip control chars from compiler stdout/stderr so untrusted
# diagnostics cannot flood runner disk/logs or inject column-0 GitHub Actions commands.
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

sandbox_label="none"
if [[ $USE_SANDBOX -eq 1 ]]; then
  sandbox_label="bwrap"
  if [[ $USE_SECCOMP -eq 1 ]]; then
    sandbox_label="bwrap+seccomp"
  fi
fi
echo "-- building solver from $SRC (${#SOURCES[@]} files, -arch=$ARCH, sandbox: $sandbox_label)"

RUN_PREFIX=()
if command -v timeout >/dev/null 2>&1; then
  RUN_PREFIX=(timeout -k 10 "$BUILD_TIMEOUT_S")
fi
MAX_BLOCKS=$(( (MAX_SOLVER_BYTES + 511) / 512 ))

# Optional cgroup v2 confinement of the compile (same operator knob as tpow-bench).
# Fails closed when TPOW_REQUIRE_CGROUP=1 even if TPOW_CGROUP_PARENT is unset (Pass 4).
if [[ -n "${TPOW_CGROUP_PARENT:-}" ]]; then
  if [[ ! -f "$TPOW_CGROUP_PARENT/cgroup.procs" ]]; then
    echo "build-solver.sh: TPOW_CGROUP_PARENT is not a cgroup v2 directory" >&2; exit 1
  fi
  BUILD_CG="$TPOW_CGROUP_PARENT/tpow-build-$$-$RANDOM"
  mkdir "$BUILD_CG"
  have_mem=0
  have_pids=0
  if [[ -f "$BUILD_CG/memory.max" ]]; then
    echo $(( MAX_VMEM_KB * 1024 )) > "$BUILD_CG/memory.max"
    [[ -f "$BUILD_CG/memory.swap.max" ]] && echo 0 > "$BUILD_CG/memory.swap.max"
    [[ -f "$BUILD_CG/memory.oom.group" ]] && echo 1 > "$BUILD_CG/memory.oom.group"
    have_mem=1
  fi
  if [[ -f "$BUILD_CG/pids.max" ]]; then
    echo "$BUILD_PIDS_MAX" > "$BUILD_CG/pids.max"
    have_pids=1
  fi
  if [[ "${TPOW_REQUIRE_CGROUP:-0}" == "1" && ( $have_mem -eq 0 || $have_pids -eq 0 ) ]]; then
    rmdir "$BUILD_CG" 2>/dev/null || true
    BUILD_CG=""
    echo "build-solver.sh: TPOW_REQUIRE_CGROUP=1 but memory/pids controllers are not both enabled" >&2; exit 1
  fi
elif [[ "${TPOW_REQUIRE_CGROUP:-0}" == "1" ]]; then
  echo "build-solver.sh: TPOW_REQUIRE_CGROUP=1 but TPOW_CGROUP_PARENT is not set" >&2; exit 1
fi

# Enter the build cgroup (subshells only) and apply compile-time rlimits.
build_limits() {
  if [[ -n "$BUILD_CG" ]]; then
    echo "$BASHPID" > "$BUILD_CG/cgroup.procs"
  fi
  ulimit -f "$MAX_BLOCKS"
  ulimit -c 0
  local cur_nofile
  cur_nofile="$(ulimit -Hn 2>/dev/null || echo unlimited)"
  if [[ "$cur_nofile" == "unlimited" ]] || { [[ "$cur_nofile" =~ ^[0-9]+$ ]] && (( cur_nofile > 4096 )); }; then
    ulimit -n 4096 2>/dev/null || true
  fi
  # RLIMIT_AS is enforced on Linux; macOS returns EINVAL for ulimit -v.
  if [[ "$(uname -s)" == Linux ]]; then
    ulimit -v "$MAX_VMEM_KB"
  fi
}

run_build_step() {
  local out_dir_bind="$1"
  shift
  local ro_args=() cmd_args=() sep=0 a
  for a in "$@"; do
    if [[ $sep -eq 0 ]]; then
      if [[ "$a" == "--" ]]; then sep=1; continue; fi
      ro_args+=("$a")
    else
      cmd_args+=("$a")
    fi
  done
  local rc=0
  if [[ $USE_SANDBOX -eq 1 ]]; then
    local sb=() arg
    while IFS= read -r -d '' arg; do
      sb+=("$arg")
    done < <(sandbox_cmd "$out_dir_bind" ${ro_args[@]+"${ro_args[@]}"})
    (
      build_limits
      close_extra_fds
      if [[ $USE_SECCOMP -eq 1 ]]; then
        "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${sb[@]}" -- "${cmd_args[@]}" </dev/null 8<"$SECCOMP_BPF"
      else
        "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${sb[@]}" -- "${cmd_args[@]}" </dev/null
      fi
    ) 2>&1 | sanitize_stream "[build]" "$MAX_LOG_BYTES" || rc=$?
  else
    (
      cd "$out_dir_bind"
      build_limits
      close_extra_fds
      "${RUN_PREFIX[@]+"${RUN_PREFIX[@]}"}" "${cmd_args[@]}" </dev/null
    ) 2>&1 | sanitize_stream "[build]" "$MAX_LOG_BYTES" || rc=$?
  fi
  return "$rc"
}

# Step 1: compile protected worker/main.cpp separately WITHOUT -I "$SRC_ABS" so
# untrusted solver headers cannot shadow standard library headers in main.cpp.
MAIN_CMD=("$NVCC_ABS" -O3 -std=c++17 -arch="$ARCH" -lineinfo
  -I "$ROOT/worker"
  -c "$ROOT/worker/main.cpp"
  -o "$WORK_MAIN/main.o")

run_build_step "$WORK_MAIN" "$ROOT/worker" -- "${MAIN_CMD[@]}"

if [[ -L "$WORK_MAIN/main.o" || ! -f "$WORK_MAIN/main.o" ]]; then
  echo "build-solver.sh: failed to compile worker/main.cpp" >&2; exit 1
fi

# Step 2: compile untrusted solver TUs and link against the read-only main.o.
SOLVER_CMD=("$NVCC_ABS" -O3 -std=c++17 -arch="$ARCH" -lineinfo
  -I "$ROOT/worker" -I "$SRC_ABS" -I "$CUTLASS_ABS/include" -I "$CUTLASS_ABS/tools/util/include"
  --expt-relaxed-constexpr
  "$WORK_MAIN/main.o" "${SOURCES[@]}"
  ${LIB_ARGS[@]+"${LIB_ARGS[@]}"} -lcublasLt -lcublas
  -o "$WORK/solver")

run_build_step "$WORK" \
  "$ROOT/worker" "$CUTLASS_ABS/include" "$CUTLASS_ABS/tools/util/include" "$SRC_ABS" "$WORK_MAIN/main.o" \
  -- "${SOLVER_CMD[@]}"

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
