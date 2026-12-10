#!/usr/bin/env bash
# Idempotent environment setup for the TPoW benchmark.
#
#   ./setup.sh [--track <name>]      (default track: h100-sxm)
#
# Ensures: a C/C++ toolchain, git, jq, curl, bubblewrap + flock (Linux),
# the pinned Rust toolchain, the trusted harness built offline-ready, and,
# for GPU tracks, nvcc (>= 12.4) + pinned CUTLASS + nvidia-smi.
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")"

usage() {
  echo "usage: ./setup.sh [--track <name>]" >&2
  exit 2
}

TRACK="${TPOW_TRACK:-h100-sxm}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --track)
      [[ $# -ge 2 ]] || { echo "setup.sh: --track requires an argument" >&2; exit 2; }
      TRACK="$2"; shift 2 ;;
    --track=*) TRACK="${1#--track=}"; shift ;;
    -h|--help) usage ;;
    *) echo "setup.sh: unknown argument $1" >&2; usage ;;
  esac
done

if [[ ! "$TRACK" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "setup.sh: invalid track name '$TRACK'" >&2; exit 2
fi

LB="leaderboards/${TRACK}.json"
[[ -f "$LB" ]] || { echo "setup.sh: no leaderboard config $LB" >&2; exit 2; }

OS="$(uname -s)"
SUDO=()
if [[ ${EUID:-$(id -u)} -ne 0 ]] && command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
  SUDO=(sudo -n)
fi

apt_install() {
  if command -v apt-get >/dev/null 2>&1; then
    export DEBIAN_FRONTEND=noninteractive
    ${SUDO[@]+"${SUDO[@]}"} apt-get update -qq || echo "setup.sh: warning: apt-get update reported errors; continuing" >&2
    ${SUDO[@]+"${SUDO[@]}"} apt-get install -y -qq --no-install-recommends "$@"
  elif command -v dnf >/dev/null 2>&1; then
    ${SUDO[@]+"${SUDO[@]}"} dnf install -y "$@"
  else
    return 1
  fi
}

# 1. C/C++ toolchain, git, jq, curl, and (on Linux) bubblewrap + flock.
need=()
command -v cc >/dev/null 2>&1 || need+=(gcc libc6-dev)
command -v c++ >/dev/null 2>&1 || need+=(g++)
command -v git >/dev/null 2>&1 || need+=(git)
command -v jq >/dev/null 2>&1 || need+=(jq)
command -v curl >/dev/null 2>&1 || need+=(curl ca-certificates)
if [[ "$OS" == Linux ]]; then
  command -v bwrap >/dev/null 2>&1 || need+=(bubblewrap)
  command -v flock >/dev/null 2>&1 || need+=(util-linux)
fi
if [[ ${#need[@]} -gt 0 ]]; then
  apt_install "${need[@]}" || echo "setup.sh: warning: could not install ${need[*]}" >&2
fi

for req in cc jq curl git; do
  command -v "$req" >/dev/null 2>&1 || { echo "setup.sh: required tool '$req' not found" >&2; exit 1; }
done

SANDBOX_MODE="$(jq -r '.sandbox // "auto"' "$LB")"
ARCH="$(jq -r '.cuda_arch // empty' "$LB")"
OFFICIAL="$(jq -r '.official // false' "$LB")"
if [[ "$SANDBOX_MODE" == "bwrap" ]] && ! command -v bwrap >/dev/null 2>&1; then
  echo "setup.sh: track '$TRACK' requires bubblewrap (bwrap), which is not installed" >&2
  exit 1
fi
if [[ -n "$ARCH" ]]; then
  command -v c++ >/dev/null 2>&1 || { echo "setup.sh: C++ compiler (g++/c++) not found" >&2; exit 1; }
  if [[ "$OFFICIAL" == "true" ]] && ! command -v flock >/dev/null 2>&1; then
    echo "setup.sh: official GPU track '$TRACK' requires flock (util-linux)" >&2
    exit 1
  fi
fi

# 2. Rust (pinned by rust-toolchain.toml).
# shellcheck disable=SC1091
. "$HOME/.cargo/env" 2>/dev/null || true
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
fi
if command -v rustup >/dev/null 2>&1; then
  rustup show active-toolchain >/dev/null   # installs the pinned toolchain if missing
fi

# 3. Trusted harness + reference tools; after this, benchmark.sh runs offline.
cargo fetch --locked
cargo build --release --locked --bin tpow-bench --bin tpow-cpu-solver --bin tpow-kat
./target/release/tpow-kat check tests/vectors/tpow-tiny.json

# 4. GPU tracks need nvcc (>= 12.4), pinned CUTLASS, and an NVIDIA driver.
if [[ -n "$ARCH" ]]; then
  NVCC="${NVCC:-$(command -v nvcc || true)}"
  [[ -z "$NVCC" && -x /usr/local/cuda/bin/nvcc ]] && NVCC=/usr/local/cuda/bin/nvcc
  if [[ -z "$NVCC" || ! -x "$NVCC" ]]; then
    echo "setup.sh: nvcc not found. Install the CUDA toolkit (>= 12.4) or set NVCC=/path/to/nvcc." >&2
    exit 1
  fi
  nvcc_ver="$("$NVCC" --version)"
  echo "$nvcc_ver" | tail -1
  if [[ "$nvcc_ver" =~ release[[:space:]]+([0-9]+)\.([0-9]+) ]]; then
    cuda_maj="${BASH_REMATCH[1]}"
    cuda_min="${BASH_REMATCH[2]}"
    if (( cuda_maj < 12 || (cuda_maj == 12 && cuda_min < 4) )); then
      echo "setup.sh: CUDA ${cuda_maj}.${cuda_min} is too old; require CUDA >= 12.4" >&2
      exit 1
    fi
  else
    echo "setup.sh: warning: could not parse CUDA version from '$NVCC --version'" >&2
  fi
  tools/fetch-cutlass.sh
  command -v nvidia-smi >/dev/null 2>&1 || { echo "setup.sh: nvidia-smi not found (no NVIDIA driver?)" >&2; exit 1; }
  nvidia-smi --query-gpu=index,name,driver_version,persistence_mode,power.limit,power.default_limit --format=csv
  if nvidia-smi --query-gpu=persistence_mode --format=csv,noheader | grep -qi disabled; then
    echo "setup.sh: note: persistence mode is off; 'sudo nvidia-smi -pm 1' gives more stable timings" >&2
  fi
fi
echo "setup.sh: ready for track $TRACK"
