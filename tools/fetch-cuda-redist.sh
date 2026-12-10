#!/usr/bin/env bash
# Fetch a minimal CUDA toolchain (nvcc + cudart + cuBLAS headers/libs) from
# NVIDIA's public redistributables into $1 (default: .cuda), verifying exact
# SHA-256 checksums against NVIDIA's official redistrib_12.8.1.json manifest.
# Used by CI to compile-check solvers and run tools/cuda-host-test without a GPU.
set -euo pipefail

DEST="${1:-.cuda}"
BASE="https://developer.download.nvidia.com/compute/cuda/redist"

# Pinned from https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json
PKGS=(
  "cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz:9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3"
  "cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz:8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68"
  "cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz:0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b"
  "libcublas/linux-x86_64/libcublas-linux-x86_64-12.8.4.1-archive.tar.xz:21718957c2cf000bacd69d36c95708a2319199e39e056f8b4f0f68e3b9f323bb"
)

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "fetch-cuda-redist.sh: neither sha256sum nor shasum found" >&2; exit 1
  fi
}

sha256_stdin() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 | awk '{print $1}'
  else
    echo "fetch-cuda-redist.sh: neither sha256sum nor shasum found" >&2; exit 1
  fi
}

STAMP="$(printf '%s\n' "${PKGS[@]}" | sha256_stdin)"
STAMP_FILE="$DEST/.tpow-cuda-redist-stamp"
if [[ -x "$DEST/bin/nvcc" && -f "$STAMP_FILE" && "$(cat "$STAMP_FILE")" == "$STAMP" ]]; then
  echo "cuda redist already verified in $DEST"
  exit 0
fi

DEST_PARENT="$(dirname "$DEST")"
mkdir -p "$DEST_PARENT"
STAGE="$(mktemp -d "$DEST_PARENT/.cuda-stage.XXXXXX")"
TMP="$(mktemp -d)"
trap 'rm -rf -- "$STAGE" "$TMP"' EXIT

TAR_SAFE_ARGS=()
if tar --version 2>/dev/null | grep -qi 'GNU tar'; then
  TAR_SAFE_ARGS=(--no-same-owner --no-same-permissions)
fi

for entry in "${PKGS[@]}"; do
  rel="${entry%%:*}"
  want_sha="${entry##*:}"
  echo "fetching $(basename "$rel")"
  curl --proto '=https' --tlsv1.2 -fsSL \
    --retry 3 --retry-delay 2 --connect-timeout 15 --max-time 300 \
    "$BASE/$rel" -o "$TMP/pkg.tar.xz"
  got_sha="$(sha256_file "$TMP/pkg.tar.xz")"
  if [[ "$got_sha" != "$want_sha" ]]; then
    echo "fetch-cuda-redist.sh: SHA-256 mismatch for $rel" >&2
    echo "  expected: $want_sha" >&2
    echo "  got:      $got_sha" >&2
    exit 1
  fi
  tar ${TAR_SAFE_ARGS[@]+"${TAR_SAFE_ARGS[@]}"} -xJf "$TMP/pkg.tar.xz" -C "$STAGE" --strip-components=1
  rm -f -- "$TMP/pkg.tar.xz"
done

[[ -d "$STAGE/lib64" ]] || ln -s lib "$STAGE/lib64"
printf '%s\n' "$STAMP" > "$STAGE/.tpow-cuda-redist-stamp"

rm -rf -- "$DEST"
mv "$STAGE" "$DEST"
"$DEST/bin/nvcc" --version | tail -1
