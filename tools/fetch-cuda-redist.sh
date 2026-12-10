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

# Pinned SHA-256 of extracted compiler executables from cuda_nvcc 12.8.93 above,
# verified on every cache hit so a tampered cache keeping only the stamp file is rejected.
PINNED_BINS=(
  "bin/nvcc:59e4e55f9a38b78c590df1e28a69dad91052958f18a03868ca4a547c043fbba7"
  "bin/ptxas:c960a4f238b17d5c5d3c01ad2bbc1ebd2c5aecc459cb4d223bff10b45f9b8fca"
  "bin/cudafe++:55e0cf419d081730daf98bc94d8d32513fd8be78c5fb3adb0677c9bed1940a1e"
  "nvvm/bin/cicc:411f568b8acb34a4d03285b554fa6c839956c47eba182290914c8576fa9eef66"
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

verify_extracted_bins() {
  local dir="$1"
  local item rel want got full
  for item in "${PINNED_BINS[@]}"; do
    rel="${item%%:*}"
    want="${item##*:}"
    full="$dir/$rel"
    if [[ -L "$full" || ! -f "$full" || ! -x "$full" ]]; then
      echo "fetch-cuda-redist.sh: missing or invalid executable $full" >&2
      return 1
    fi
    got="$(sha256_file "$full")"
    if [[ "$got" != "$want" ]]; then
      echo "fetch-cuda-redist.sh: SHA-256 mismatch for extracted $rel" >&2
      echo "  expected: $want" >&2
      echo "  got:      $got" >&2
      return 1
    fi
  done
}

if [[ "$DEST" == "/" || -L "$DEST" ]]; then
  echo "fetch-cuda-redist.sh: refusing destination '$DEST'" >&2
  exit 1
fi

STAMP="$(printf '%s\n' "${PKGS[@]}" "${PINNED_BINS[@]}" | sha256_stdin)"
STAMP_FILE="$DEST/.tpow-cuda-redist-stamp"
if [[ -d "$DEST" && ! -L "$DEST" && -f "$STAMP_FILE" && "$(cat "$STAMP_FILE")" == "$STAMP" ]]; then
  if verify_extracted_bins "$DEST"; then
    echo "cuda redist already verified in $DEST"
    exit 0
  fi
  echo "fetch-cuda-redist.sh: cached $DEST failed binary SHA-256 verification; refusing tampered cache" >&2
  exit 1
fi

if [[ "${TPOW_OFFLINE_SETUP:-0}" == "1" ]]; then
  echo "fetch-cuda-redist.sh: verified CUDA redist not found in $DEST and TPOW_OFFLINE_SETUP=1 forbids download" >&2
  exit 1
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
verify_extracted_bins "$STAGE"
printf '%s\n' "$STAMP" > "$STAGE/.tpow-cuda-redist-stamp"

rm -rf -- "$DEST"
mv "$STAGE" "$DEST"
"$DEST/bin/nvcc" --version | tail -1
