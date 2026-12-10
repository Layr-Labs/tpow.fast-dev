#!/usr/bin/env bash
# Fetch the pinned header-only CUTLASS/CuTe into third_party/cutlass and verify
# its commit and working-tree cleanliness. Solvers may use it; no other
# third-party code may be added.
set -euo pipefail
cd "$(dirname "$0")/.."

export GIT_TERMINAL_PROMPT=0

TAG="v3.9.2"
COMMIT="ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e"
DEST="third_party/cutlass"

verify_checkout() {
  local dir="$1"
  [[ -d "$dir/include" ]] || { echo "fetch-cutlass.sh: missing $dir/include" >&2; return 1; }
  local got
  got="$(git -C "$dir" rev-parse HEAD)"
  if [[ "$got" != "$COMMIT" ]]; then
    echo "fetch-cutlass.sh: $dir is at $got, expected $COMMIT" >&2
    return 1
  fi
  local dirty
  dirty="$(git -C "$dir" status --porcelain)"
  if [[ -n "$dirty" ]]; then
    echo "fetch-cutlass.sh: $dir has a dirty working tree; remove $dir and re-run" >&2
    return 1
  fi
}

if [[ -d "$DEST/.git" ]] && git -C "$DEST" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  verify_checkout "$DEST"
  echo "cutlass $TAG ($COMMIT) in $DEST"
  exit 0
fi

# Clean up any partial/interrupted prior directory and clone atomically.
rm -rf -- "$DEST"
mkdir -p third_party
STAGE="$(mktemp -d third_party/.cutlass-stage.XXXXXX)"
trap 'rm -rf -- "$STAGE"' EXIT

git -c core.hooksPath=/dev/null -c advice.detachedHead=false \
  clone --quiet --depth 1 --branch "$TAG" \
  https://github.com/NVIDIA/cutlass "$STAGE/cutlass"
verify_checkout "$STAGE/cutlass"
mv "$STAGE/cutlass" "$DEST"
echo "cutlass $TAG ($COMMIT) in $DEST"
