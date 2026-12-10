#!/usr/bin/env bash
# Fetch or verify the pinned header-only CUTLASS/CuTe (v3.9.2) and verify both
# its commit and the SHA-256 hash of every header under include/ and
# tools/util/include/. Solvers may use it; no other third-party code may be added.
#
# Env: TPOW_CUTLASS_DIR    optional read-only pre-baked CUTLASS v3.9.2 path
#                          (e.g. /opt/tpow/cutlass); verified in place without cloning.
#      TPOW_OFFLINE_SETUP  1 = never hit the network (fail closed if missing).
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."

export GIT_TERMINAL_PROMPT=0
export GIT_LFS_SKIP_SMUDGE=1

TAG="v3.9.2"
COMMIT="ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e"
TREE_SHA256="3cee043ff7397741e3fc96a30b42dd6a06f68349d23eb5dc57d938193e289daf"
READONLY_MODE=0
if [[ -n "${TPOW_CUTLASS_DIR:-}" ]]; then
  DEST="$TPOW_CUTLASS_DIR"
  READONLY_MODE=1
else
  DEST="third_party/cutlass"
fi

sha256_stdin() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 | awk '{print $1}'
  else
    echo "fetch-cutlass.sh: neither sha256sum nor shasum found" >&2; return 1
  fi
}

hash_file_list() {
  if command -v sha256sum >/dev/null 2>&1; then
    xargs sha256sum
  elif command -v shasum >/dev/null 2>&1; then
    xargs shasum -a 256
  else
    echo "fetch-cutlass.sh: neither sha256sum nor shasum found" >&2; return 1
  fi
}

safe_git() {
  local dir_abs="$1"
  shift
  GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_PAGER=cat \
    git -C "$dir_abs" \
      -c safe.directory="$dir_abs" \
      -c core.fsmonitor=false \
      -c core.hooksPath=/dev/null \
      -c core.bare=false \
      -c core.worktree="$dir_abs" \
      -c core.autocrlf=false \
      -c core.quotepath=false \
      -c status.showUntrackedFiles=all \
      -c diff.external= \
      -c filter.lfs.smudge= \
      -c filter.lfs.process= \
      -c filter.lfs.required=false \
      "$@"
}

# Cryptographic tree check independent of .git/config and .git/index:
# rejects symlinks, special files, unsafe paths, and any modified/added/missing header.
verify_tree() {
  local dir="$1"
  if [[ -L "$dir" || ! -d "$dir" ]]; then
    echo "fetch-cutlass.sh: $dir missing or is a symlink" >&2; return 1
  fi
  if [[ -L "$dir/include" || ! -d "$dir/include" || -L "$dir/tools" || -L "$dir/tools/util" || -L "$dir/tools/util/include" || ! -d "$dir/tools/util/include" ]]; then
    echo "fetch-cutlass.sh: missing or symlinked CUTLASS include directories in $dir" >&2; return 1
  fi
  local dir_abs entry rel got_tree file_count=0
  dir_abs="$(cd "$dir" && pwd -P)"
  while IFS= read -r -d '' entry; do
    if [[ -L "$entry" || ( ! -f "$entry" && ! -d "$entry" ) ]]; then
      echo "fetch-cutlass.sh: disallowed symlink or special file in CUTLASS tree: $entry" >&2; return 1
    fi
    rel="${entry#"$dir_abs"/}"
    if [[ ! "$rel" =~ ^[A-Za-z0-9._/-]+$ ]]; then
      echo "fetch-cutlass.sh: disallowed character in CUTLASS path: $rel" >&2; return 1
    fi
    if [[ -f "$entry" ]]; then
      file_count=$((file_count + 1))
    fi
  done < <(find "$dir_abs/include" "$dir_abs/tools/util/include" -mindepth 1 -print0)
  if (( file_count == 0 )); then
    echo "fetch-cutlass.sh: no header files found in $dir" >&2; return 1
  fi
  got_tree="$(
    cd "$dir_abs"
    find include tools/util/include -type f | LC_ALL=C sort | hash_file_list | awk '{print $1, $2}' | sha256_stdin
  )"
  if [[ "$got_tree" != "$TREE_SHA256" ]]; then
    echo "fetch-cutlass.sh: header tree SHA-256 mismatch in $dir" >&2
    echo "  expected: $TREE_SHA256" >&2
    echo "  got:      $got_tree" >&2
    return 1
  fi
}

verify_git_checkout() {
  local dir="$1"
  local dir_abs got dirty flags
  dir_abs="$(cd "$dir" && pwd -P)"
  if [[ -L "$dir_abs/.git" || ! -d "$dir_abs/.git" ]]; then
    echo "fetch-cutlass.sh: $dir/.git is missing or a symlink" >&2; return 1
  fi
  got="$(safe_git "$dir_abs" rev-parse --verify HEAD)"
  if [[ "$got" != "$COMMIT" ]]; then
    echo "fetch-cutlass.sh: $dir is at $got, expected $COMMIT" >&2
    return 1
  fi
  flags="$(safe_git "$dir_abs" ls-files -v | grep -v '^H ' || true)"
  if [[ -n "$flags" ]]; then
    echo "fetch-cutlass.sh: $dir has assume-unchanged/skip-worktree index flags; refusing tampered checkout" >&2
    return 1
  fi
  dirty="$(safe_git "$dir_abs" status --porcelain --ignored --untracked-files=all)"
  if [[ -n "$dirty" ]]; then
    echo "fetch-cutlass.sh: $dir has a dirty or untracked/ignored working tree; remove $dir and re-run" >&2
    return 1
  fi
}

if [[ $READONLY_MODE -eq 1 ]]; then
  verify_tree "$DEST"
  if [[ -e "$DEST/.git" ]]; then
    verify_git_checkout "$DEST"
  fi
  echo "cutlass $TAG ($COMMIT, tree verified) in $DEST"
  exit 0
fi

if [[ ! -L "$DEST" && -d "$DEST/.git" ]]; then
  verify_tree "$DEST"
  verify_git_checkout "$DEST"
  echo "cutlass $TAG ($COMMIT, tree verified) in $DEST"
  exit 0
fi

if [[ "${TPOW_OFFLINE_SETUP:-0}" == "1" ]]; then
  echo "fetch-cutlass.sh: CUTLASS not found at $DEST and TPOW_OFFLINE_SETUP=1 forbids cloning (pre-provision or set TPOW_CUTLASS_DIR)" >&2
  exit 1
fi

# Clean up any partial/interrupted prior directory and clone atomically.
# Clone with --no-checkout first so the mutable tag is verified against $COMMIT
# before any file is written to the working tree.
rm -rf -- "$DEST"
mkdir -p third_party
STAGE="$(mktemp -d third_party/.cutlass-stage.XXXXXX)"
trap 'rm -rf -- "$STAGE"' EXIT

GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_PAGER=cat \
  git -c core.hooksPath=/dev/null -c core.fsmonitor=false -c advice.detachedHead=false \
    -c transfer.fsckObjects=true -c core.autocrlf=false \
    -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false \
    clone --quiet --no-checkout --depth 1 --branch "$TAG" \
    https://github.com/NVIDIA/cutlass "$STAGE/cutlass"

STAGE_ABS="$(cd "$STAGE/cutlass" && pwd -P)"
GOT_COMMIT="$(safe_git "$STAGE_ABS" rev-parse --verify HEAD)"
if [[ "$GOT_COMMIT" != "$COMMIT" ]]; then
  echo "fetch-cutlass.sh: tag $TAG resolved to $GOT_COMMIT, expected $COMMIT (aborting before checkout)" >&2
  exit 1
fi

safe_git "$STAGE_ABS" checkout --quiet HEAD
verify_tree "$STAGE/cutlass"
verify_git_checkout "$STAGE/cutlass"
mv "$STAGE/cutlass" "$DEST"
echo "cutlass $TAG ($COMMIT, tree verified) in $DEST"
