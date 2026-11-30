#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/internal/env.sh"
DIR=${1:-$VERL_SOURCE_ROOT}
COMMIT=8718ca30a3f002f93b7c4fd99b9b2506718681bc
PATCH=$ROBOHARNESS_ROOT/third_party/verl/roboharness_rl.patch

if [ ! -e "$DIR/.git" ]; then
  git clone "${VERL_GIT_URL:-https://github.com/volcengine/verl}" "$DIR"
fi
if [ "$(git -C "$DIR" rev-parse HEAD)" != "$COMMIT" ]; then
  if ! git -C "$DIR" diff --quiet HEAD; then
    echo "$DIR has local changes and is not at $COMMIT; refusing to check out" >&2
    exit 1
  fi
  git -C "$DIR" cat-file -e "$COMMIT^{commit}" 2>/dev/null || git -C "$DIR" fetch origin "$COMMIT"
  git -C "$DIR" checkout --detach "$COMMIT"
fi
if git -C "$DIR" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "roboharness_rl.patch already applied in $DIR"
else
  if ! git -C "$DIR" apply --check "$PATCH" 2>/dev/null; then
    echo "Patch conflicts with checkout; use a clean checkout" >&2
    exit 1
  fi
  git -C "$DIR" apply --check "$PATCH"
  git -C "$DIR" apply "$PATCH"
  echo "roboharness_rl.patch applied in $DIR"
fi
"$VERL_PY" -m pip install --no-deps -e "$DIR"
