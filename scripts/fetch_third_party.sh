#!/usr/bin/env bash
# Fetch pinned upstream references into $THIRD_PARTY_ROOT (default: ./third_party).
# GitHub is not directly reachable from every machine; set GIT_MIRROR to a proxy prefix
# such as https://ghproxy.net/ if needed.
set -euo pipefail

ROOT="${THIRD_PARTY_ROOT:-$(cd "$(dirname "$0")/.." && pwd)/third_party}"
MIRROR="${GIT_MIRROR:-}"
mkdir -p "$ROOT"

fetch_pinned() {
  local name="$1" url="$2" sha="$3"
  if [ -d "$ROOT/$name/.git" ]; then
    echo "[skip] $name already present"
    return
  fi
  echo "[fetch] $name @ $sha"
  git init -q "$ROOT/$name"
  git -C "$ROOT/$name" remote add origin "${MIRROR}${url}"
  git -C "$ROOT/$name" fetch -q --depth 1 origin "$sha"
  git -C "$ROOT/$name" checkout -q FETCH_HEAD
}

# Task / environment format reference only (never executed).
fetch_pinned tau2-bench https://github.com/sierra-research/tau2-bench \
  768f3d8fe8528b4f32a5096f9ed008ae50f48ead

echo "done -> $ROOT"
