#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$ROOT/third_party/cutlass}"
SHA="39443ce4b67b"
if [ -d "$DEST/.git" ]; then
  echo "CUTLASS already present at $DEST"
  git -C "$DEST" rev-parse --short HEAD
  exit 0
fi
mkdir -p "$(dirname "$DEST")"
git clone --filter=blob:none --no-checkout https://github.com/NVIDIA/cutlass.git "$DEST"
git -C "$DEST" sparse-checkout init --cone
git -C "$DEST" sparse-checkout set include
git -C "$DEST" checkout "$SHA"
echo "Fetched CUTLASS headers at $(git -C "$DEST" rev-parse HEAD) -> $DEST"
