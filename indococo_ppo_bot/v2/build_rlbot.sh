#!/usr/bin/env bash
# Build indococo-rlbot against stock RocketSim (vendor/rocketsim), not RocketGPU.
# The workspace Cargo.toml always patches crates-io rocketsim to RocketGPU for training;
# rlbot-rocketsim 0.2.1 needs the stock 0.3.3 API (ArenaState, etc.). This script
# retargets that one patch for the build, then restores Cargo.toml.
#
# Usage:
#   v2/build_rlbot.sh
#   rustup target add x86_64-pc-windows-gnullvm
#   CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER=x86_64-w64-mingw32-clang \
#     v2/build_rlbot.sh --target x86_64-pc-windows-gnullvm
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
BAK="$(mktemp)"
cp Cargo.toml "$BAK"
cleanup() { cp "$BAK" Cargo.toml; rm -f "$BAK"; }
trap cleanup EXIT
sed -i 's|rocketsim = { path = "third_party/RocketGPU/rust" }|rocketsim = { path = "vendor/rocketsim" }|' Cargo.toml
if ! grep -q 'path = "vendor/rocketsim"' Cargo.toml; then
  echo "build_rlbot.sh: failed to retarget the rocketsim patch" >&2
  exit 1
fi
# Build stamp printed in the pack's start-up line: commit, +dirty if indococo_ppo_bot/ has changes (the retarget
# above and Cargo.lock churn excluded), build time (UTC).
dirty=""; git diff --quiet HEAD -- . ':!Cargo.toml' ':!Cargo.lock' 2>/dev/null || dirty="+dirty"
export INDOCOCO_BUILD_GIT="${INDOCOCO_BUILD_GIT:-$(git rev-parse --short HEAD 2>/dev/null || echo unknown)${dirty}@$(date -u +%Y%m%dT%H%MZ)}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/indococo-rlbot-target}"
cargo build --profile dist --features rlbot --bin indococo-rlbot "$@"
# Locate the built binary (host or --target).
bin=""
for cand in \
  "$CARGO_TARGET_DIR/dist/indococo-rlbot" \
  "$CARGO_TARGET_DIR/dist/indococo-rlbot.exe" \
  "$CARGO_TARGET_DIR"/*/dist/indococo-rlbot \
  "$CARGO_TARGET_DIR"/*/dist/indococo-rlbot.exe
do
  if [[ -f "$cand" ]]; then
    # Prefer the most recently written match.
    if [[ -z "$bin" || "$cand" -nt "$bin" ]]; then
      bin=$cand
    fi
  fi
done
if [[ -n "$bin" ]]; then
  echo "built $bin"
  ls -l "$bin"
  echo "copy into ../rlbot_indococo_ppo/ to refresh the pack"
else
  echo "build finished but the binary was not found under $CARGO_TARGET_DIR" >&2
  exit 1
fi
