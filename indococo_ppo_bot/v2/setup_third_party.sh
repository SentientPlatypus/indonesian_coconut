#!/usr/bin/env bash
# V2 third-party sources for indococo_ppo_bot (run once from anywhere; idempotent, never deletes):
#   third_party/indococo-ppo   SentientPlatypus/indococo-ppo @ 6e5866a + patches/indococo-ppo.patch
#   third_party/RocketGPU      thecosmicskye/RocketGPU @ 506bb8a (1.4.1, MIT) + patches/rocketgpu.patch
#   third_party/rocketsim_cpu  vendor/rocketsim renamed (package + lib name), for the kwi45_cpu_pred feature
# The patches are the KWI-45..48 scratch work (RocketGPU batch backend, KWI-47 optimized CUDA shim, KWI-48 full-GPU
# obs/rewards) plus V2's KL anchor; see README.md "Simulator backends". Sources: FORK_URL / RGPU_URL override.
set -euo pipefail
B=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)        # indococo_ppo_bot/
T=$B/third_party; P=$B/v2/patches
FORK_URL=${FORK_URL:-https://github.com/SentientPlatypus/indococo-ppo}
RGPU_URL=${RGPU_URL:-https://github.com/thecosmicskye/RocketGPU}
mkdir -p "$T"
get() {  # dir url rev patch
  local d=$T/$1
  if [[ -e $d/.v2_patched ]]; then echo "have $1"; return; fi
  [[ -e $d ]] && { echo "$d exists but is not marked patched; move it aside and rerun" >&2; exit 1; }
  git clone -q "$2" "$d" && git -C "$d" checkout -q "$3"
  git -C "$d" apply --whitespace=nowarn "$4"
  echo "$3 + $(basename "$4") $(sha256sum "$4" | cut -c1-12)" > "$d/.v2_patched"
  echo "set up $1"
}
get indococo-ppo "$FORK_URL" 6e5866a1de51111d82dea27f92165b5e15a076b8 "$P/indococo-ppo.patch"
get RocketGPU "$RGPU_URL" 506bb8ab02909beedaab4cf6e510e1b59254e197 "$P/rocketgpu.patch"
if [[ ! -e $T/rocketsim_cpu/Cargo.toml ]]; then
  cp -r "$B/vendor/rocketsim" "$T/rocketsim_cpu"
  python3 - "$T/rocketsim_cpu/Cargo.toml" <<'PY'
import re, sys
p = sys.argv[1]; t = open(p).read()
t = t.replace('name = "rocketsim"', 'name = "rocketsim_cpu"')
t = re.sub(r'\n\[\[example\]\]\nname = "[^"]+"\npath = "[^"]+"\n', '\n', t)   # examples import `rocketsim`
open(p, 'w').write(t)
PY
  echo "set up rocketsim_cpu"
fi
