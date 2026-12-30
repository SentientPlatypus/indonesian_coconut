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
# V2e (staged): per-wheel suspension compression, contact normal and an 8-tick per-car trace, exposed through
# rg_v2e_cars only when INDOCOCO_V2E_OBS=1 / INDOCOCO_V2E_CHAIN=1. Applied on top of an already patched tree too
# (marker .v2e_patched); V2E_PATCH=0 skips it (V2d trees).
if [[ ${V2E_PATCH:-1} == 1 && ! -e $T/RocketGPU/.v2e_patched ]]; then
  git -C "$T/RocketGPU" apply --whitespace=nowarn "$P/rocketgpu-v2e.patch"
  echo "rocketgpu-v2e.patch $(sha256sum "$P/rocketgpu-v2e.patch" | cut -c1-12)" > "$T/RocketGPU/.v2e_patched"
  echo "applied rocketgpu-v2e.patch"
fi
# V2e link trigger, fork side: dash-macro helpers (link_trigger_enabled / link_candidate / link_jump) and the RLBot
# agent per-tick jump override + shadow-sim wheel side channel (rlgymppo-rlbot/src/v2e_rlbot.rs).
if [[ ${V2E_LINK_PATCH:-1} == 1 && ! -e $T/indococo-ppo/.v2e_link_patched ]]; then
  ( cd "$T/indococo-ppo" && patch -p1 --no-backup-if-mismatch < "$P/indococo-ppo-v2e-link.patch" ) || exit 1
  echo "indococo-ppo-v2e-link.patch $(sha256sum "$P/indococo-ppo-v2e-link.patch" | cut -c1-12)" > "$T/indococo-ppo/.v2e_link_patched"
  echo "applied indococo-ppo-v2e-link.patch"
fi
# RLBot agent: one decision / link-trigger evaluation per physics frame (RLBot can send a frame's packet twice at
# PacketSendRate=240; a repeat resends the same controls), offline parity accessors for `indococo-rlbot --parity`, and
# the opt-in control log (rlgymppo-rlbot/src/ctrl_log.rs). The patch grew after its first version: a tree marked with an
# older hash only matters for RLBot builds (training does not use rlgymppo-rlbot) and needs that crate re-patched.
dedup_mark=$T/indococo-ppo/.rlbot_frame_dedup_patched
if [[ -e $dedup_mark ]] && ! grep -q "$(sha256sum "$P/indococo-ppo-rlbot-frame-dedup.patch" | cut -c1-12)" "$dedup_mark"; then
  echo "WARNING: $dedup_mark is from an older indococo-ppo-rlbot-frame-dedup.patch; for RLBot builds move" \
       "third_party/indococo-ppo aside and rerun this script" >&2
fi
if [[ ${V2E_LINK_PATCH:-1} == 1 && ! -e $T/indococo-ppo/.rlbot_frame_dedup_patched ]]; then
  ( cd "$T/indococo-ppo" && patch -p1 --no-backup-if-mismatch < "$P/indococo-ppo-rlbot-frame-dedup.patch" ) || exit 1
  echo "indococo-ppo-rlbot-frame-dedup.patch $(sha256sum "$P/indococo-ppo-rlbot-frame-dedup.patch" | cut -c1-12)" > "$T/indococo-ppo/.rlbot_frame_dedup_patched"
  echo "applied indococo-ppo-rlbot-frame-dedup.patch"
fi
# V2e link trigger (INDOCOCO_V2E_LINK_TRIGGER=1): per-tick jump override inside the RocketGPU tick (CUDA + CPU paths).
if [[ ${V2E_LINK_PATCH:-1} == 1 && ! -e $T/RocketGPU/.v2e_link_patched ]]; then
  git -C "$T/RocketGPU" apply --whitespace=nowarn "$P/rocketgpu-v2e-link.patch"
  echo "rocketgpu-v2e-link.patch $(sha256sum "$P/rocketgpu-v2e-link.patch" | cut -c1-12)" > "$T/RocketGPU/.v2e_link_patched"
  echo "applied rocketgpu-v2e-link.patch"
fi
# V2f windowed link trigger (on top of the V2e link patches): the RocketGPU override arms a car only within 36 ticks
# (0.3 s) of a dash landing and passes a jump through while the flip is left; per-arena team mask
# (Arena::v2f_set_link_teams) for h2h; the fork's dash_macro::link_jump + RLBot LinkWindow mirror it. V2F_WINDOW_PATCH=0
# skips it (V2e trees).
if [[ ${V2E_LINK_PATCH:-1} == 1 && ${V2F_WINDOW_PATCH:-1} == 1 ]]; then
  if [[ ! -e $T/RocketGPU/.v2f_window_patched ]]; then
    git -C "$T/RocketGPU" apply --whitespace=nowarn "$P/rocketgpu-v2f-window.patch" || exit 1
    echo "rocketgpu-v2f-window.patch $(sha256sum "$P/rocketgpu-v2f-window.patch" | cut -c1-12)" > "$T/RocketGPU/.v2f_window_patched"
    echo "applied rocketgpu-v2f-window.patch"
  fi
  if [[ ! -e $T/indococo-ppo/.v2f_window_patched ]]; then
    ( cd "$T/indococo-ppo" && patch -p1 --no-backup-if-mismatch < "$P/indococo-ppo-v2f-window.patch" ) || exit 1
    echo "indococo-ppo-v2f-window.patch $(sha256sum "$P/indococo-ppo-v2f-window.patch" | cut -c1-12)" > "$T/indococo-ppo/.v2f_window_patched"
    echo "applied indococo-ppo-v2f-window.patch"
  fi
fi
# V2g Galactus defence drills: CriticExtraProvider::pre_physics hook (shared info state-sets the scripted attacker / ball
# before each step's physics; the rgpu batch backend re-uploads a dirty env). V2G_DRILL_PATCH=0 skips it.
if [[ ${V2G_DRILL_PATCH:-1} == 1 && ! -e $T/indococo-ppo/.v2g_drill_patched ]]; then
  ( cd "$T/indococo-ppo" && patch -p1 --no-backup-if-mismatch < "$P/indococo-ppo-v2g-drill-hook.patch" ) || exit 1
  echo "indococo-ppo-v2g-drill-hook.patch $(sha256sum "$P/indococo-ppo-v2g-drill-hook.patch" | cut -c1-12)" > "$T/indococo-ppo/.v2g_drill_patched"
  echo "applied indococo-ppo-v2g-drill-hook.patch"
fi
# Chain search (src/chain_search.rs): Arena::copy_state_from = Clone() into an existing arena of the same shape (FFI
# rg_arena_copy_state), so per-decision rollouts reuse scratch arenas instead of re-creating the simulator. Applied on
# top of the patched tree; CHAINSEARCH_PATCH=0 skips it.
if [[ ${CHAINSEARCH_PATCH:-1} == 1 && ! -e $T/RocketGPU/.chainsearch_patched ]]; then
  ( cd "$T/RocketGPU" && patch -p1 --no-backup-if-mismatch < "$P/rocketgpu-chainsearch.patch" ) || exit 1
  echo "rocketgpu-chainsearch.patch $(sha256sum "$P/rocketgpu-chainsearch.patch" | cut -c1-12)" > "$T/RocketGPU/.chainsearch_patched"
  echo "applied rocketgpu-chainsearch.patch"
fi
# Deploy chain search (src/deploy_search.rs, indococo-rlbot --chain-search): PpoBotConfig::tick_hook / TickHook, a
# per-physics-frame control override the RLBot agent calls with its shadow arena and car index (no hook = r5 behaviour).
# RLBot builds only (training does not use rlgymppo-rlbot); TICK_HOOK_PATCH=0 skips it.
if [[ ${TICK_HOOK_PATCH:-1} == 1 && ! -e $T/indococo-ppo/.rlbot_tick_hook_patched ]]; then
  ( cd "$T/indococo-ppo" && patch -p1 --no-backup-if-mismatch < "$P/indococo-ppo-rlbot-tick-hook.patch" ) || exit 1
  echo "indococo-ppo-rlbot-tick-hook.patch $(sha256sum "$P/indococo-ppo-rlbot-tick-hook.patch" | cut -c1-12)" > "$T/indococo-ppo/.rlbot_tick_hook_patched"
  echo "applied indococo-ppo-rlbot-tick-hook.patch"
fi
# V2i search distillation (src/distill.rs): rlgymppo::distill::Source hook; the learner adds a capped
# CE(pi(teacher obs), teacher action) per PPO mini-batch when a source is installed (no source = unchanged).
# V2I_DISTILL_PATCH=0 skips it.
if [[ ${V2I_DISTILL_PATCH:-1} == 1 && ! -e $T/indococo-ppo/.v2i_distill_patched ]]; then
  ( cd "$T/indococo-ppo" && patch -p1 --no-backup-if-mismatch < "$P/indococo-ppo-v2i-distill.patch" ) || exit 1
  echo "indococo-ppo-v2i-distill.patch $(sha256sum "$P/indococo-ppo-v2i-distill.patch" | cut -c1-12)" > "$T/indococo-ppo/.v2i_distill_patched"
  echo "applied indococo-ppo-v2i-distill.patch"
fi
# V2k-e rev 8 Titan re-press (src/repress.rs): rlgymppo::set_distill::SetSource hook; the learner adds capped target-set CE
# lines (Titan timing / planner / Titan direction) next to the V2i term. On top of the V2i patch; the crate needs it to build
# (src/repress.rs is compiled with the train feature even when [repress] is off).
if [[ ${V2I_DISTILL_PATCH:-1} == 1 && ! -e $T/indococo-ppo/.v2ke8_repress_patched ]]; then
  ( cd "$T/indococo-ppo" && patch -p1 --no-backup-if-mismatch < "$P/indococo-ppo-v2ke8-repress.patch" ) || exit 1
  echo "indococo-ppo-v2ke8-repress.patch $(sha256sum "$P/indococo-ppo-v2ke8-repress.patch" | cut -c1-12)" > "$T/indococo-ppo/.v2ke8_repress_patched"
  echo "applied indococo-ppo-v2ke8-repress.patch"
fi
# V2j: car z and up.z appended to the V2e per-tick trace (V2eTickSnap / RgV2eSnap), for the chain reward's upright and
# low-ceiling guards ([chain_dash] v2j_*). Needs the V2e patch; V2J_POSE_PATCH=0 skips it (the trace then reads z = up.z = 0,
# so leave the v2j guards off on such a tree).
if [[ ${V2E_PATCH:-1} == 1 && ${V2J_POSE_PATCH:-1} == 1 && ! -e $T/RocketGPU/.v2j_pose_patched ]]; then
  ( cd "$T/RocketGPU" && patch -p1 --no-backup-if-mismatch < "$P/rocketgpu-v2j-pose.patch" ) || exit 1
  echo "rocketgpu-v2j-pose.patch $(sha256sum "$P/rocketgpu-v2j-pose.patch" | cut -c1-12)" > "$T/RocketGPU/.v2j_pose_patched"
  echo "applied rocketgpu-v2j-pose.patch"
fi
# V2k: right.z, roll rate about forward, XY yaw slip and is_jumping appended to the V2e per-tick trace (V2eTickSnap / RgV2eSnap), for the
# chain reward's Titan roll-tilt touchdown, alternating-tilt link and hop-link terms ([chain_dash] v2k_*). On top of the V2j pose patch;
# V2K_ROLL_PATCH=0 skips it (the new trace fields then read 0: leave the v2k terms off on such a tree).
if [[ ${V2E_PATCH:-1} == 1 && ${V2J_POSE_PATCH:-1} == 1 && ${V2K_ROLL_PATCH:-1} == 1 && ! -e $T/RocketGPU/.v2k_roll_patched ]]; then
  ( cd "$T/RocketGPU" && patch -p1 --no-backup-if-mismatch < "$P/rocketgpu-v2k-roll.patch" ) || exit 1
  echo "rocketgpu-v2k-roll.patch $(sha256sum "$P/rocketgpu-v2k-roll.patch" | cut -c1-12)" > "$T/RocketGPU/.v2k_roll_patched"
  echo "applied rocketgpu-v2k-roll.patch"
fi
# deploy-r7 (fix51): RLBot agent keeps a running own-car air_time_since_jump for obs col 51, which the enricher
# sets to 1.25 once the packet dodge timeout is -1 after a dodge. RLBot builds only. AIRTIME_PATCH=0 skips it.
if [[ ${AIRTIME_PATCH:-1} == 1 && ! -e $T/indococo-ppo/.rlbot_airtime_patched ]]; then
  ( cd "$T/indococo-ppo" && patch -p1 --no-backup-if-mismatch < "$P/indococo-ppo-rlbot-airtime.patch" ) || exit 1
  echo "indococo-ppo-rlbot-airtime.patch $(sha256sum "$P/indococo-ppo-rlbot-airtime.patch" | cut -c1-12)" > "$T/indococo-ppo/.rlbot_airtime_patched"
  echo "applied indococo-ppo-rlbot-airtime.patch"
fi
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
