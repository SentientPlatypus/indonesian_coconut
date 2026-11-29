#!/usr/bin/env bash
# KWI-34 centralized-critic A/B (EXPERIMENTS.md "KWI-34"). STAGED: do not run
# until TM14 has finished at 65,386.1M and its final ckpt is pushed (Gene,
# 2026-11-28). Refuses to start while any TM14 trainer is alive or its finals
# have not written DONE.
#
# Arms run one at a time (one heavy scratch GPU job), nice 19, from TM13
# 62,386.1M, TM14's train config (overlap on = library default) and the
# ORIGINAL pre-TM14b GCO reward (cfg/experiments/tm14.toml, no chain_dash):
#   A: 270-wide critic (extra_inputs = [])
#   B: extra_inputs = ["global_cars"] (critic 442 wide, widened zero-init)
# Each arm: 20M critic-only warm-up, then 300M PPO. Then evals per arm:
# Galactus 2v2/3v3 (GAL_GAMES, default 400), h2h vs start, and h2h B vs A.
# The h2h JSON carries pair800 / double commit / passes / no-challenger.
# LR: TM14's schedule holds until 64,386.1M, so both arms train at constant LR.
# shortcut: no SIGSTOP guard, because it only runs after TM14 ends; add the
# overlap-guard loop if another trainer ever runs beside it.
#
# Usage on EC2:  BIN=/opt/dlami/nvme/kwi34/indococo-train-kwi34-<rev> bash kwi34_ab.sh
set -euo pipefail
# libtorch runtime libs for every BIN call (train, widen, galactus-h2h, h2h); same torch as build.sh.
KWI34_TORCH=${KWI34_TORCH:-$(ls -d /opt/dlami/nvme/torch29/lib/python3*/site-packages/torch)}
export LD_LIBRARY_PATH=$KWI34_TORCH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# TM14's trainer env (team_launch_tm13.sh + tm_TM14.env OBS_PRED=1): 270-wide
# team+pred obs. Without these the binary falls back to the 92-wide 1v1 obs.
export INDOCOCO_OBS_EXT=1 INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
R=${R:-/home/ubuntu/ippo_runs}
W=${W:-/opt/dlami/nvme/kwi34}
BIN=${BIN:?set BIN to the kwi34 GPU binary}
START_CK=${START_CK:-$R/exp_TM13/checkpoints/1795863914}
TM14=$R/exp_TM14
# Pre-TM14b GCO reward. exp_TM14/tm_rewards.toml now extends tm14b.toml (chain_dash)
# since the TM14b cut, so it must NOT be copied; rebuild TM14's original file.
GCO_TOML=${GCO_TOML:-$TM14/cfg/experiments/tm14.toml}
MESH_REPO=${MESH_REPO:-/home/ubuntu/indonesian_coconut}
GAL_DIR=${GAL_DIR:-/home/ubuntu/eval_bots/galactus/rust}
GAL_GAMES=${GAL_GAMES:-400}; H2H_GAMES=${H2H_GAMES:-400}; EV_THREADS=${EV_THREADS:-8}
WARM=${WARM:-20000000}; PPO=${PPO:-300000000}
die() { echo "kwi34: $*" >&2; exit 1; }
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$W/ab.log"; }

# Gate: TM14 must be finished (no live trainer under exp_TM14, finals DONE).
[[ ${KWI34_FORCE:-0} == 1 ]] || {
  for p in /proc/[0-9]*; do
    c=$( { tr '\0' ' ' < "$p/cmdline"; } 2>/dev/null || true)  # pid may exit mid-scan
    [[ $c == *"$TM14/indococo-train"* ]] && die "TM14 trainer still alive (pid ${p#/proc/})"
  done
  [[ -e $R/tm14_final/DONE ]] || die "no $R/tm14_final/DONE yet (TM14 finals)"
}
[[ -s $START_CK/actor.bpk ]] || die "missing start $START_CK"
mkdir -p "$W"
# TM13 official-finals checkpoint step count (TM14's warm-up end was START0 + 20M).
START0=${START0:-62386100000}

write_rewards() { # $1 = arm dir; idempotent, also run on resume
  printf 'extends = "%s"\n[team]\nspirit_origin = %s.0\n' "$GCO_TOML" "$START0" > "$1/tm_rewards.toml"
  ! grep -q chain_dash "$1/tm_rewards.toml" "$GCO_TOML" || die "$1: reward has chain_dash (want pre-TM14b GCO)"
}

setup_arm() { # $1 = A|B
  local a=$1 X=$W/arm_$1
  [[ -s $GCO_TOML ]] || die "missing GCO reward $GCO_TOML"
  if [[ -e $X/checkpoints ]]; then
    write_rewards "$X"
    # widen-critic-extras src==dst used fs::copy onto itself and truncated actor.bpk to 0.
    local name; name=$(basename "$START_CK")
    if [[ ! -s $X/checkpoints/$name/actor.bpk ]]; then
      cp -p "$START_CK/actor.bpk" "$X/checkpoints/$name/actor.bpk"
      log "arm $a restored empty actor.bpk from START_CK"
    fi
    [[ -s $X/checkpoints/$name/actor.bpk ]] || die "arm $a actor.bpk still empty"
    log "arm $a exists, resuming (rewards -> $GCO_TOML)"
    return
  fi
  mkdir -p "$X/checkpoints" "$X/logs"
  local name; name=$(basename "$START_CK")
  cp -r "$START_CK" "$X/checkpoints/$name"
  if [[ $a == B ]]; then
    ( cd "$MESH_REPO" && CRITIC_EXTRA_INPUTS=global_cars nice -n 19 "$BIN" widen-critic-extras \
        "$X/checkpoints/$name" "$X/checkpoints/$name" ) > "$X/logs/widen_critic.log" 2>&1
    grep -q 'step0_max_abs_value_diff' "$X/logs/widen_critic.log" || die "widen-critic-extras failed"
    # in-place widen (src==dst) can truncate actor.bpk via fs::copy onto itself
    if [[ ! -s $X/checkpoints/$name/actor.bpk ]]; then
      cp -p "$START_CK/actor.bpk" "$X/checkpoints/$name/actor.bpk"
      log "arm $a restored actor.bpk after in-place widen"
    fi
    cmp -s "$START_CK/actor.bpk" "$X/checkpoints/$name/actor.bpk" || die "arm $a actor.bpk != START_CK"
  fi
  write_rewards "$X"
  local ex='[]'; [[ $a == B ]] && ex='["global_cars"]'
  local iters=$(( (WARM + PPO) / 300000 ))
  sed -e "s#$TM14/tm_rewards.toml#$X/tm_rewards.toml#" \
      -e "s#$TM14/checkpoints#$X/checkpoints#" \
      -e "s#^iterations = .*#iterations = $iters#" \
      -e "s#^critic_warmup_steps = .*#critic_warmup_steps = $((START0 + WARM))#" \
      -e "s#^extra_inputs = .*#extra_inputs = $ex#" \
      "$TM14/train_tm.toml" > "$X/train.toml"
  grep -qF "extra_inputs = $ex" "$X/train.toml" || die "arm $a: extra_inputs not set"
  ! grep -q exp_TM14/checkpoints "$X/train.toml" || die "arm $a still points at TM14 checkpoints"
}

arm_train_done() { # $1=A|B; true if last ckpt already ran WARM+PPO from START0
  local X=$W/arm_$1 ck ts
  ck="$X/checkpoints/$(ls "$X/checkpoints" 2>/dev/null | grep -E "^[0-9]+$" | sort -n | tail -1)"
  [[ -s $ck/actor.bpk && -f $ck/stats.toml ]] || return 1
  ts=$(awk -F" = " "/^cumulative_timesteps/{print \$2; exit}" "$ck/stats.toml")
  [[ -n ${ts:-} && $ts -ge $((START0 + WARM + PPO)) ]]
}

run_arm() {
  local X=$W/arm_$1
  if arm_train_done "$1"; then
    log "arm $1 already at target timesteps, skipping train"
    return
  fi
  local lastck; lastck=$(ls -d "$X"/checkpoints/[0-9]* | sort -n | tail -1)
  [[ -s $lastck/actor.bpk ]] || die "arm $1 actor.bpk empty, not training"
  log "arm $1 train start"
  ( cd "$MESH_REPO" && INDOCOCO_METRICS=$X/logs/metrics.jsonl nice -n 19 "$BIN" train "$X/train.toml" ) >> "$X/logs/train.log" 2>&1
  log "arm $1 train done: $(ls "$X/checkpoints" | grep -E '^[0-9]+$' | sort -n | tail -1)"
}
last_ck() { echo "$W/arm_$1/checkpoints/$(ls "$W/arm_$1/checkpoints" | grep -E '^[0-9]+$' | sort -n | tail -1)"; }

for a in A B; do setup_arm $a; run_arm $a; done
A=$(last_ck A); B=$(last_ck B); E=$W/evals; mkdir -p "$E"
for n in 2 3; do
  for a in A B; do
    ck=$(last_ck $a)
    ( cd "$MESH_REPO" && H2H_JITTER=1 INDOCOCO_TEAM_SIZE=$n nice -n 19 "$BIN" galactus-h2h "$ck" "$GAL_DIR" "$GAL_GAMES" "$EV_THREADS" ) > "$E/gal_${n}v${n}_$a.json"
    ( cd "$MESH_REPO" && INDOCOCO_TEAM_SIZE=$n H2H_REWARD_CONFIG="$W/arm_$a/tm_rewards.toml" nice -n 19 "$BIN" h2h "$ck" "$START_CK" "$H2H_GAMES" "$EV_THREADS" ) > "$E/h2h_vs_start_${n}v${n}_$a.json"
  done
  ( cd "$MESH_REPO" && INDOCOCO_TEAM_SIZE=$n H2H_REWARD_CONFIG="$W/arm_B/tm_rewards.toml" nice -n 19 "$BIN" h2h "$B" "$A" "$H2H_GAMES" "$EV_THREADS" ) > "$E/h2h_B_vs_A_${n}v${n}.json"
done
log "evals done in $E (value loss / EV: arm_*/checkpoints metrics + logs/train.log)"
touch "$W/DONE"
