#!/usr/bin/env bash
# V2k-d launcher (TS4, V2k-c + dodge-only link base x12.0 sized so a dodge-only link pays ~3x an entry, chain-length ramp; hot restart from v2kc_ts4, Gene approved, 2026-12-13).
# RUN is a symlink to /opt/dlami/nvme/v2/v2kd_ts4 (root / is nearly full). Run inside tmux "v2kd_ts4":
#   tmux new -d -s v2kd_ts4 "bash ~/ippo_runs/v2kd_ts4/launch_v2kd_ts4.sh"
# Same flow as v2k_ts4_launch.sh: the first run sets up $RUN (cfg copy, rendered train / reward tomls, kickoff drill bank, START_CK seeded
# at its own cumulative step count, frozen opponents, predecessor policy_versions, V2k-c TS4 binary); later runs resume from the newest
# checkpoint. START_CK defaults to the newest v2kc_ts4 checkpoint (actor + critic + its optimizer states when saved, no critic warm-up);
# stop v2kc_ts4 (exact PID) right after a 50M save first, so the seed is final. The binary is
# the V2k TS4 build (rocketgpu-v2k-roll.patch, TICK_SKIP = 4) of this commit's source.
# shortcut: no mid-eval / gates (v2g_launch.sh has them), add them if V2k-c needs them.
set -euo pipefail
RUN=${RUN:-/home/ubuntu/ippo_runs/v2kd_ts4}
SRC=${SRC:-/opt/dlami/nvme/v2/v2kd_src/indococo_ppo_bot}
BIN=${BIN:-/opt/dlami/nvme/v2/ts4_v2kd_bin/indococo-train}
PREV=${PREV:-/home/ubuntu/ippo_runs/v2kc_ts4}
START_CK=${START_CK:-$PREV/checkpoints/$(ls -1 "$PREV/checkpoints" | grep -E '^[0-9]+$' | sort -n | tail -1)}
OPP_SRC=${OPP_SRC:-/home/ubuntu/ippo_runs/exp_V2h/opponents}
GAL_DIR=${GAL_DIR:-/home/ubuntu/eval_bots/galactus/rust}
ENV_SH=/opt/dlami/nvme/kwi45/src/env.sh
CUDA=/opt/dlami/nvme/kwi37/cuda128
MESH_REPO=/home/ubuntu/indonesian_coconut
die() { echo "v2kd_ts4: $*" >&2; exit 1; }

mkdir -p "$RUN/logs" "$RUN/checkpoints"
if [[ -z $(ls -A "$RUN/checkpoints") ]]; then
  [[ -x $BIN ]] || die "no TS4 binary at $BIN"
  for f in actor.bpk critic.bpk stats.toml; do [[ -s $START_CK/$f ]] || die "START_CK $START_CK has no $f"; done
  START=${START:-$(sed -nE "s/^cumulative_timesteps = ([0-9]+).*/\\1/p" "$START_CK/stats.toml" | head -1)}
  [[ $START =~ ^[0-9]+$ ]] || die "no cumulative_timesteps in $START_CK/stats.toml"
  rm -rf "$RUN/cfg"; mkdir -p "$RUN/cfg" "$RUN/drill_bank" "$RUN/opponents/TM13" "$RUN/opponents/TM3_final"
  cp -r "$SRC/experiments" "$SRC/config" "$RUN/cfg/"
  cp "$SRC/assets/galactus_drill/kickoff_seeds.csv" "$SRC/assets/galactus_drill/kickoff_paths.csv" "$RUN/drill_bank/"
  sed "s#__RUN__#$RUN#g" "$SRC/experiments/train_v2kd_ts4.toml" > "$RUN/train_v2kd_ts4.toml"
  printf 'extends = "%s/cfg/experiments/v2kd_ts4.toml"\n[team]\nspirit_origin = %s.0\n' "$RUN" "$START" > "$RUN/rewards_v2kd_ts4.toml"
  INIT=$(( $(date +%s) - 60 ))
  mkdir -p "$RUN/checkpoints/$INIT"; cp "$START_CK/actor.bpk" "$START_CK/critic.bpk" "$RUN/checkpoints/$INIT/"
  # V2k-c: a reward-only change mid-run keeps the Adam states (the seed save has them; a fresh-optimizer seed has none)
  for f in policy_optimizer.bpk value_optimizer.bpk shared_head_optimizer.bpk; do if [[ -s $START_CK/$f ]]; then cp "$START_CK/$f" "$RUN/checkpoints/$INIT/"; fi; done
  sed -E "s/^cumulative_timesteps = .*/cumulative_timesteps = $START/" "$START_CK/stats.toml" > "$RUN/checkpoints/$INIT/stats.toml"
  cp "$OPP_SRC/TM13/actor.bpk" "$RUN/opponents/TM13/"; cp "$OPP_SRC/TM3_final/actor.bpk" "$RUN/opponents/TM3_final/"
  # past-version opponents: without them every opponent rollout is TM13 / TM3_final (live-Galactus drills, ~6k SPS) until the first
  # 250M-step version is saved; the predecessor's versions (<= START) are loaded at start (self_play.rs load_versions).
  [[ -d $PREV/checkpoints/policy_versions ]] && cp -r "$PREV/checkpoints/policy_versions" "$RUN/checkpoints/"
  cp "$BIN" "$RUN/indococo-train"
  echo "$START_CK $START" > "$RUN/START"
fi
grep -qx 'gamma = 0.9975' "$RUN/train_v2kd_ts4.toml" || die "train toml is not the V2k-d TS4 one"

source "$ENV_SH"
export LD_LIBRARY_PATH="$CUDA/lib64:${LD_LIBRARY_PATH:-}"
export RLGYMPPO_SIM_BACKEND=rocketgpu_cuda RLGYMPPO_RGPU=1
export KWI45_SHARE_MESH=1 KWI47_NOLOCK=1 KWI47_PIN=1 KWI47_ONE_GROUP=1 KWI47_STREAM=1 KWI47_NOEVENTS=1
export INDOCOCO_V2E_OBS=0 INDOCOCO_V2E_LINK_TRIGGER=0 INDOCOCO_V2E_CHAIN=1 INDOCOCO_GALACTUS_DIR="$GAL_DIR"
export INDOCOCO_OBS_EXT=1 INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1 INDOCOCO_OBS_WHEELS=1
export RLGYMPPO_DASH_MACRO=1 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
export INDOCOCO_METRICS="$RUN/logs/metrics.jsonl"
unset RIPPLE_WEIGHT RLGYMPPO_CARL RLGYMPPO_KL_ANCHOR RLGYMPPO_KL_ANCHOR_COEF

# resume: START_CK / START of the first launch are in $RUN/START
read -r START_CK START < "$RUN/START" 2>/dev/null || true
echo "$(date "+%F %T %Z") launching v2kd_ts4 (TS4 from ${START_CK:-?} at ${START:-?}, 1200M steps)" | tee -a "$RUN/logs/train.log"
cd "$MESH_REPO"
rc=0
nice -n 19 "$RUN/indococo-train" train "$RUN/train_v2kd_ts4.toml" >> "$RUN/logs/train.log" 2>&1 || rc=$?
echo "$(date "+%F %T %Z") v2kd_ts4 finished rc=$rc" | tee -a "$RUN/logs/train.log"
exit $rc
