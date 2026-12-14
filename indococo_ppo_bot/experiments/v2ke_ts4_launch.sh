#!/usr/bin/env bash
# V2k-e launcher (TS4; Emmett's restart spec after V2k-d's H2H regression, 2026-12-14; STAGED: do not run until Gene approves the restart).
# = v2kd_ts4_launch.sh with: rewards / train v2ke_ts4, START_CK pinned to the V2k-c checkpoint V2k-d started from (v2kc_ts4/checkpoints/1797221072,
# 76,763.9M; actor + critic + its Adam states, no critic warm-up), predecessor policy_versions from v2kc_ts4 (versions <= START, so no V2k-d
# selves), keep_checkpoints 10, and a guard that $RUN resolves to /opt/dlami/nvme.
# RUN is a symlink to /opt/dlami/nvme/v2/v2ke_ts4 (create it first). Stop v2kd_ts4 (exact PID) first. Run inside tmux "v2ke_ts4":
#   tmux new -d -s v2ke_ts4 "bash ~/ippo_runs/v2ke_ts4/launch_v2ke_ts4.sh"
# The first run sets up $RUN (cfg copy, rendered train / reward tomls, kickoff drill bank, START_CK seeded at its own cumulative step count,
# frozen opponents, predecessor policy_versions, the binary); later runs resume from the newest checkpoint. The binary is the TS4 build
# (rocketgpu-v2k-roll.patch, TICK_SKIP = 4) of this commit's source (v2ke_src -> v2ke_tgt -> ts4_v2ke_bin).
# H2H gate (no auto-stop wired): experiments/v2ke_h2h_gate.sh <checkpoint> at each 50M save.
# shortcut: no mid-eval / auto-stop in the launcher, add it once the gate script has run by hand.
set -euo pipefail
RUN=${RUN:-/home/ubuntu/ippo_runs/v2ke_ts4}
SRC=${SRC:-/opt/dlami/nvme/v2/v2ke_src/indococo_ppo_bot}
BIN=${BIN:-/opt/dlami/nvme/v2/ts4_v2ke_bin/indococo-train}
PREV=${PREV:-/home/ubuntu/ippo_runs/v2kc_ts4}
START_CK=${START_CK:-$PREV/checkpoints/1797221072}
OPP_SRC=${OPP_SRC:-/home/ubuntu/ippo_runs/exp_V2h/opponents}
GAL_DIR=${GAL_DIR:-/home/ubuntu/eval_bots/galactus/rust}
ENV_SH=/opt/dlami/nvme/kwi45/src/env.sh
CUDA=/opt/dlami/nvme/kwi37/cuda128
MESH_REPO=/home/ubuntu/indonesian_coconut
die() { echo "v2ke_ts4: $*" >&2; exit 1; }

# root / is ~98% full: the run dir (10 kept saves, ~1.8G) must be on the NVMe volume
[[ $(readlink -f "$RUN") == /opt/dlami/nvme/* ]] || die "$RUN must resolve to /opt/dlami/nvme (mkdir -p /opt/dlami/nvme/v2/v2ke_ts4 && ln -s /opt/dlami/nvme/v2/v2ke_ts4 $RUN)"
mkdir -p "$RUN/logs" "$RUN/checkpoints"
if [[ -z $(ls -A "$RUN/checkpoints") ]]; then
  [[ -x $BIN ]] || die "no TS4 binary at $BIN"
  for f in actor.bpk critic.bpk stats.toml; do [[ -s $START_CK/$f ]] || die "START_CK $START_CK has no $f"; done
  START=${START:-$(sed -nE "s/^cumulative_timesteps = ([0-9]+).*/\\1/p" "$START_CK/stats.toml" | head -1)}
  [[ $START =~ ^[0-9]+$ ]] || die "no cumulative_timesteps in $START_CK/stats.toml"
  rm -rf "$RUN/cfg"; mkdir -p "$RUN/cfg" "$RUN/drill_bank" "$RUN/opponents/TM13" "$RUN/opponents/TM3_final"
  cp -r "$SRC/experiments" "$SRC/config" "$RUN/cfg/"
  cp "$SRC/assets/galactus_drill/kickoff_seeds.csv" "$SRC/assets/galactus_drill/kickoff_paths.csv" "$RUN/drill_bank/"
  sed "s#__RUN__#$RUN#g" "$SRC/experiments/train_v2ke_ts4.toml" > "$RUN/train_v2ke_ts4.toml"
  printf 'extends = "%s/cfg/experiments/v2ke_ts4.toml"\n[team]\nspirit_origin = %s.0\n' "$RUN" "$START" > "$RUN/rewards_v2ke_ts4.toml"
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
grep -qx 'gamma = 0.9975' "$RUN/train_v2ke_ts4.toml" || die "train toml is not the V2k-e TS4 one"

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
echo "$(date "+%F %T %Z") launching v2ke_ts4 (TS4 from ${START_CK:-?} at ${START:-?}, 1200M steps)" | tee -a "$RUN/logs/train.log"
cd "$MESH_REPO"
rc=0
nice -n 19 "$RUN/indococo-train" train "$RUN/train_v2ke_ts4.toml" >> "$RUN/logs/train.log" 2>&1 || rc=$?
echo "$(date "+%F %T %Z") v2ke_ts4 finished rc=$rc" | tee -a "$RUN/logs/train.log"
exit $rc
