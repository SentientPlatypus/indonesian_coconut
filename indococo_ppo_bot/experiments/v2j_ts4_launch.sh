#!/usr/bin/env bash
# V2j Step 2 launcher (TS6 -> TS4 from v2j_ts6 75,441.2M ck 1797143865; Emmett signed off, Gene "keep it training until I wake up"
# 2026-12-13). RUN is a symlink to /opt/dlami/nvme/v2/v2j_ts4 (root / has ~11 GiB free). Run inside tmux "v2j_ts4":
#   tmux new -d -s v2j_ts4 "bash ~/ippo_runs/v2j_ts4/launch_v2j_ts4.sh"
# Same flow as v2j_ts6_launch.sh: first run sets up $RUN (cfg copy, rendered train / reward tomls, kickoff drill bank, START_CK seeded at START steps,
# frozen opponents, TS4 binary); later runs resume from the newest checkpoint. Single process, no chunk loop / mid-eval.
# shortcut: no mid-eval / gates (v2g_launch.sh has them), add them if V2j Step 2 needs them.
set -euo pipefail
RUN=${RUN:-/home/ubuntu/ippo_runs/v2j_ts4}
SRC=${SRC:-/opt/dlami/nvme/v2/v2j_src/indococo_ppo_bot}
BIN=${BIN:-/opt/dlami/nvme/v2/ts4_bin/indococo-train}
START_CK=${START_CK:-/home/ubuntu/ippo_runs/v2j_ts6/checkpoints/1797143865}
START=${START:-75441200000}
OPP_SRC=${OPP_SRC:-/home/ubuntu/ippo_runs/exp_V2h/opponents}
GAL_DIR=${GAL_DIR:-/home/ubuntu/eval_bots/galactus/rust}
ENV_SH=/opt/dlami/nvme/kwi45/src/env.sh
CUDA=/opt/dlami/nvme/kwi37/cuda128
MESH_REPO=/home/ubuntu/indonesian_coconut
die() { echo "v2j_ts4: $*" >&2; exit 1; }

mkdir -p "$RUN/logs" "$RUN/checkpoints"
if [[ -z $(ls -A "$RUN/checkpoints") ]]; then
  [[ -x $BIN ]] || die "no TS4 binary at $BIN"
  for f in actor.bpk critic.bpk stats.toml; do [[ -s $START_CK/$f ]] || die "START_CK $START_CK has no $f"; done
  rm -rf "$RUN/cfg"; mkdir -p "$RUN/cfg" "$RUN/drill_bank" "$RUN/opponents/TM13" "$RUN/opponents/TM3_final"
  cp -r "$SRC/experiments" "$SRC/config" "$RUN/cfg/"
  cp "$SRC/assets/galactus_drill/kickoff_seeds.csv" "$SRC/assets/galactus_drill/kickoff_paths.csv" "$RUN/drill_bank/"
  sed "s#__RUN__#$RUN#g" "$SRC/experiments/train_v2j_ts4.toml" > "$RUN/train_v2j_ts4.toml"
  printf 'extends = "%s/cfg/experiments/v2j_ts4.toml"\n[team]\nspirit_origin = %s.0\n' "$RUN" "$START" > "$RUN/rewards_v2j_ts4.toml"
  INIT=$(( $(date +%s) - 60 ))
  mkdir -p "$RUN/checkpoints/$INIT"; cp "$START_CK/actor.bpk" "$START_CK/critic.bpk" "$RUN/checkpoints/$INIT/"
  sed -E "s/^cumulative_timesteps = .*/cumulative_timesteps = $START/" "$START_CK/stats.toml" > "$RUN/checkpoints/$INIT/stats.toml"
  cp "$OPP_SRC/TM13/actor.bpk" "$RUN/opponents/TM13/"; cp "$OPP_SRC/TM3_final/actor.bpk" "$RUN/opponents/TM3_final/"
  cp "$BIN" "$RUN/indococo-train"
  echo "$START_CK $START" > "$RUN/START"
fi
grep -qx 'gamma = 0.9975' "$RUN/train_v2j_ts4.toml" || die "train toml is not the V2j TS4 one"

source "$ENV_SH"
export LD_LIBRARY_PATH="$CUDA/lib64:${LD_LIBRARY_PATH:-}"
export RLGYMPPO_SIM_BACKEND=rocketgpu_cuda RLGYMPPO_RGPU=1
export KWI45_SHARE_MESH=1 KWI47_NOLOCK=1 KWI47_PIN=1 KWI47_ONE_GROUP=1 KWI47_STREAM=1 KWI47_NOEVENTS=1
export INDOCOCO_V2E_OBS=0 INDOCOCO_V2E_LINK_TRIGGER=0 INDOCOCO_V2E_CHAIN=1 INDOCOCO_GALACTUS_DIR="$GAL_DIR"
export INDOCOCO_OBS_EXT=1 INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1 INDOCOCO_OBS_WHEELS=1
export RLGYMPPO_DASH_MACRO=1 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
export INDOCOCO_METRICS="$RUN/logs/metrics.jsonl"
unset RIPPLE_WEIGHT RLGYMPPO_CARL RLGYMPPO_KL_ANCHOR RLGYMPPO_KL_ANCHOR_COEF

echo "$(date "+%F %T %Z") launching v2j_ts4 (TS4 from v2j_ts6 $START, 1200M steps)" | tee -a "$RUN/logs/train.log"
cd "$MESH_REPO"
rc=0
nice -n 19 "$RUN/indococo-train" train "$RUN/train_v2j_ts4.toml" >> "$RUN/logs/train.log" 2>&1 || rc=$?
echo "$(date "+%F %T %Z") v2j_ts4 finished rc=$rc" | tee -a "$RUN/logs/train.log"
exit $rc
