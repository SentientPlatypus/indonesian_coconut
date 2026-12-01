#!/usr/bin/env bash
# V2 -> V2b cut-over at the next chunk boundary (EXPERIMENTS.md "V2b"). STAGED, run only after Gene's OK:
#   nohup setsid bash $C2/experiments/v2_cutover.sh LAUNCHER_PID TRAINER_PID > $X/logs/cutover.log 2>&1 &
#   (DRY=1: check the preconditions and print the plan, change nothing.)
# 1. waits for TRAINER_PID (the chunk's trainer) to exit and logs/mid.jsonl to grow (that chunk's h2h is recorded),
# 2. kills LAUNCHER_PID and the trainer it just started for the next chunk (exact PIDs, before any save),
# 3. checks the latest checkpoint is complete, disks >= MIN_FREE_GB,
# 4. copies the V2b binaries / configs next to the run (new names; the V2 ones stay), GPU smoke (2 iterations into a
#    scratch checkpoint dir), 5. resumes the run in tmux v2b with the V2b launcher knobs.
# Never touches BEST / team_best / rlbot_submission / 1v1-3v3.pt; never deletes.
set -u
LP=${1:?launcher pid}; TP=${2:?trainer pid}
R=${R:-/home/ubuntu/ippo_runs}; X=${X:-$R/exp_V2}
C2=${C2:-/home/ubuntu/v2b/src/indococo_ppo_bot}                   # V2b source copy (configs + launcher)
B2=${B2:-/home/ubuntu/v2b/target_cuda/release/indococo-train}      # V2b cuda build
BE2=${BE2:-/home/ubuntu/v2b/target_cpu/release/indococo-train}     # V2b cpu build (evals)
MESH_REPO=${MESH_REPO:-/home/ubuntu/indonesian_coconut}
ENV_SH=${ENV_SH:-/opt/dlami/nvme/kwi45/src/env.sh}; CUDA=${CUDA:-/opt/dlami/nvme/kwi37/cuda128}
MIN_FREE_GB=${MIN_FREE_GB:-20}; DRY=${DRY:-0}
log() { echo "$(date '+%F %T %Z') cutover: $*" | tee -a $X/logs/train.log; }
die() { log "FATAL: $*"; exit 1; }
args() { tr '\0' ' ' < /proc/$1/cmdline 2>/dev/null; }
free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }
latest() { ls $X/checkpoints | grep -E '^[0-9]+$' | sort -n | tail -1; }
[[ $(args $LP) == *v2_launch.sh* ]] || die "$LP is not the V2 launcher: $(args $LP)"
[[ $(args $TP) == *"$X/indococo-train train"* ]] || die "$TP is not the V2 trainer: $(args $TP)"
for f in $B2 $BE2; do [[ -x $f ]] || die "missing $f"; done
for f in experiments/v2_launch.sh experiments/train_v2b.toml experiments/v2b.toml experiments/v2.toml; do [[ -s $C2/$f ]] || die "missing $C2/$f"; done
for d in / /opt/dlami/nvme; do f=$(free_gb $d); (( f >= MIN_FREE_GB )) || die "low disk: $d ${f}G"; done
log "plan: wait for $TP + mid.jsonl, kill $LP + next trainer, smoke $B2, resume in tmux v2b (DRY=$DRY)"
(( DRY )) && exit 0
mid0=$(wc -l < $X/logs/mid.jsonl)
while kill -0 $TP 2>/dev/null; do sleep 20; done
log "trainer $TP exited; waiting for the chunk h2h"
while (( $(wc -l < $X/logs/mid.jsonl) <= mid0 )); do kill -0 $LP 2>/dev/null || die "launcher $LP exited early"; sleep 2; done
kill $LP; log "killed launcher $LP after mid.jsonl line $((mid0 + 1))"
sleep 10
for p in $(ps -eo pid=); do
  [[ $p != "$TP" && $(args $p) == *"$X/indococo-train train"* ]] && { kill $p; log "killed next-chunk trainer $p"; }
done
sleep 10
for p in $(ps -eo pid=); do [[ $(args $p) == *"$X/indococo-train "* ]] && die "V2 process $p still running"; done
ck=$X/checkpoints/$(latest)
for f in actor.bpk critic.bpk stats.toml; do [[ -s $ck/$f ]] || die "incomplete checkpoint $ck ($f)"; done
log "resume checkpoint $ck"
cp $B2 $X/indococo-train-v2b; cp $BE2 $X/indococo-train-eval-v2b
mkdir -p $X/cfg_v2b; cp -r $C2/experiments $C2/config $X/cfg_v2b/; cp $C2/experiments/v2_launch.sh $X/v2b_launch.sh
# GPU smoke: same flags as the launcher, 2 iterations from a copy of the resume checkpoint, scratch dir only.
S=$X/smoke_v2b; mkdir -p $S/checkpoints/$(basename $ck); cp $ck/* $S/checkpoints/$(basename $ck)/
read _ START0 < $X/START
sed -e "s|@RUN@|$X|g" -e "s|@ITERATIONS@|2|" -e "s|@WARM@|0|" -e "s|@HOLD@|$((START0 + 4000000000))|" -e "s|@KEEP@|2|" \
    -e "s|^checkpoints = .*|checkpoints = \"$S/checkpoints\"|" -e "s|^save_every = .*|save_every = 1_000_000_000_000|" \
    $X/cfg_v2b/experiments/train_v2b.toml > $S/train.toml
printf 'extends = "%s"\n[team]\nspirit_origin = %s.0\n' "$X/cfg_v2b/experiments/v2b.toml" "$START0" > $S/rewards.toml
sed -i "s|^reward_config = .*|reward_config = \"$S/rewards.toml\"|" $S/train.toml
( source "$ENV_SH"; export LD_LIBRARY_PATH=$CUDA/lib64:$LD_LIBRARY_PATH
  export INDOCOCO_OBS_EXT=1 INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 INDOCOCO_METRICS=$S/metrics.jsonl
  export RLGYMPPO_SIM_BACKEND=rocketgpu_cuda RLGYMPPO_RGPU=1 KWI45_SHARE_MESH=1 KWI47_NOLOCK=1 KWI47_PIN=1 KWI47_ONE_GROUP=1 KWI47_STREAM=1 KWI47_NOEVENTS=1
  cd "$MESH_REPO" && timeout 1200 nice -n 19 $X/indococo-train-v2b train $S/train.toml ) > $S/smoke.log 2>&1
rc=$?; (( rc == 0 )) || die "V2b GPU smoke failed rc=$rc (see $S/smoke.log); V2 NOT resumed, restart tmux v2 by hand"
grep -q 'dash_macro=true obs_wheels=true' $S/smoke.log || die "smoke did not enable the macro"
log "smoke ok: $(grep -c 'rgpu dash macro steps' $S/smoke.log) report lines; resuming as V2b"
tmux new -d -s v2b "CFG=$X/cfg_v2b TRAIN_TMPL=train_v2b.toml REWARD_TMPL=v2b.toml B_RUN=$X/indococo-train-v2b BE_RUN=$X/indococo-train-eval-v2b bash $X/v2b_launch.sh"
log "V2b launched in tmux v2b"
