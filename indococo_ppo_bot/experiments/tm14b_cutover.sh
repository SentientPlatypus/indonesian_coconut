#!/usr/bin/env bash
# TM14 -> TM14b in-place cut-over (EXPERIMENTS.md "TM14b"; Gene's OK
# 2026-11-28: "Just GCO and chain dash reward"). Same RUN=TM14 / exp_TM14 /
# END / tm14_final DONE; new binary at a NEW path, reward tm14b.toml, ASYNC=1.
#   LAUNCHER=<pid of "bash .../code_tm14/.../team_launch_tm13.sh"> BIN=<tm14b bin> \
#   SRC=<dir with experiments/{team_launch_tm13.sh,tm_TM14b.env,tm14b.toml}> bash tm14b_cutover.sh
# 1. Waits for TM14's next checkpoint save ("Saved optimizer states"). If the
#    trainer is still running then, stops the launcher and the trainer by exact
#    PID (never pkill -f). If the save was a chunk end (trainer exited, mids
#    running), waits for the next chunk's trainer and stops it right after its
#    start (before any save). tmux indococo / ippo_1v1 / tm14 are not touched.
# 2. Stages code_tm14b (copy of code_tm14 + the three files), copies
#    tm14b.toml into exp_TM14/cfg/experiments and the binary to
#    exp_TM14/indococo-train-tm14b/indococo-train (new paths; nothing is
#    overwritten or deleted), writes exp_TM14/TM14B_CUT.
# 3. Starts tmux tm14b: the same launcher resumes from the latest checkpoint.
set -u
R=/home/ubuntu/ippo_runs; X=$R/exp_TM14; C0=$R/code_tm14/indococo_ppo_bot; C=$R/code_tm14b/indococo_ppo_bot
LAUNCHER=${LAUNCHER:?}; BIN=${BIN:?}; SRC=${SRC:?}
BRUN=$X/indococo-train-tm14b/indococo-train
log() { echo "$(date '+%F %T %Z') $*"; }
die() { log "FATAL: $*"; exit 1; }
[[ -x $BIN ]] || die "no $BIN"
for f in team_launch_tm13.sh tm_TM14b.env tm14b.toml; do [[ -s $SRC/experiments/$f ]] || die "no $SRC/experiments/$f"; done
[[ -e $R/code_tm14b || -e $X/cfg/experiments/tm14b.toml || -e $BRUN || -e $X/TM14B_CUT ]] && die "TM14b already staged"
tmux has-session -t tm14b 2>/dev/null && die "tmux tm14b exists"
cmd=$(tr '\0' ' ' < /proc/$LAUNCHER/cmdline 2>/dev/null) || die "launcher $LAUNCHER gone"
[[ $cmd == "bash $C0/experiments/team_launch_tm13.sh "* ]] || die "pid $LAUNCHER is not the TM14 launcher: $cmd"
tr '\0' '\n' < /proc/$LAUNCHER/environ | grep -qx 'RUN=TM14' || die "launcher env is not RUN=TM14"
desc() { local p; for p in $(ps -o pid= --ppid $1); do echo $p; desc $p; done; }
trainer() { local p; for p in $(desc $LAUNCHER); do [[ $(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null) == "$X/indococo-train train "* ]] && echo $p; done; }
stop_pid() { kill -TERM $1 2>/dev/null; for _ in $(seq 60); do kill -0 $1 2>/dev/null || return 0; sleep 1; done; log "pid $1 ignored TERM; KILL"; kill -KILL $1 2>/dev/null; sleep 2; }
L=$X/logs/train.log; n0=$(grep -c 'Saved optimizer states' $L)
log "waiting for a new TM14 checkpoint save (seen $n0); trainer=$(trainer)"
while (( $(grep -c 'Saved optimizer states' $L) <= n0 )); do kill -0 $LAUNCHER 2>/dev/null || die "launcher exited"; sleep 5; done
sleep 3
TP=$(trainer)
if [[ -z $TP ]]; then
  log "save was a chunk end; waiting for the next chunk's trainer (mids first)"
  while [[ -z $(trainer) ]]; do kill -0 $LAUNCHER 2>/dev/null || die "launcher exited"; sleep 2; done
  TP=$(trainer); log "next chunk trainer $TP started; stopping it before its first save"
fi
log "stopping TM14 launcher $LAUNCHER then trainer $TP (exact PIDs)"
stop_pid $LAUNCHER; stop_pid $TP
sleep 3
left=$(trainer 2>/dev/null); [[ -z $left ]] || die "trainer still alive: $left"
kill -0 $LAUNCHER 2>/dev/null && die "launcher still alive"
CK=$X/checkpoints/$(ls $X/checkpoints | grep -E '^[0-9]+$' | sort -n | tail -1)
[[ -s $CK/actor.bpk && -s $CK/critic.bpk && -s $CK/stats.toml ]] || die "latest checkpoint $CK incomplete; not relaunching"
N=$(sed -nE 's/^cumulative_timesteps = ([0-9]+)/\1/p' $CK/stats.toml)
log "TM14 latest $CK ($N)"
cp -a $R/code_tm14 $R/code_tm14b
cp $SRC/experiments/team_launch_tm13.sh $SRC/experiments/tm_TM14b.env $SRC/experiments/tm14b.toml $SRC/experiments/tm14b_cutover.sh $C/experiments/
echo "$(cat $R/code_tm14/SHA)+tm14b:${TM14B_SHA:-?}" > $R/code_tm14b/SHA
cp $SRC/experiments/tm14b.toml $X/cfg/experiments/tm14b.toml
mkdir -p $(dirname $BRUN); cp -a $BIN $BRUN
echo "TM14 -> TM14b at $N ($CK) on $(date -u +%FT%TZ); bin $BIN; reward tm14b.toml; ASYNC=1" > $X/TM14B_CUT
read START_CK0 _ _ < $X/START
tmux new-session -d -s tm14b "cd $C && RUN=TM14 VARIANT=TM14b C=$C B0=$BIN B_RUN=$BRUN START_CK=$START_CK0 BT_PIN=$R/exp_TM10/checkpoints/1795503212 PASSIVE_BASE=$R/tm14_work/passive_base.json bash $C/experiments/team_launch_tm13.sh; exec bash"
log "TM14b launched in tmux tm14b from $CK ($N)"
