#!/usr/bin/env bash
# tmux v2i_teacher: the V2i CPU teacher process (src/distill.rs ipc, README "V2i distillation pipeline"). The CUDA trainer
# refuses in-process teachers (every CUDA RocketGPU arena call takes KWI45_LOCK; the first V2i launch stalled at 0
# iterations), so stream A (chain_search) and stream B (1 s planner) run here on the CPU eval build: no CUDA sim backend,
# no visible GPU, pinned to CORES at nice 19. Same obs env as v2g_launch.sh's trainer (obs ext/team/pred, V2e obs and
# link trigger off, V2e chain on); dash_macro / obs_wheels come from the rendered train toml. Waits for $X/train_v2.toml
# (rendered by the launcher), then serves the socket in its [distill] ipc. Survives trainer restarts (one connection at a
# time). Log $X/logs/teacher.log.
#   tmux new -d -s v2i_teacher "X=<run> bash $C/experiments/v2i_teacher.sh"
set -u
X=${X:-/home/ubuntu/ippo_runs/exp_V2i}
BT=${BT:-$X/indococo-train-eval}
MESH_REPO=${MESH_REPO:-/home/ubuntu/indonesian_coconut}
CORES=${CORES:-16-23}
source ${ENV_SH:-/opt/dlami/nvme/kwi45/src/env.sh}
unset RLGYMPPO_SIM_BACKEND RLGYMPPO_RGPU KWI45_SHARE_MESH KWI47_NOLOCK KWI47_PIN KWI47_ONE_GROUP KWI47_STREAM KWI47_NOEVENTS
export CUDA_VISIBLE_DEVICES=""
export INDOCOCO_OBS_EXT=1 INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1 INDOCOCO_V2E_OBS=0 INDOCOCO_V2E_LINK_TRIGGER=0 INDOCOCO_V2E_CHAIN=${INDOCOCO_V2E_CHAIN:-1}
export INDOCOCO_GALACTUS_DIR=${GAL_DIR:-/home/ubuntu/eval_bots/galactus/rust}
[[ -x $BT ]] || { echo "no teacher binary $BT"; exit 1; }
mkdir -p $X/logs
until [[ -s $X/train_v2.toml ]]; do sleep 5; done
cd "$MESH_REPO" && exec taskset -c $CORES nice -n 19 "$BT" distill-teacher $X/train_v2.toml >> $X/logs/teacher.log 2>&1
