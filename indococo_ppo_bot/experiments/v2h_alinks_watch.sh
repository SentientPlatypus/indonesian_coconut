#!/bin/bash
# tmux v2h_alinks: the A-link watcher on exp_V2h (experiments/v2g_alinks_watch.py), pinned to 8 cores at nice 19. Same env as
# the V2g2 watcher, but the analysis binary must parse v2h.toml (new [chain_dash] / [weights] keys): INDOCOCO_WATCH_BIN = the
# V2h CPU eval build (torch,ripple; has dodge_split + HOP_PAY). Baseline = the V2d row of v2g_ana/out5 (START0 74841200000).
source /opt/dlami/nvme/kwi45/src/env.sh
unset RLGYMPPO_SIM_BACKEND RLGYMPPO_RGPU
export INDOCOCO_WATCH_X=${INDOCOCO_WATCH_X:-/home/ubuntu/ippo_runs/exp_V2h}
export INDOCOCO_WATCH_TAG=${INDOCOCO_WATCH_TAG:-V2h_mid}
export INDOCOCO_WATCH_BIN=${INDOCOCO_WATCH_BIN:?set INDOCOCO_WATCH_BIN to the V2h eval binary}
exec taskset -c 24-31 nice -n 19 python3 -u ${WATCH_PY:-/opt/dlami/nvme/v2/v2g_ana/v2g_alinks_watch.py} >> ${WATCH_LOG:-/opt/dlami/nvme/v2/v2g_ana/watch_v2h.log} 2>&1
