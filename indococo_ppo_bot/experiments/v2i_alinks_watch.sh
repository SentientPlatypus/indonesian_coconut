#!/bin/bash
# tmux v2i_alinks: the A-link watcher on exp_V2i (v2g_alinks_watch.py, as v2h_alinks_watch.sh), pinned to cores 24-31 at
# nice 19; INDOCOCO_WATCH_BIN = the V2i CPU eval build (parses v2h.toml). Log v2g_ana/watch_v2i.log.
source /opt/dlami/nvme/kwi45/src/env.sh
unset RLGYMPPO_SIM_BACKEND RLGYMPPO_RGPU
export INDOCOCO_WATCH_X=${INDOCOCO_WATCH_X:-/home/ubuntu/ippo_runs/exp_V2i}
export INDOCOCO_WATCH_TAG=${INDOCOCO_WATCH_TAG:-V2i_mid}
export INDOCOCO_WATCH_BIN=${INDOCOCO_WATCH_BIN:?set INDOCOCO_WATCH_BIN to the V2i eval binary}
exec taskset -c 24-31 nice -n 19 python3 -u ${WATCH_PY:-/opt/dlami/nvme/v2/v2g_ana/v2g_alinks_watch.py} >> ${WATCH_LOG:-/opt/dlami/nvme/v2/v2g_ana/watch_v2i.log} 2>&1
