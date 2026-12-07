#!/bin/bash
# tmux v2g_alinks: the A-link watcher, pinned to 8 cores at nice 19 (experiments/v2g_alinks_watch.py).
# Follows INDOCOCO_WATCH_X (default exp_V2g2) so it can move off V2g after that run stops.
source /opt/dlami/nvme/kwi45/src/env.sh
unset RLGYMPPO_SIM_BACKEND RLGYMPPO_RGPU
export INDOCOCO_WATCH_X=${INDOCOCO_WATCH_X:-/home/ubuntu/ippo_runs/exp_V2g2}
export INDOCOCO_WATCH_TAG=${INDOCOCO_WATCH_TAG:-V2g2_mid}
exec taskset -c 24-31 nice -n 19 python3 -u /opt/dlami/nvme/v2/v2g_ana/v2g_alinks_watch.py >> /opt/dlami/nvme/v2/v2g_ana/watch.log 2>&1
