#!/bin/bash
# usage: run_with_tm14.sh <label> <cmd...> ; one GPU job at a time (flock gpu.lock); logs TM14 throughput + GPU state
cd /opt/dlami/nvme/kwi37
L=$1; shift
exec 9>gpu.lock; flock 9
g=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d " ")
echo "[$L] before gpu=$g $(python3 tm14mon.py 8)" >> tm14_watch.log
nice -n 19 "$@"
echo "[$L] exit=$? after-window $(python3 tm14mon.py 8)" >> tm14_watch.log
