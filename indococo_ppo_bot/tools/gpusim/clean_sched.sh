#!/bin/bash
# runs once when TM14 is between chunks (GPU memory < 2 GB), each job under the same gpu.lock
cd /opt/dlami/nvme/kwi37
idle() { [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -lt 2000 ]; }
for job in "net_only --sim none --team 3 --n-sim 1024" "carl3v3_4096 --sim carl --team 3 --n-sim 4096" "carl3v3_1024 --sim carl --team 3 --n-sim 1024" "carl1v1_4096 --sim carl --team 1 --n-sim 4096" "net_only_fp32 --sim none --team 3 --n-sim 1024 --tf32 0" "carl3v3_4096_small --sim carl --team 3 --n-sim 4096 --hidden 256,256,256"; do
  until idle; do sleep 15; done
  set -- $job; tag=$1; shift
  ./run_with_tm14.sh clean_$tag venv/bin/python ppo_proxy.py --iters 4 --tag clean_$tag "$@" >> proxy_clean.jsonl 2>> proxy.err
done
until idle; do sleep 15; done
./run_with_tm14.sh clean_raw3v3 venv/bin/python bench_carl_raw.py 3 5 1024,4096,8192,16384,32768 >> carl_raw_clean.jsonl 2>> carl_raw.err
until idle; do sleep 15; done
./run_with_tm14.sh clean_raw1v1 venv/bin/python bench_carl_raw.py 1 5 1024,4096,16384,32768 >> carl_raw_clean.jsonl 2>> carl_raw.err
echo CLEANDONE >> proxy.err
