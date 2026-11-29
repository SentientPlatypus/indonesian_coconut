#!/bin/bash
# RocketGPU CPU (build dir $1) vs RocketSim 0.3.3 (our crate), same thread cap, nice 19. Random lookup/random controls, ts8.
cd /opt/dlami/nvme/rocketgpu_bench   # has collision_meshes/ for RocketSim init_from_default
B=/opt/dlami/nvme/kwi37/RocketGPU/$1; TH=${2:-6}; OUT=/opt/dlami/nvme/kwi37/cpu_bench_$1.txt
export ROCKETGPU_COLLISION_MESH_DIR=/opt/dlami/nvme/rocketgpu_bench/collision_meshes ROCKETGPU_CPU_THREADS=$TH
echo "== $(date +%H:%M:%S) threads=$TH load=$(cut -d" " -f1 /proc/loadavg)" >> $OUT
for n in 384 2048; do for t in 1 2 3 tm; do
  echo "-- RocketGPU $1 arenas=$n team=$t" >> $OUT
  BENCH_TEAM=$t timeout 60 nice -n 19 $B/bench_cpp --arenas $n --repeats 3 --target-arena-ticks 8000000 2>&1 | grep -E "arenas|median" >> $OUT
  m=$t; [ $t = tm ] && m=mix
  timeout 60 nice -n 19 /opt/dlami/nvme/gpusim_bench/rsbench_team/target/release/rsbench_team $n $TH 4 $m >> $OUT 2>&1
done; done
echo "-- 1v1 replay controls (replay.bin) arenas=2048" >> $OUT
timeout 60 nice -n 19 $B/bench_cpp --arenas 2048 --repeats 3 --target-arena-ticks 8000000 --replay /opt/dlami/nvme/rocketgpu_bench/replay.bin 2>&1 | grep -E "arenas|median|rror" >> $OUT
timeout 60 nice -n 19 /opt/dlami/nvme/rocketgpu_bench/rsbench/target/release/rsbench 2048 $TH 4 /opt/dlami/nvme/rocketgpu_bench/replay.bin >> $OUT 2>&1
echo "== done $(date +%H:%M:%S)" >> $OUT
