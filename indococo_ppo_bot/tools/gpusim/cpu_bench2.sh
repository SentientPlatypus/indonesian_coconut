#!/bin/bash
# Same-controls comparison: 1v1 replay controls (replay.bin), RocketGPU ISPC vs ISPC+PGO vs RocketSim 0.3.3; 1 and 6 threads.
cd /opt/dlami/nvme/rocketgpu_bench
export ROCKETGPU_COLLISION_MESH_DIR=/opt/dlami/nvme/rocketgpu_bench/collision_meshes BENCH_TEAM=1
OUT=/opt/dlami/nvme/kwi37/cpu_bench2.txt; R=/opt/dlami/nvme/rocketgpu_bench/replay.bin
for TH in 1 6; do
  echo "== $(date +%H:%M:%S) threads=$TH load=$(cut -d" " -f1 /proc/loadavg)" >> $OUT
  for b in build_cpu_ispc build_cpu_pgo; do
    echo "-- RocketGPU $b 1v1 replay arenas=1024" >> $OUT
    ROCKETGPU_CPU_THREADS=$TH timeout 90 nice -n 19 /opt/dlami/nvme/kwi37/RocketGPU/$b/bench_cpp --arenas 1024 --repeats 3 --target-arena-ticks $((TH*1500000)) --replay $R 2>&1 | grep -E "arenas|median" >> $OUT
  done
  timeout 90 nice -n 19 /opt/dlami/nvme/rocketgpu_bench/rsbench/target/release/rsbench 1024 $TH 4 $R >> $OUT 2>&1
  for t in 3 tm; do
    echo "-- RocketGPU build_cpu_pgo training-actions team=$t arenas=1024" >> $OUT
    BENCH_TEAM=$t ROCKETGPU_CPU_THREADS=$TH timeout 90 nice -n 19 /opt/dlami/nvme/kwi37/RocketGPU/build_cpu_pgo/bench_cpp --arenas 1024 --repeats 3 --target-arena-ticks $((TH*800000)) 2>&1 | grep -E "median" >> $OUT
  done
done
echo "== done $(date +%H:%M:%S)" >> $OUT
