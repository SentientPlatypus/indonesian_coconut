# KWI-37 GPU-sim benchmarks (CARL, RocketGPU) — 2026-11-29, ~1:45–2:25 AM ET

Hardware: EC2 coconut-train g6.8xlarge, AMD EPYC 7R13 (16c/32t), NVIDIA L4 24 GB (72 W cap), driver 595.71.05 (CUDA 13.2).
TM14 (`exp_TM14`, pid-only, untouched) holds 12.2 GB VRAM and the GPU ~100% during its learner phase.
"clean" rows ran while TM14 was between chunks (mid-evals, GPU < 1 GB used); "contended" rows ran beside live TM14.
Scratch dir on EC2: `/opt/dlami/nvme/kwi37` (user-local CUDA 12.8.1 from NVIDIA redist tarballs, ISPC 1.32, own venv with torch 2.9.0+cu128).
All jobs nice 19, one GPU job at a time (`flock gpu.lock`).

Versions: CARL `57d9d7a` (Nov 28 kernel optimizations), RocketGPU `506bb8a` (1.4.1), our RocketSim crate 0.3.3.

## Files
- `ppo_proxy.py` — PPO loop on the GPU sim with our net sizes (actor/critic 270→2048→2048→1024→1024, 90 lookup actions,
  TF32 on as in TM14, 1 epoch, mb 100k micro-batched 25k, 300k steps/iter). Obs = CARL's 252-wide GPU ego obs zero-padded
  to 270 (APPROXIMATION: no ball prediction, no team-ext extras, no our rewards/setters/opponents).
- `bench_carl_raw.py` — raw CARL stepping, random actions, frameskip 8.
- `cpu_bench.sh`, `cpu_bench2.sh` — RocketGPU CPU build vs RocketSim 0.3.3 (`/opt/dlami/nvme/{gpusim,rocketgpu}_bench/rsbench*`).
- `rocketgpu_bench_cpp.patch` — scratch-only `BENCH_TEAM=1|2|3|tm` env for RocketGPU's `bench_cpp`.
- `build_*.sh`, `tu_variants.sh` — exact build commands. `results/` — raw outputs.

See EXPERIMENTS.md "KWI-37" for the tables, projections and recommendation.
