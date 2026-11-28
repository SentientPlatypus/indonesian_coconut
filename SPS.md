# SPS.md: measure trainer speed (steps/s) on your own machine

`tools/bench_sps/bench_sps.sh` builds `indococo-train`, runs the real team trainer config (TM14, in self-play) for a fixed
number of PPO iterations, prints the medians and appends one row to [`tools/bench_sps/results.csv`](tools/bench_sps/results.csv).
Run it on every machine you want to compare and the rows line up. Script reference: [`tools/bench_sps/README.md`](tools/bench_sps/README.md).

## Run it (Gene's laptop, WSL2 Ubuntu)

```bash
cd "/mnt/d/Code/Machine Learning/indonesian_coconut" && git pull --rebase origin indococo-ppo && bash tools/bench_sps/bench_sps.sh
```

Keep the quotes (the path has a space). Run it from the WSL shell, not PowerShell or Git Bash.

## One-time setup

1. **NVIDIA driver on Windows**, recent. Not inside WSL. `nvidia-smi` inside WSL must list the GPU. If it does not, the script
   falls back to CPU (see below) and says so.
2. **WSL memory.** WSL2 gets half the RAM by default (8 GB on a 16 GB laptop); the trainer alone needs about 6 GB and the build more.
   Put this in `C:\Users\<you>\.wslconfig`, then `wsl --shutdown` in PowerShell and reopen Ubuntu:
   ```
   [wsl2]
   memory=12GB
   swap=8GB
   ```
3. **Packages and Rust** (inside WSL):
   ```bash
   sudo apt-get update && sudo apt-get install -y build-essential git curl unzip xz-utils pkg-config
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && . "$HOME/.cargo/env"
   ```
   Rust 1.85 or newer (`rustup update stable` if older).
4. **Plug in, Best performance power mode, close games and browsers.** Laptops throttle, so a hot machine reads lower.

The script checks 1 to 3 and prints the exact fix. On Linux (EC2 or a desktop) only step 3 applies; native Windows is not supported (WSL2 passes the GPU through at near-native speed).

## What gets downloaded and built

- **CUDA libtorch 2.9.0** (the version `tch`/`torch-sys` 0.22 pins), chosen from the driver's CUDA level: `cu128` (3.9 GB) for CUDA 12.8 or newer,
  `cu126` (3.2 GB) for 12.6-12.7; older drivers need an update. Stored in `~/.cache/indococo-bench-sps` on the Linux disk.
- **CUDA headers** (cudart + nvcc `crt/` + cccl, about 80 MB download, 3 MB kept), only if no CUDA toolkit is installed. One C++ file in the build includes them.
- **Build:** `cargo build --release --locked --features torch --bin indococo-train` (no `ripple`). First build is about 6 minutes on 8 cores.
- **CPU fallback:** no NVIDIA GPU visible (or `--cpu`) uses the 0.2 GB CPU libtorch and `backend = "torch_cpu"`, 4 iterations. It works but a PPO update takes
  about 95 s on 8 vCPUs, so treat it as a sanity check; its rows are tagged `torch_cpu` and must not be compared with GPU rows.

## How long it takes

| | time |
|---|---|
| First run on a laptop | about 25-45 min (libtorch download 5-15 min, build 8-15 min, run 1-3 min) |
| Later runs | 3-5 min |
| EC2 (L4) for reference | 45 s per run once built |

Disk: about 5 GB for the build plus libtorch. Everything is in `~/.cache/indococo-bench-sps`; delete that folder to reclaim it.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| (none) | fixed profile | `mb=25000 threads=24 games=384 iters=12 overlap=on`, identical on every machine so rows compare |
| `--overlap on\|off` | on | collection of rollout N+1 overlaps the PPO update on N (the new training default). `off` matches the TM14 run |
| `--auto` | off | best config for the machine: mb 100k (VRAM >= 12 GB), 50k (>= 7.5 GB), else 25k; threads = 0.75 x logical CPUs; games = 16 x threads |
| `--mb N` `--threads N` `--games N` `--iters N` | | override one value (profile `custom`; threads and games must be even) |
| `--cpu` | off | force the CPU backend |
| `--label NAME` | hostname | label in the CSV; the EC2 reference rows are `ec2-l4` |
| `--keep-run`, `--rebuild`, `--build-only`, `--work DIR` | | keep the run dir, force a rebuild, build and stop, move the cache |

Out of memory on the GPU: lower `--mb` (12500). A 6 GB card has not been tried at mb 25000: the L4 rows below peaked at 5.5 GB above idle with the overlap off
and 6.5 GB on, so a 6 GB card needs `--mb 12500` or `--overlap off`. An 8 GB card should fit mb 25000 with either setting.

## Reading `results.csv`

One row per run. Columns: `date_utc, label, hostname, os, cpu, logical_cpus, ram_gb, gpu, vram_mib, driver, backend, profile, mb, threads, games,
iters_used, collect_s, consumption_s, ppo_train_s, overall_sps, peak_vram_delta_mib, git_sha, overlap, overlap_s, logged_sps`.

- `collect_s`: median seconds to gather 300k steps (RocketSim, obs, policy inference on the CPU threads). With `overlap=on` it reads longer because it shares the machine with the update.
- `consumption_s`: median seconds of the whole PPO update; `ppo_train_s` is the GPU part of it.
- `overall_sps`: **the headline.** Steps of iterations 2 to n divided by the wall clock between them. `logged_sps` is the median of the per-iteration figure the trainer prints,
  which reads too high when the overlap is on.
- `peak_vram_delta_mib`: GPU memory in use during the run minus the idle reading; close other GPU apps first.
- Compare only rows with the same `backend`, `mb`, `threads`, `games` and `overlap`. The script prints a ratio against the matching `ec2-l4` row when there is one.
- To share a result, commit the new CSV row and its JSON in `tools/bench_sps/results/` on `indococo-ppo`, or paste the RESULT block.

There is no global seed, so repeat runs differ by a few percent. Run twice if two machines are within about 5%.

## Why it reads higher than real training

The bench plays self-play only. The real TM14 run also plays Galactus (21%), Nexto (30%, 8 TorchScript replicas on the CPU) and the TM3 final (20%),
and their weights live in `eval_bots/`, outside git. Those opponents cost CPU and GPU time in every collection. Also dropped: the two replay
state setters, PFSP and mid-run evals. So expect the bench to read above the real run on the same hardware (EC2: 92.7k bench against about 83k real),
and use it to compare machines, not to predict a training ETA. The start is the TM13 actor with a fresh critic for only 12 iterations (3.6M steps).

## EC2 reference rows

EC2 box: 32 logical CPUs (16-core AMD EPYC 7R13), NVIDIA L4 23 GB, with the live TM14 run paused for the minutes of each bench
(`SIGSTOP`/`SIGCONT` on its trainer, 21:20-21:23 UTC Nov 28). Fixed profile means mb 25000, 24 threads, 384 games, 11 iterations after the first.

| profile | mb | overlap | collection s | consumption s | PPO train s | overall sps | logged sps | peak VRAM above idle |
|---|---|---|---|---|---|---|---|---|
| fixed | 25000 | off | 1.38 | 1.88 | 1.17 | **92,706** | 91,964 | 5.5 GB |
| fixed | 25000 | on | 3.22 | 1.96 | 1.23 | **98,264** | 92,925 | 6.5 GB |
| custom | 50000 | off | 1.34 | 1.88 | 0.76 | 92,693 | 93,200 | 8.3 GB |
| custom | 50000 | on | 3.21 | 1.92 | 0.79 | 96,760 | 93,731 | 9.2 GB |

The overlap gains only 6% in this self-play bench (1.28x in the real run, where collection with Galactus and Nexto is longer than the update, so more of it hides).
The real TM14 run on the same box: about 2.2 s collection, 1.9 s PPO, 83k sps at mb 100k, overlap off.

Rows live in `tools/bench_sps/results.csv` (`git_sha` is `c462e8b+dirty`: those rows ran from a copy of that commit plus the overlap flag).
