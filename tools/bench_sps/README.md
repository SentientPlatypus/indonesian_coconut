# bench_sps: trainer steps/s on any machine

The full guide (setup, laptop command, reading results, EC2 reference rows) is [`SPS.md`](../../SPS.md) at the repo root; this file is the reference for the script.

One command that builds `indococo-train`, runs the real team trainer (TM14 config) for a fixed
number of PPO iterations, and appends one comparable row to [`results.csv`](results.csv).
Run it on every machine you want to compare (laptops, the EC2 box, a prebuilt) and the rows line up.

```bash
cd "/mnt/d/Code/Machine Learning/indonesian_coconut"      # note the space: keep the quotes
git pull --rebase origin indococo-ppo
bash tools/bench_sps/bench_sps.sh
```

That is the whole run command. Everything it downloads or builds goes to
`~/.cache/indococo-bench-sps` (the Linux disk, **not** `/mnt/d`: compiling on the Windows drive is several times slower).
Only `results.csv` and `results/*.json` are written inside the repo.

## One-time setup (WSL2 Ubuntu on Windows)

1. **NVIDIA driver on Windows** (not inside WSL), a recent Game Ready/Studio driver. Check inside WSL: `nvidia-smi` must list the GPU.
   The script picks libtorch `cu128` for drivers reporting CUDA 12.8+ and `cu126` for 12.6/12.7.
2. **RAM for WSL.** WSL2 defaults to half the host RAM; on a 16 GB laptop that is 8 GB and the trainer alone needs about 6 GB
   (plus the compiler during the build). Create `C:\Users\<you>\.wslconfig`:
   ```
   [wsl2]
   memory=12GB
   swap=8GB
   ```
   then run `wsl --shutdown` in PowerShell and reopen Ubuntu. The script warns when WSL sees under 11 GB.
3. **Packages and Rust** (inside WSL):
   ```bash
   sudo apt-get update && sudo apt-get install -y build-essential git curl unzip xz-utils pkg-config
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && . "$HOME/.cargo/env"
   ```
   Rust 1.85+ is required (edition 2024); `rustup update stable` if yours is older.
4. **Plug the laptop in**, set the Windows power mode to Best performance, close games/browsers. Laptops throttle; the first
   rows of a hot machine read lower than a cold one.

The script checks all of this and prints the exact fix when something is missing.

## Expected times

Measured on an 8-vCPU CPU-only Linux VM (nice 19) and the EC2 box, not yet on a laptop; laptop numbers are estimates.

| Step | Time |
|---|---|
| libtorch download (cu128 3.9 GB / cu126 3.2 GB / CPU 0.2 GB) | 5-15 min on a home connection, once |
| CUDA headers (cudart 1.3 MB + nvcc `crt/` 79 MB + cccl 0.9 MB), CUDA only, skipped if `/usr/local/cuda` exists | under 1 min, once |
| First `cargo build` (crates download + about 600 crates + RocketSim C++) | 6 min on 8 vCPUs; plan 8-15 min on a laptop. Disk: about 5 GB under `~/.cache/indococo-bench-sps` plus libtorch |
| Rebuild with nothing changed | 1 s |
| Seed + start-up | about 20 s |
| The 12 iterations (3.6M steps) | iteration time = collection + PPO, roughly 5-15 s on a GPU laptop, so 1-3 min |
| **Total, first run / later runs** | **about 25-45 min / 3-5 min** |

CPU-only (`--cpu`) is a sanity check, not a comparison: on the 8-vCPU VM one PPO update took 95 s (2.8k sps overall).

## What it does

1. Detects OS (Linux / WSL), CPU, RAM, GPU, VRAM, driver. No NVIDIA GPU visible: CPU-only run (`backend=torch_cpu`, 4 iterations).
2. Downloads libtorch 2.9.0 (what tch/torch-sys 0.22 pins) for the detected CUDA level (3.9 GB for cu128, 0.2 GB for CPU), and,
   for CUDA only, the 1.3 MB CUDA runtime headers if no CUDA toolkit is installed (a C++ file in `build.rs` includes them).
3. `cargo build --release --locked --features torch --bin indococo-train` (no `ripple`, no ONNX). A no-op when up to date.
4. Seeds a run dir with the TM13 official-finals actor (`checkpoints_to_test/tm13_62386M.bpk`, 270-wide obs), a fresh critic
   (`indococo-train reinit-critic`) and a minimal `stats.toml` at 62,386.1M steps, so the reward ramps sit where TM14 started.
5. Runs `train_bench.toml` (generated from the TM14 train template): 300k steps per iteration, 1 PPO epoch, 15/35/50% 1v1/2v2/3v3.
6. Drops iteration 1, takes the **median** of the rest, prints it, appends a CSV row and writes `results/<time>-<host>.json`.
   The run directory (about 300 MB of checkpoints) is deleted afterwards; `--keep-run` keeps it.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| (none) | fixed profile | `mb=25000 threads=24 games=384 iters=12`, the same on every machine, so rows compare. Fits 6-8 GB cards (to be confirmed on the 6 GB card, see Risks). |
| `--auto` | off | Best-effort config for the machine: `mb` 100k (VRAM >= 12 GB), 50k (>= 7.5 GB), else 25k; `threads` = 0.75 x logical CPUs (even; TM14 runs 24 on 32 logical); `games` = 16 x threads. Tagged `profile=auto`. |
| `--mb N` `--threads N` `--games N` `--iters N` | | Override one value (tagged `profile=custom`). `threads` and `games` must be even (2 pools). |
| `--overlap on\|off` | on | `async_collect` (collection of N+1 overlaps the PPO update on N), on to match new training runs. Compare only rows with the same value. |
| `--cpu` | off | Force the CPU backend. |
| `--label NAME` | hostname | Label in the CSV; rows labelled `ec2-*` are the reference. |
| `--rebuild` / `--build-only` | | Force a rebuild / build and stop. |
| `--keep-run`, `--work DIR` | | Keep the run dir; move the cache (also `BENCH_WORK`). |

Environment: `LIBTORCH` (use your own libtorch; export `LIBTORCH_BYPASS_VERSION_CHECK=1` if it is not 2.9.0),
`BENCH_JOBS` (cargo `-j`), `BENCH_TIMEOUT` (seconds, default 3600).

## Reading the output

```
collection  : 1.4 s   CPU: RocketSim + obs + policy inference (+ the sim threads waiting on the batched forward)
consumption : 1.9 s   the whole PPO update (GAE + minibatches + optimizer); PPO/training time is the GPU part of it
overall     : 92706 sps wall-clock = steps of iterations 2..n over the wall clock
```

With `--overlap on`, collection runs during the update, so it reads longer (3.2 s on the L4) while consumption stays put. The
per-iteration sps the trainer logs divides by `collect + update - overlap` and reads too high with the overlap on, so the
headline `overall` is measured over the wall clock; the logged median is kept as `logged_sps`.

`results.csv` columns: date, label, hostname, os, cpu, logical_cpus, ram_gb, gpu, vram_mib, driver, backend, profile, mb, threads,
games, iters_used, collect_s, consumption_s, ppo_train_s, overall_sps, peak_vram_delta_mib, git_sha, overlap, overlap_s, logged_sps.
Compare only rows with the same `backend`, `mb`, `threads`, `games` and `overlap`. `peak_vram_delta_mib` is the GPU memory in use during the
run minus the idle reading, so close other GPU apps first. To share a result, commit the new CSV row and JSON on `indococo-ppo`
or paste the printed RESULT block.

Reference rows (same script) are in `results.csv` with label `ec2-l4`, see [`SPS.md`](../../SPS.md#ec2-reference-rows). The real TM14 run on
EC2 (mb 100k, Galactus and Nexto in the opponent pool, overlap off) sits at about 2.2 s collection, 1.9 s PPO, 83k sps.

## How this differs from the real TM14 run

- **Opponents:** self-play plus saved past versions only. TM14 also plays Galactus (21%), Nexto (30%, 8 TorchScript replicas
  on the CPU) and the TM3 final (20%). Their weights live in `eval_bots/`, which is not in git, so they are left out. Expect
  higher sps than TM14 on the same hardware, mostly in collection time.
- **State setters:** the two replay setters (snapshot `.f32` files) are dropped; the other setters keep their TM14 weights.
- **PFSP** (it only reweights the league) and **mid-run evals/checkpoint saves** are off.
- **Start state:** TM13 actor + a fresh critic with no optimizer state, 12 iterations (3.6M steps) instead of billions, so
  the policy hardly changes; the critic is untrained, which does not change the cost of an update.
- **Overlap:** on by default here and for runs started after TM14; the TM14 run itself is sequential. Use `--overlap off` for a like-for-like with TM14.
- **mb 25000** by default (TM14 uses 100k). More, smaller minibatches make the PPO update slower than at 100k.
- **No seed:** the trainer has no global seed, so two runs differ by a few percent. The median over 11 iterations smooths that;
  run twice if two machines are within ~5%.
- **Build:** `--features torch` only (TM14's binary also enables `ripple`, which the trainer does not use at run time without a Ripple opponent).

## Native Windows

Not supported: the trainer links libtorch and CUDA through Linux toolchains and the script is bash. WSL2 passes the GPU through
with near-native speed, so use that. Run the script from the WSL shell, not Git Bash/PowerShell (it exits with that hint).

## Troubleshooting

- `$'\r': command not found`: the checkout has CRLF line endings. Run `git pull` (a `.gitattributes` here forces LF), or
  `sed -i 's/\r$//' tools/bench_sps/bench_sps.sh tools/bench_sps/train_bench.toml`.
- `GPU out of memory`: lower `--mb` (12500 or 6250) and note it in `--label`.
- Download interrupted: re-run; curl resumes. Delete `~/.cache/indococo-bench-sps/libtorch-*` to force a re-download.
- First build is slow (about 600 crates plus RocketSim in C++). Later runs skip it.
