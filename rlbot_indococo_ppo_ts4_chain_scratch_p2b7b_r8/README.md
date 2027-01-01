# rlbot_indococo_ppo_ts4_chain_scratch_p2b7b_r8

RLBot v5 test pack for **Chain Scratch Phase 2b-7b** (run `chain_scratch_p2b7b_ts4`, final checkpoint `1798785775`, **27,884.1M** steps; `weights/chain_scratch_p2b7b_ts4_27884M.bpk`, md5 `ec88f2a5936797ce0340a4d56746b609`), copied from `rlbot_indococo_ppo_ts4_chain_scratch_p2b6_r8/` with the same **deploy-r8** binaries. The policy and the agent logic are unchanged from deploy-r7 fix51 (running `air_time_since_jump` for obs col 51). 30 Hz decisions (`tick_skip 4`), 270-wide obs, dash macro + wheel obs.

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (Chain Scratch p2b-7b TS4 27.9B r8)**, agent_id `indonesian_coconut/indococo_ppo_chain_scratch_p2b7b_ts4_r8`; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | deploy-r8 binaries (Windows md5 `a93e9ef713744d677e375a3d47f41f72`, Linux md5 `6f3d3c3b59453fedd4d4ab407c0441b7`), built with `v2/build_rlbot.sh --features ts4` from the fix51 packbuild source plus the r8 changes. The start-up line shows `deploy-r8`. Build stamp `unknown+dirty` (built from an untracked source copy, as for deploy-r7). Do not pass `--chain-search`. |
| `weights/chain_scratch_p2b7b_ts4_27884M.bpk` | p2b-7b weights (checkpoint `actor.bpk`, copied unchanged). |

## deploy-r8 changes (deploy code only)

1. **CPU thread cap.** At start-up the bot sets `RAYON_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to `INDOCOCO_THREADS` (default **1**; invalid or 0 falls back to 1), before any thread starts, and prints `indococo-rlbot: inference threads N (INDOCOCO_THREADS)`. Inference is burn flex (CPU); its gemm matmul uses the rayon global pool, which reads `RAYON_NUM_THREADS` on first use. No libtorch/tch, OpenMP or MKL is linked, and cubecl-cpu is not linked. The chain-search pool is a separate rayon pool and stays off unless `--chain-search` is passed. Two bot processes on one PC therefore use about one compute thread each instead of competing for every core.
2. **Decision timing in the control log.** Three columns are appended after the existing ones (existing columns keep their order):
   - `decide_us`: wall time in microseconds of obs build + policy inference, on decision frames only (empty on other frames).
   - `packet_dt_us`: wall time in microseconds since the previous packet of this bot arrived, duplicate packets of the same frame included (empty on the first packet).
   - `tick_us`: wall time in microseconds from the top of the agent tick (packet received, before the shadow-sim update) until the controls are sent. Filled on every row; the log row is written after the controls are sent.
   If `decide_us` stays small (a few ms) while inputs land late, the delay is outside the model (the PC or RLBot delivery).
3. **Per-player log file.** The control log is `indococo_ctrl_debug_p{player_index}.csv` next to the exe, using the RLBot player index, so two cars started from one folder no longer overwrite one `indococo_ctrl_debug.csv`. `INDOCOCO_DEBUG_CTRL_PATH` still overrides the base name; `_p{player_index}` is inserted before its extension (e.g. `custom.csv` -> `custom_p0.csv`). Note: the old `indococo_ctrl_debug.csv` name is no longer written.

Control log is on in this pack: the empty `debug_ctrl.on` file turns it on. Delete `debug_ctrl.on` to turn it off.

Checks (Linux binary): `--selftest 1`, `--selftest 2`, `--selftest 3` end in `OK` with width 270. Offline harness (2 seeds x 15 sim min) chain lengths are within the run-to-run spread of the deploy-r7 harness.

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (Chain Scratch p2b-7b TS4 27.9B r8)** into a slot. The first console lines must contain `inference threads 1` and `tick_skip 4`, `actor input 270`.
