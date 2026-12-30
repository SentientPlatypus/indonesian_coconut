# rlbot_indococo_ppo_ts4_chain_scratch_p2b4_fix51

RLBot v5 test pack for **Chain Scratch Phase 2b-4** (run `chain_scratch_p2b4_ts4`, mid-run checkpoint `1798608484`, **20,763.9M** steps, saved 2026-12-30 ~12:30 AM ET), using the **deploy-r7 fix51** binaries.
Phase 2b-4 is config-only on top of 2b-3: `[chain_ball]` window 1.0 s and min speed 1500 uu/s (was 0.3 s / 1800), `[chain_controller]` band 7.0-7.5 (was 6.0-6.5). 30 Hz decisions (`tick_skip 4`), 270-wide obs, dash macro + wheel obs.

Trainer 30-row means near `20,744M`: `7.07` match chain length (`Events/Chain length @match`), `43%` qualifying chain-into-ball touch share, controller `chain_dash` weight at its cap of 30. Trainer counts; a replay parser counts chains differently.

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (Chain Scratch p2b-4 TS4 20.8B fix51)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | Same deploy-r7 binaries as `rlbot_indococo_ppo_ts4_chain_scratch_p2b3_fix51/` (see its README for the fix). Do not pass `--chain-search`. |
| `weights/chain_scratch_p2b4_ts4_20764M.bpk` | `actor.bpk` of `/opt/dlami/nvme/v2/chain_scratch_p2b4_ts4/checkpoints/1798608484` (cumulative_timesteps 20763900000). md5 `32049c94a088bec7f2ef46da452f5de8`. |

Checks (Linux binary, from this folder): `--selftest 1`, `--selftest 2`, `--selftest 3` all end in `OK` with width 270. Parity and the offline chain harness were run on the p2b-3 weights only.

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (Chain Scratch p2b-4 TS4 20.8B fix51)** into a slot. The first console line must contain `tick_skip 4` and `actor input 270`.

Control log is on in this pack: the empty `debug_ctrl.on` file makes the bot write `indococo_ctrl_debug.csv` next to the exe (one row per physics frame). Delete `debug_ctrl.on` to turn it off.
