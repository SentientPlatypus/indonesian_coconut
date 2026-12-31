# rlbot_indococo_ppo_ts4_chain_scratch_p2b6_fix51

RLBot v5 test pack for **Chain Scratch Phase 2b-6** (run `chain_scratch_p2b6_ts4`, final checkpoint `1798725040`, **25,623.0M** steps, saved 2026-12-31 8:50 AM ET), using the **deploy-r7 fix51** binaries.
Phase 2b-6 is training-only on top of 2b-5: `post_touch` state setter (weight 0.03, taken from `random`), `[post_touch_stall]` penalty, and logging fixes. Everything else matches 2b-5, including chain entry-speed scaling (`entry_speed_scale = true`, `entry_speed_full = 1300.0`, `entry_speed_floor = 0.4`), `[chain_ball]` window 1.0 s / min speed 1500 uu/s, and `[chain_controller]` band 7.0-7.5. 30 Hz decisions (`tick_skip 4`), 270-wide obs, dash macro + wheel obs.

Final 30-row trainer means (`25,614.3M`-`25,623.0M`): `8.15` match chain length (`Events/Chain length @match`), `8.16` overall chain length, `49.3%` qualifying chain-into-ball touch share, `162` uu/s mean chain entry speed (`ChainDash/entry speed mean`), `61%` dirty-touchdown chain-end share, `KL 0.0014`. Post-touch stall share `68%`, restart time `1.27` s. Trainer counts; a replay parser counts chains differently.

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (Chain Scratch p2b-6 TS4 25.6B fix51)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | Same deploy-r7 binaries as `rlbot_indococo_ppo_ts4_chain_scratch_p2b4_fix51/` (see `rlbot_indococo_ppo_ts4_chain_scratch_p2b3_fix51/README.md` for the fix). Do not pass `--chain-search`. |
| `weights/chain_scratch_p2b6_ts4_25623M.bpk` | `actor.bpk` of `/opt/dlami/nvme/v2/chain_scratch_p2b6_ts4/checkpoints/1798725040` (cumulative_timesteps 25623000000). md5 `44ddd2bef2b21d3a6d9a619ba0440478`. |

Checks (Linux binary, from this folder): `--selftest 1`, `--selftest 2`, `--selftest 3` all end in `OK` with width 270.

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (Chain Scratch p2b-6 TS4 25.6B fix51)** into a slot. The first console line must contain `tick_skip 4` and `actor input 270`.

Control log is on in this pack: the empty `debug_ctrl.on` file makes the bot write `indococo_ctrl_debug.csv` next to the exe (one row per physics frame). Delete `debug_ctrl.on` to turn it off.
