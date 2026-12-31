# rlbot_indococo_ppo_ts4_chain_scratch_p2b5_fix51

RLBot v5 test pack for **Chain Scratch Phase 2b-5** (run `chain_scratch_p2b5_ts4`, final checkpoint `1798679559`, **23,817.9M** steps, saved 2026-12-30 8:12 PM ET), using the **deploy-r7 fix51** binaries.
Phase 2b-5 is reward-only on top of 2b-4: chain entry-speed scaling (`entry_speed_scale = true`, `entry_speed_full = 1300.0`, `entry_speed_floor = 0.4`). Everything else matches 2b-4 (`[chain_ball]` window 1.0 s / min speed 1500 uu/s, `[chain_controller]` band 7.0-7.5). 30 Hz decisions (`tick_skip 4`), 270-wide obs, dash macro + wheel obs.

Final 30-row trainer means (`23,809.2M`-`23,817.9M`): `7.83` match chain length (`Events/Chain length @match`), `7.82` overall chain length, `45.7%` qualifying chain-into-ball touch share, `158` uu/s mean chain entry speed (`ChainDash/entry speed mean`), `61%` dirty-touchdown chain-end share, `KL 0.0012`. Trainer counts; a replay parser counts chains differently.

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (Chain Scratch p2b-5 TS4 23.8B fix51)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | Same deploy-r7 binaries as `rlbot_indococo_ppo_ts4_chain_scratch_p2b4_fix51/` (see `rlbot_indococo_ppo_ts4_chain_scratch_p2b3_fix51/README.md` for the fix). Do not pass `--chain-search`. |
| `weights/chain_scratch_p2b5_ts4_23818M.bpk` | `actor.bpk` of `/opt/dlami/nvme/v2/chain_scratch_p2b5_ts4/checkpoints/1798679559` (cumulative_timesteps 23817900000). md5 `9423c67093aaebda644f9daf7ae4c3b5`. |

Checks (Linux binary, from this folder): `--selftest 1`, `--selftest 2`, `--selftest 3` all end in `OK` with width 270.

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (Chain Scratch p2b-5 TS4 23.8B fix51)** into a slot. The first console line must contain `tick_skip 4` and `actor input 270`.

Control log is on in this pack: the empty `debug_ctrl.on` file makes the bot write `indococo_ctrl_debug.csv` next to the exe (one row per physics frame). Delete `debug_ctrl.on` to turn it off.
