# rlbot_indococo_ppo_ts4_v2ke15

RLBot v5 test pack for **V2k-e rev 15** (run `v2ke15_ts4`, checkpoint `1797696943`, **83838.2M** steps, saved 2026-12-19 11:15 AM ET; newest rev 15 save when Gene asked to push it),
packaged so Gene can play it in-game alongside the earlier packs (`../rlbot_indococo_ppo_ts4/`, `../rlbot_indococo_ppo_ts4_v2ke8/`, `../rlbot_indococo_ppo_ts4_v2ke11/`, `../rlbot_indococo_ppo_ts4_v2kb/`).
Same binaries, loader and loadout as `../rlbot_indococo_ppo_ts4/` (30 Hz, tick_skip 4, 270-wide obs, dash macro + wheel obs, one model for 1v1 / 2v2 / 3v3). Only `weights/` and the bot name differ, so all packs can sit in the RLBot GUI at once.

Rev 15 = resumed from rev 14's final save `1797607209` (81,035.0M) with `v2ke_share_cap = 0.08` (up from 0.05), 1v1-only training (`mode_mix = { "1" = 1.0 }`), `v2ke_hold_link_mult = 0.25`, `v2kd_link_ramp_step = 0.5`, `v2kd_link_ramp_cap = 6.0`, demo drills 0.125, re-press faded to 0.0, and live-Galactus CPU port drills removed (both playback drills kept). The run was still training when this was pushed.

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (V2k-e r15 TS4 83.8B)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | Identical copies of `../rlbot_indococo_ppo_ts4/` (build stamp `cfbc283+dirty`). Do not pass `--chain-search`. |
| `weights/v2ke15_ts4_83838M.bpk` | `actor.bpk` of `/opt/dlami/nvme/v2/v2ke15_ts4/checkpoints/1797696943` (cumulative_timesteps 83838200000). md5 `e98138fa5b5fa8f0175e41efe469ee33`. |

Checks run before the push (Linux binary, from this folder): `--selftest 1` and `--selftest 3` print `tick_skip 4`, `actor input 270` and end in `OK`; `--parity 300` ends in `parity OK`.

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (V2k-e r15 TS4 83.8B)**
into a slot. The first console line must contain `tick_skip 4` and `actor input 270`.
