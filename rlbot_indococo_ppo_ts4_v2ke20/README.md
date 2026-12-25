# rlbot_indococo_ppo_ts4_v2ke20

RLBot v5 test pack for **V2k-e rev 20** (run `v2ke20_ts4`, final checkpoint `1798054373`, **93736.4M** steps, saved 2026-12-23 2:32 PM ET).
30 Hz decisions (`tick_skip 4`), 270-wide obs, dash macro + wheel obs, one model for 1v1 / 2v2 / 3v3.

Rev 20 = resumed from rev 19's final save `1797983353` (91,936.4M) with `v2ke_share_cap = 0.18` (up from `0.14`), other rev 19 settings unchanged: `v2ke_hold_link_mult = 0.75`, 1v1-only training (`mode_mix = { "1" = 1.0 }`), `v2kd_link_ramp_step = 0.5`, `v2kd_link_ramp_cap = 6.0`, live-Galactus CPU port off, and the 50/50 30 Hz playback kickoff drill (full-speed GalactusV2 paths + 1.25x time-stretched copies).

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (V2k-e r20 TS4 93.7B)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | TS4 binaries (build stamp `cfbc283+dirty`). Do not pass `--chain-search`. |
| `weights/v2ke20_ts4_93736M.bpk` | `actor.bpk` of `/opt/dlami/nvme/v2/v2ke20_ts4/checkpoints/1798054373` (cumulative_timesteps 93736400000). md5 `c1227ee4646fbc0650f906cd782ed4d7`. |

Checks run before the push (Linux binary, from this folder): `--selftest 1` and `--selftest 3` print `tick_skip 4`, `actor input 270` and end in `OK`; `--parity 300` ends in `parity OK`.

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (V2k-e r20 TS4 93.7B)**
into a slot. The first console line must contain `tick_skip 4` and `actor input 270`.
