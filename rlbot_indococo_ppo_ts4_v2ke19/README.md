# rlbot_indococo_ppo_ts4_v2ke19

RLBot v5 test pack for **V2k-e rev 19** (run `v2ke19_ts4`, final checkpoint `1797983353`, **91936.4M** steps, saved 2026-12-22 6:49 PM ET).
30 Hz decisions (`tick_skip 4`), 270-wide obs, dash macro + wheel obs, one model for 1v1 / 2v2 / 3v3.

Rev 19 = resumed from rev 18's final save `1797922165` (90,136.4M) with rev 18's settings unchanged: `v2ke_hold_link_mult = 0.75`, `v2ke_share_cap = 0.14`, 1v1-only training (`mode_mix = { "1" = 1.0 }`), `v2kd_link_ramp_step = 0.5`, `v2kd_link_ramp_cap = 6.0`, live-Galactus CPU port off, and the 50/50 30 Hz playback kickoff drill (full-speed GalactusV2 paths + 1.25x time-stretched copies).

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (V2k-e r19 TS4 91.9B)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | TS4 binaries (build stamp `cfbc283+dirty`). Do not pass `--chain-search`. |
| `weights/v2ke19_ts4_91936M.bpk` | `actor.bpk` of `/opt/dlami/nvme/v2/v2ke19_ts4/checkpoints/1797983353` (cumulative_timesteps 91936400000). md5 `b0d75828f740280ff3de67d4cd2c867a`. |

Checks run before the push (Linux binary, from this folder): `--selftest 1` and `--selftest 3` print `tick_skip 4`, `actor input 270` and end in `OK`; `--parity 300` ends in `parity OK`.

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (V2k-e r19 TS4 91.9B)**
into a slot. The first console line must contain `tick_skip 4` and `actor input 270`.
