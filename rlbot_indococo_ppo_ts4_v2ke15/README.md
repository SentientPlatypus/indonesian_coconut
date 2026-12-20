# rlbot_indococo_ppo_ts4_v2ke15

RLBot v5 test pack for **V2k-e rev 15** (run `v2ke15_ts4`, checkpoint `1797724486`, **84736.4M** steps, saved 2026-12-19 6:54 PM ET; newest rev 15 save before starting rev 16).
30 Hz decisions (`tick_skip 4`), 270-wide obs, dash macro + wheel obs, one model for 1v1 / 2v2 / 3v3.

Rev 15 = resumed from rev 14's final save `1797607209` (81,035.0M) with `v2ke_share_cap = 0.08` (up from 0.05), 1v1-only training (`mode_mix = { "1" = 1.0 }`), `v2ke_hold_link_mult = 0.25`, `v2kd_link_ramp_step = 0.5`, `v2kd_link_ramp_cap = 6.0`, demo drills 0.125, re-press faded to 0.0, and live-Galactus CPU port drills removed (both playback drills kept).

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (V2k-e r15 TS4 84.7B)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | TS4 binaries (build stamp `cfbc283+dirty`). Do not pass `--chain-search`. |
| `weights/v2ke15_ts4_84736M.bpk` | `actor.bpk` of `/opt/dlami/nvme/v2/v2ke15_ts4/checkpoints/1797724486` (cumulative_timesteps 84736400000). md5 `3bd5b07cc6585510bfa2f3eb853c7fb1`. |

Checks run before the push (Linux binary, from this folder): `--selftest 1` and `--selftest 3` print `tick_skip 4`, `actor input 270` and end in `OK`; `--parity 300` ends in `parity OK`.

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (V2k-e r15 TS4 84.7B)**
into a slot. The first console line must contain `tick_skip 4` and `actor input 270`.
