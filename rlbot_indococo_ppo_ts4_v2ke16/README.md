# rlbot_indococo_ppo_ts4_v2ke16

RLBot v5 test pack for **V2k-e rev 16** (run `v2ke16_ts4`, final checkpoint `1797781826`, **86536.4M** steps, saved 2026-12-20 10:50 AM ET).
30 Hz decisions (`tick_skip 4`), 270-wide obs, dash macro + wheel obs, one model for 1v1 / 2v2 / 3v3.

Rev 16 = resumed from rev 15's save `1797724486` (84,736.4M) with `v2ke_hold_link_mult = 0.50` (up from 0.25), `v2ke_share_cap = 0.14` (up from 0.08), 1v1-only training (`mode_mix = { "1" = 1.0 }`), `v2kd_link_ramp_step = 0.5`, `v2kd_link_ramp_cap = 6.0`, live-Galactus CPU port off, and a 30 Hz playback kickoff drill (5 GalactusV2 paths, diagonals weighted 2x).

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (V2k-e r16 TS4 86.5B)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | TS4 binaries (build stamp `cfbc283+dirty`). Do not pass `--chain-search`. |
| `weights/v2ke16_ts4_86536M.bpk` | `actor.bpk` of `/opt/dlami/nvme/v2/v2ke16_ts4/checkpoints/1797781826` (cumulative_timesteps 86536400000). md5 `f57e13176ffd2bec2109b4b74c834b3b`. |

Checks run before the push (Linux binary, from this folder): `--selftest 1` and `--selftest 3` print `tick_skip 4`, `actor input 270` and end in `OK`; `--parity 300` ends in `parity OK`.

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (V2k-e r16 TS4 86.5B)**
into a slot. The first console line must contain `tick_skip 4` and `actor input 270`.
