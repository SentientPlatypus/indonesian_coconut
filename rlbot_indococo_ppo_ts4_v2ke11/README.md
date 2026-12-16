# rlbot_indococo_ppo_ts4_v2ke11

RLBot v5 test pack for **V2k-e rev 11** (run `v2ke11_ts4`, checkpoint `1797430371`, **78,382.1M** steps, saved 2026-12-16 9:12 AM ET; the newest rev 11 save when Gene asked to push it at 10:22 AM ET),
packaged so Gene can play it by hand against the rev 7 pack (`../rlbot_indococo_ppo_ts4/`), the rev 8 pack (`../rlbot_indococo_ppo_ts4_v2ke8/`) and the gate opponent (`../rlbot_indococo_ppo_ts4_v2kb/`).
Same binaries, loader and loadout as `../rlbot_indococo_ppo_ts4/` (30 Hz, tick_skip 4, 270-wide obs, dash macro + wheel obs,
one model for 1v1 / 2v2 / 3v3). Only `weights/` and the bot name differ, so all packs can sit in the RLBot GUI at once.

Rev 11 = rev 8's start save `1797351110` (78,131.6M) with re-press off (`[repress] enabled = false`), both demo drills at weight 0,
the drill slice back to 0.10, and 1v1-only training (`[team] mode_mix = { "1" = 1.0 }`, Gene 2026-12-16). The run was still training when this was pushed.

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (V2k-e r11 TS4 78.4B)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | Identical copies of `../rlbot_indococo_ppo_ts4/` (build stamp `cfbc283+dirty`). Do not pass `--chain-search`. |
| `weights/v2ke11_ts4_78382M.bpk` | `actor.bpk` of `/opt/dlami/nvme/v2/v2ke11_ts4/checkpoints/1797430371` (cumulative_timesteps 78,382,100,000). md5 `f67b9a79c8bbdc95b59724b53c1e096c`. |

Checks run before the push (Linux binary, from this folder): `--selftest 1` and `--selftest 3` print `tick_skip 4`, `actor input 270` and end in `OK`; `--parity 300` ends in `parity OK`.

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (V2k-e r11 TS4 78.4B)**
into a slot. The first console line must contain `tick_skip 4` and `actor input 270`.

Gate (1v1 h2h vs `v2kb_seed/1797194517`, 216 games, the gate scored 1v1 only), against 36.6% (79-137) for the start save `1797351110`:
- `1797406591` (78,181.7M): 32.9% (71-145).
- `1797412608` (78,231.8M): 31.5% (68-148).
- `1797417585` (78,281.9M): 32.9% (71-145).
- `1797424012` (78,332.0M): 38.4% (83-133).
- `1797430371` (78,382.1M, these weights): 34.7% (75-141).
2v2 and 3v3 were not scored for rev 11.
