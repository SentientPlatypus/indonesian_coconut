# rlbot_indococo_ppo_ts4_v2ke8

RLBot v5 test pack for **V2k-e rev 8** (run `v2ke8_ts4`, checkpoint `1797380948`, **78,632.6M** steps, saved 2026-12-15 7:29 PM ET),
packaged so Gene can play it by hand against the rev 7 pack (`../rlbot_indococo_ppo_ts4/`) and the gate opponent (`../rlbot_indococo_ppo_ts4_v2kb/`).
Same binaries, loader and loadout as `../rlbot_indococo_ppo_ts4/` (30 Hz, tick_skip 4, 270-wide obs, dash macro + wheel obs,
one model for 1v1 / 2v2 / 3v3). Only `weights/` and the bot name differ, so all three packs can sit in the RLBot GUI at once.

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (V2k-e r8 TS4 78.6B)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | Identical copies of `../rlbot_indococo_ppo_ts4/` (build stamp `cfbc283+dirty`). Do not pass `--chain-search`. |
| `weights/v2ke8_ts4_78633M.bpk` | `actor.bpk` of `/opt/dlami/nvme/v2/v2ke8_ts4/checkpoints/1797380948` (cumulative_timesteps 78,632,600,000). md5 `43ee03b6602e8ea5bee375c8a5cc095c`. |

Checks run before the push (Linux binary, from this folder): `--selftest 1` and `--selftest 3` print `tick_skip 4`, `actor input 270` and end in `OK`;
`--parity 300` ends in `parity OK`.

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (V2k-e r8 TS4 78.6B)**
into a slot. The first console line must contain `tick_skip 4` and `actor input 270`.

Gate (manual h2h vs `v2kb_seed/1797194517`, 216 games per mode, 2026-12-15): 3v3 6.0% (13-203), 1v1 23.6% (51-165), 2v2 18.5% (40-176),
versus 31.0% / 36.6% / 33.8% for rev 8's start save `1797351110`. Control runs are checking whether rev 8's gate harness is at fault,
so treat these numbers as unconfirmed.
