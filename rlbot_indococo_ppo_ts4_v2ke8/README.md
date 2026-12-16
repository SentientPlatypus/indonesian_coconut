# rlbot_indococo_ppo_ts4_v2ke8

RLBot v5 test pack for **V2k-e rev 8** (run `v2ke8_ts4`, checkpoint `1797388577`, **78,732.8M** steps, saved 2026-12-15 9:36 PM ET; final rev 8 save, the gate stopped the run at 9:59 PM ET),
packaged so Gene can play it by hand against the rev 7 pack (`../rlbot_indococo_ppo_ts4/`) and the gate opponent (`../rlbot_indococo_ppo_ts4_v2kb/`).
Same binaries, loader and loadout as `../rlbot_indococo_ppo_ts4/` (30 Hz, tick_skip 4, 270-wide obs, dash macro + wheel obs,
one model for 1v1 / 2v2 / 3v3). Only `weights/` and the bot name differ, so all three packs can sit in the RLBot GUI at once.

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (V2k-e r8 TS4 78.7B final)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | Identical copies of `../rlbot_indococo_ppo_ts4/` (build stamp `cfbc283+dirty`). Do not pass `--chain-search`. |
| `weights/v2ke8_ts4_78733M.bpk` | `actor.bpk` of `/opt/dlami/nvme/v2/v2ke8_ts4/checkpoints/1797388577` (cumulative_timesteps 78,732,800,000). md5 `e7bc07cc2677f3b11ec22e76edd937de`. |

Checks run before the push (Linux binary, from this folder): `--selftest 1` and `--selftest 3` print `tick_skip 4`, `actor input 270` and end in `OK`;
`--parity 300` ends in `parity OK`.

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (V2k-e r8 TS4 78.7B final)**
into a slot. The first console line must contain `tick_skip 4` and `actor input 270`.

Gate (h2h vs `v2kb_seed/1797194517`, 216 games per mode, 2026-12-15), against 31.0% / 36.6% / 33.8% for rev 8's start save `1797351110`:
- `1797380948` (78,632.6M): 3v3 6.0%, 1v1 23.6%, 2v2 18.5% (manual rerun).
- `1797385813` (78,682.7M): 3v3 16.7%, 1v1 28.2%, 2v2 19.4%.
- `1797388577` (78,732.8M, these weights): 3v3 10.6% (23-193), 1v1 29.6% (64-152), 2v2 19.0% (41-175). The gate stopped the trainer on this save.
A control with rev 7's harness on `1797380948` gave 1v1 25.0% / 2v2 22.2%, so the harness is fine and the drop is real.
The previous weights (78,632.6M) are in `../checkpoints_to_test/v2ke8_ts4_78633M.bpk`.
