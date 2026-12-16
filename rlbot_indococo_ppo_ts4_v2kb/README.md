# rlbot_indococo_ppo_ts4_v2kb

RLBot v5 test pack for **V2k-b** (`v2kb_seed/1797194517`, **76,313.0M** steps), the fixed opponent every V2k-e gate head-to-head
plays (216 games per mode). Packaged so Gene can play it by hand and check whether the gate's numbers match real games.
Same binaries, loader and loadout as `../rlbot_indococo_ppo_ts4/` (30 Hz, tick_skip 4, 270-wide obs, dash macro + wheel obs,
one model for 1v1 / 2v2 / 3v3). Only `weights/` and the bot name differ, so both packs can sit in the RLBot GUI at once.

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (V2k-b TS4 76.3B, gate opponent)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | Identical copies of `../rlbot_indococo_ppo_ts4/` (build stamp `cfbc283+dirty`). Do not pass `--chain-search`. |
| `weights/v2kb_ts4_76313M.bpk` | `actor.bpk` of `/opt/dlami/nvme/v2/v2kb_seed/1797194517` (cumulative_timesteps 76,313,000,000). md5 `2e7c6fe18272aec8958d6f80feab5144`. |

Checks run before the push (Linux binary, from this folder): `--selftest 1` and `--selftest 3` print `tick_skip 4`, `actor input 270` and end in `OK`;
`--parity 300` ends in `parity OK`.

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (V2k-b TS4 76.3B, gate opponent)**
into a slot. The first console line must contain `tick_skip 4` and `actor input 270`.

Context (2026-12-15): rev 8's 78,632.6M save scored 6.0% / 23.6% / 18.5% (3v3 / 1v1 / 2v2) against this model, versus
31.0% / 36.6% / 33.8% for rev 8's start save `1797351110`. Control h2h runs are checking whether rev 8's gate harness is at fault.
