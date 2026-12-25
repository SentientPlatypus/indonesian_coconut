# rlbot_indococo_ppo_ts4_chain_scratch_v2

RLBot v5 test pack for **Chain Scratch v2** (run `chain_scratch_v2_ts4`, pinned pre-spike peak checkpoint `1798174444`, **5657.7M** steps, saved 2026-12-24 11:54 PM ET).
30 Hz decisions (`tick_skip 4`), 270-wide obs, dash macro + wheel obs, pure chain-dash training (`chain_dash = 80.0` sole weight, `v2ke_hold_link_mult = 1.0`, `v2ke_hold_min_cos = -1.0`, `v2ke_hold_inc_floor = 200.0`, `LR = 1e-4`, 1v1 self-play).

Peak 20-iter metrics at `5657.7M`: `37.22` chain dashes/min, `3.09` mean chain length (`2.96` paid links/chain), `1,976 uu/s` mean exit speed, `0.51%` 2,000+ hold-paid share, `KL 0.0034`.

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (Chain Scratch v2 TS4 5.66B)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | TS4 binaries (build stamp `cfbc283+dirty`). Do not pass `--chain-search`. |
| `weights/chain_scratch_v2_ts4_5658M.bpk` | `actor.bpk` of `/opt/dlami/nvme/v2/chain_scratch_v2_peak_ckpt/1798174444` (cumulative_timesteps 5657700000). md5 `2c33f3b5f822851ad3e3c80d1ae1fe60`. |

Checks run before the push (Linux binary, from this folder): `--selftest 1` and `--selftest 3` print `tick_skip 4`, `actor input 270` and end in `OK`; `--parity 300` shows `0.00%` link-ready mismatch and `104.8/min` floor dashes (`85.6/min` links, `0.0/min` double jumps), with `76.9%` car-1 argmax agreement (< 85% threshold due to near-tied symmetric direction logits under pure-chain rewards).

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (Chain Scratch v2 TS4 5.66B)**
into a slot. The first console line must contain `tick_skip 4` and `actor input 270`.
