# rlbot_indococo_ppo_ts4_chain_scratch_p2b3_fix51

RLBot v5 test pack for **Chain Scratch Phase 2b-3** (run `chain_scratch_p2b3_ts4`, final checkpoint `1798585380`, **20,207.7M** steps, saved 2026-12-29 6:03 PM ET).
30 Hz decisions (`tick_skip 4`), 270-wide obs, dash macro + wheel obs, 1v1 self-play. Rewards: `chain_dash = 20.0` plus match rewards (`touch 100`, `vel_ball_to_goal 50`, `goal 6500`, `possession 300`, ...), chain-into-ball bonus (`[chain_ball]` window 0.3 s, min speed 1800, 1.5x-3x, `full_links = 5`), chain-length controller (`[chain_controller]` band 6.0-6.5), `v2ke_hold_link_mult = 1.0`, `v2ke_hold_min_cos = -1.0`, `v2ke_hold_inc_floor = 200.0`, `policy_lr = 5e-5`.

Final 30-row trainer means at `20,207.7M`: `6.649` mean chain length in matches (`Events/Chain length @match`), `6.645` overall chain length, `7.93` tick chain length @1v1, `42.11` chain dashes/min, `0.187` goals/min, `19.8%` qualifying chain-into-ball touch share, `KL 0.0012`. These are trainer counts; a replay parser counts chains differently.

| File | Purpose |
|---|---|
| `bot.toml` | **Indonesian Coconut (Chain Scratch p2b-3 TS4 20.2B fix51)**; plain launch, no flags. |
| `indococo-rlbot-ts4.exe` / `indococo-rlbot-ts4` | TS4 binaries, rebuilt from the fix51 source (deploy-r7; build stamp `unknown+dirty`, built from an untracked source copy). Do not pass `--chain-search`. |
| `weights/chain_scratch_p2b3_ts4_20208M.bpk` | `actor.bpk` of `/opt/dlami/nvme/v2/chain_scratch_p2b3_ts4/checkpoints/1798585380` (cumulative_timesteps 20207700000). md5 `9495e56f1e1addc5b25be298bc4722a3`. |

Checks run before the push (Linux binary, from this folder): `--selftest 1`, `--selftest 2` and `--selftest 3` load this `.bpk`, print `actor input 270`, `obs_wheels true`, `dash_macro true`, `tick_skip 4` and end in `OK`; `--parity 300` shows `0.01%` link-ready mismatch and `110.0/min` floor dashes (`98.2/min` links, `0.0/min` double jumps) on the agent-driven car, with `83.8%` car-1 argmax agreement (< 85% threshold; the trainer-driven control leg of the same run is `85.8%`, and the 5.66B pack measured `76.5%`).

Install: copy this whole folder to Windows, add `bot.toml` in the RLBot GUI, drag **Indonesian Coconut (Chain Scratch p2b-3 TS4 20.2B fix51)**
into a slot. The first console line must contain `tick_skip 4` and `actor input 270`.

## fix51 (deploy-r7)
Same weights as `rlbot_indococo_ppo_ts4_chain_scratch_p2b3/` (md5 `9495e56f1e1addc5b25be298bc4722a3`), new binaries.

Change: the RLBot agent now keeps a running own-car `air_time_since_jump` and writes it to obs col 51 at each decision (`rlgymppo-rlbot/src/agent.rs`, patch `indococo_ppo_bot/v2/patches/indococo-ppo-rlbot-airtime.patch`, applied by `v2/setup_third_party.sh`). Before, once the packet's `dodge_timeout` was -1 after a dodge, the `rlbot-rocketsim` enricher set `air_time_since_jump` to 1.25, while the trainer keeps the real elapsed time. While `dodge_timeout >= 0` the counter follows the enricher's reconstruction; after that it adds 1/120 s per physics frame, and resets to 0 on the ground, during the initial jump, or when the car has not jumped. The value is capped at 1.25 like the trainer obs. `DEPLOY_REV` is `deploy-r7`.

Checks (Linux binary, from this folder): `--selftest 1`, `--selftest 2`, `--selftest 3` all end in `OK` with `actor input 270`, `tick_skip 4`, `deploy-r7`. `--parity 300`: parity OK; car-1 argmax agreement 95.7% (trainer-driven control), 96.1% (agent drives car 1, one packet per frame), 95.4% (two packets per frame), vs 83.8% / 84.1% / 84.2% for the p2b-3 pack.
Offline deploy-path harness with the two harness corrections (controls kept across `pre_step_neutral`, history packets), no trainer-obs substitution, 15 min: final chain length 9.18 (seed 1) and 9.49 (seed 2), vs 9.29 / 9.55 when col 51 was forced to the trainer value, and 9.25 for the trainer step.
