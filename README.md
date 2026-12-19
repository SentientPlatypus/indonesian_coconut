# Indonesian Coconut: Rocket League PPO bot (Rust)

![indonesian_coconut air dribbling past Ripple v1.0](assets/indococo_vs_ripple_v1.png)
<p align="center"><img src="assets/highlight.webp" alt="indonesian_coconut highlights" width="100%"></p>

Indonesian Coconut is a 1v1 Rocket League bot trained with PPO on a discrete 90-action lookup table. On this branch it runs on [indococo-ppo](https://github.com/SentientPlatypus/indococo-ppo), a Rust stack built on RocketSim and Burn. It rewards goals, ball velocity toward goal, aerial touches/distance, flip resets, air dribble bumps, demos, boost management, and possession, and trains with self-play against a league of frozen past checkpoints and ported public bots (FR4, Galactus, Megabyte and others), in 1B-step stages with mid-evals every 50M steps, keep-best promotion, and cosine LR decay. indococo-ppo trains about 1.7x faster than upstream rlgymppo_rs (40.8k → 70.1k steps/s on one L4 with TF32 + bf16 critic; see [its benchmark](https://github.com/SentientPlatypus/indococo-ppo#speedup-at-a-glance)).

See the following table for benchmark matches.

## Bots beaten

These are real RLBot matches (separate from sim eval numbers elsewhere in this README).

| Bot | Rank | Checkpoint that beat it | Date beaten | Score | Replay |
|---|---|---|---|---|---|
| Megabyte | SSL | ST25 (`checkpoints_to_test/st25_20728M.bpk`, 20727.5M steps; assumed current BEST) | 2026-11-12 | 14-3 | [ballchasing](https://ballchasing.com/replay/58efe0c3-edc1-46b5-9428-53692f84214e) |
| Ripple v1.1 | Pro | ST8 (`checkpoints_to_test/st8_8666M.bpk`, 8666.3M steps) | 2026-11-05 | 17-1 | [ballchasing](https://ballchasing.com/replay/2fc5fa80-2a16-4905-84b4-c175f72743dc) |
| Ripple v1.0 | SSL | ST8 (`checkpoints_to_test/st8_8666M.bpk`, 8666.3M steps) | 2026-11-06 | 16-3 | [ballchasing](https://ballchasing.com/replay/3be4d259-2550-4ea9-8b78-91c496f819dd) |
| Nexto | Grand Champion | E2G1 (`PPO_POLICY_V4_E2G1.pt`, Python policy) | 2026-09-30 | 42-11 | [ballchasing](https://ballchasing.com/replay/dcdad7bc-640d-4eb7-bfd8-f0634e49cd30) |
| Necto | Champion | pending | pending | pending | pending |
| Element | Diamond | V3 checkpoint (Python policy) | 2025-12-28 | 47-3 | [ballchasing](https://ballchasing.com/replay/41b8d475-dc5a-4488-9144-a2c86c9a649b) |

Rank per the RLBot Discord FAQ (Nov 2026) estimated ranks for botpack v5 bots, which list Megabyte as SSL. Megabyte can adjust its skill to the scoreboard.

The Megabyte game was a 1v1 at DFH Stadium (Indonesian Coconut orange, Megabyte blue; 17 shots to 4, 8 demos to 0). The replay does not name the checkpoint, so the row assumes the current BEST, ST25. Sim finals were already lopsided (ST25 84.0%, ST27 85.2% over 500 games); this real match matches that.

## Positioning

![ST25 vs Ripple v1.1 arena heatmap](indococo_ppo_bot/docs/figures/positions/arena_broadcast_ripple.png)

ST25's positioning vs Ripple v1.1, shown in the 3D Soccar arena. An [interactive 3D arena heatmap](indococo_ppo_bot/docs/figures/positions/arena_heatmap.html) is also available.

![ST25 top-down position density vs Galactus and Ripple v1.1](indococo_ppo_bot/docs/figures/positions/positions_topdown.png)

ST25's top-down position density vs Galactus and Ripple v1.1: us, the opponent, and us while the opponent attacks.

![ST25 height profile vs Galactus and Ripple v1.1](indococo_ppo_bot/docs/figures/positions/positions_height.png)

ST25's side-view height profile vs Galactus and Ripple v1.1, with time spent in each height band.

## Repository layout

| Path | What it is |
|---|---|
| [`indococo_ppo_bot/`](indococo_ppo_bot/README.md) | The Rust bot: rewards (one module each, with parity tests against Python), obs/actions, the trainer (`train`, `import`, `export`, `record`) and the RLBot client. **Start here.** |
| `rlbot_indococo_ppo/` | RLBot v5 package: `bot.toml`, Linux and Windows binaries, `weights/` (paste a `.bpk` here; bundled default is `weights/v2b/actor.bpk`). |
| `rlbot_indococo_ppo_ts4/` | RLBot v5 test pack for the TS4 (30 Hz) policies, currently the final V2k-e rev 7 checkpoint `1797354608` (78,181.7M, `weights/v2ke7_ts4_78182M.bpk`): own `bot.toml`, `indococo-rlbot-ts4(.exe)` built with `--features ts4`, and `weights/`. The TS8 pack above cannot play a TS4 policy. |
| `rlbot_indococo_ppo_ts4_v2kb/` | Same TS4 binaries with the V2k-b weights (`v2kb_seed/1797194517`, 76,313.0M, `weights/v2kb_ts4_76313M.bpk`), the fixed opponent of the V2k-e gate h2h, for hand-testing the gate numbers. Bot name "Indonesian Coconut (V2k-b TS4 76.3B, gate opponent)". |
| `rlbot_indococo_ppo_ts4_v2ke8/` | Same TS4 binaries with V2k-e rev 8 checkpoint `1797388577` (78,732.8M, `weights/v2ke8_ts4_78733M.bpk`) for hand-testing rev 8 against rev 7 and V2k-b. Bot name "Indonesian Coconut (V2k-e r8 TS4 78.7B final)". |
| `rlbot_indococo_ppo_ts4_v2ke11/` | Same TS4 binaries with the newest V2k-e rev 11 checkpoint `1797430371` (78,382.1M, `weights/v2ke11_ts4_78382M.bpk`; 1v1-only training, re-press off, demo drills off). Bot name "Indonesian Coconut (V2k-e r11 TS4 78.4B)". |
| `rlbot_indococo_ppo_ts4_v2ke15/` | Same TS4 binaries with the newest V2k-e rev 15 checkpoint `1797696943` (83,838.2M, `weights/v2ke15_ts4_83838M.bpk`; 1v1-only, hold 0.25, ramp 0.5/6.0, share cap 0.08, no live Galactus). Bot name "Indonesian Coconut (V2k-e r15 TS4 83.8B)". |
| [`checkpoints_to_test/`](checkpoints_to_test/README.md) | Candidate policies as `<name>.bpk` (`adb_832M.bpk`, `430M.bpk`) with results. To test one, copy the `.bpk` into `rlbot_indococo_ppo/weights/` and restart the bot (no flags; the newest file in that folder is the one that runs). |
| [`docs/experiments/`](docs/experiments/REPORT.md) | Research report of every training experiment (R0–R3), with figures, data extracts and `make_figures.py`. |
| [`SPS.md`](SPS.md), [`tools/bench_sps/`](tools/bench_sps/README.md) | One-command trainer speed bench (steps/s) for any Linux/WSL2 machine: builds `indococo-train`, runs the TM14 team config in self-play, appends a row to `results.csv` so machines compare. |
| `collision_meshes/` | RocketSim soccar meshes. The trainer loads them from the repo root; the RLBot binary embeds them. |
| `assets/` | README images. |

## Quick start

```sh
cd indococo_ppo_bot
cargo test --release                       # unit + 33 reward parity tests
cargo build --release --features torch,cuda --bin indococo-train
```

Training, warm start, critic warm-up, evals and deploy are covered in
[`indococo_ppo_bot/README.md`](indococo_ppo_bot/README.md).

## Recent additions

- **Demos-against metric** (Nov 7, 2026): Training and eval metrics now track `Events/Demoed per min` (how often the agent gets demoed) alongside the existing `Events/Demos per min` (demos performed). Eval h2h and rates also report `demos_against_a`, `demos_against_b`, and `demos_against_per_min`.
- **Demo-hunter opponent config** (`config/demo_hunter.toml`): A specialized reward config for fine-tuning aggressive demo-hunting opponents. Heavily weights demo rewards (250 vs 50) with loosened approach gates, designed to teach the main bot demo dodging through sparring rather than penalties. See `EXPERIMENTS.md` for usage.

## External tools

- **RLBot v5 server and GUI**, to run `rlbot_indococo_ppo/` in matches:
  <https://rlbot.org> (download page) or
  <https://github.com/RLBot/core/releases> and
  <https://github.com/RLBot/gui/releases>.
- **RLArenaCollisionDumper**, only to regenerate `collision_meshes/` (for
  example after a Rocket League map update):
  <https://github.com/ZealanL/RLArenaCollisionDumper>. Run it with Rocket
  League open and copy the `.cmf` files into `collision_meshes/soccar/`.
