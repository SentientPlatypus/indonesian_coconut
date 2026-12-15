# checkpoints_to_test/

Policy weights worth testing, one `<name>.bpk` per checkpoint. New candidates get added here the same way.

## How to test one

1. Keep a single RLBot bot folder: either [`rlbot_indococo_ppo/`](../rlbot_indococo_ppo/) on this branch, or the folder from the [adb-832m release](https://github.com/SentientPlatypus/indonesian_coconut/releases/tag/adb-832m).
2. On this branch, `rlbot_indococo_ppo/` ships a bundled V2b (`weights/v2b`) and a flagless `bot.toml`. To try another `.bpk`, just copy it into `rlbot_indococo_ppo/weights/` (for example `weights/v2f2_77065M.bpk`) and restart the bot; dash macro, wheel obs and tick skip 8 are on by default. A 348-wide actor also turns on the V2e obs columns and the in-step link trigger (V2f2 deploy-r5 on the pack binaries), with no flags. If an older paste such as `v2e_79470M.bpk` is still in `weights/`, remove or rename it: the bot loads the newest file by mtime. The `weights/<name>/actor.bpk` layout still works. See [its README](../rlbot_indococo_ppo/README.md). Use the pack binaries from this branch for a 348-wide V2f2/V2e file; the [adb-832m release](https://github.com/SentientPlatypus/indonesian_coconut/releases/tag/adb-832m) folder cannot load it. For older 270-wide files in that release folder, copy over `<bot>/weights/actor.bpk` instead.
3. Restart the bot (or the match). Weights load only at startup.

**Compatibility:** a `.bpk` only works with binaries built for the same obs, action and network layout. Every file here uses `V2DefaultObs`, the indococo action set and the current actor network. The `indococo-rlbot`/`.exe` binaries in `rlbot_indococo_ppo/` pick the obs from the actor's input width (92, 106, team-ext 235, team-ext + prediction 270, V2e 348 = 270 + 78 wheel / suspension / flip columns), so they run all of them; `tm*` files are team models that also play 1v1. Auto-discovered pack weights must be 270- or 348-wide; a mismatch is a hard error, never a silent fallback. If the obs, actions or network change, rebuild the binaries and say so here.

## Checkpoints

Headless evals use seed 424242, the air-time clamp on (as deployed), a fresh engine per game and mirrored seeds. Pool = 400 games per opponent, win %.

**Current references:** 1v1 BEST is ST25 (`st25_20728M.bpk` below). **team_best** is the TM13 official-finals checkpoint (`tm13_62386M.bpk`, `exp_TM13/checkpoints/1795863914`, 62386.1M, user-approved 2026-11-28 12:28 PM ET, America/New_York). TM11, TM12, the TM13 last checkpoint (`tm13_62957M.bpk`), the TM14 final (`tm14_65386M.bpk`), the V2b final (`v2b_67386M.bpk`), the V2c mid-checkpoint (`v2c_70712M.bpk`), and the V2d mid-checkpoint (`v2d_74841M.bpk`), the V2e mid-checkpoint (`v2e_79470M.bpk`), the V2f2 mid-checkpoint (`v2f2_77065M.bpk`), and the V2g2 final (`v2g2_79841M.bpk`) were exported and not promoted. The RLBot pack on this branch (`rlbot_indococo_ppo/`) ships the V2b final as `weights/v2b` and loads the newest `.bpk` in `weights/` with dash macro and wheel obs on in every mode. Every `*.bpk` in this folder should have a heading in this file.



### v2ke7_ts4_78182M.bpk

| | |
|---|---|
| Lineage | **Final** V2k-e rev 7 checkpoint (`v2ke7_ts4/checkpoints/1797354608`, 78,181.7M steps, saved 2026-12-15 12:10 PM ET; rev 7 stopped 12:26 PM ET for rev 8; seeded from V2k-d 77,465.3M; 10% drill slice; normal-game chain cap 5%; 270-wide obs, dash macro + wheel obs on). **TS4 (30 Hz) only**: play it with [`rlbot_indococo_ppo_ts4/`](../rlbot_indococo_ppo_ts4/), not the TS8 pack. **Not promoted**: team_best stays TM13 62386.1M. Testing notes: [`v2ke7_ts4_78182M.md`](v2ke7_ts4_78182M.md). |
| H2H | Not gated: its recovery-gate h2h vs `1797194517` was cut off when rev 7 stopped. Last gate PASS: `1797351110` (78,131.6M) 31.0% 3v3 / 36.6% 1v1 / 33.8% 2v2. |
| md5 / sha256 | `5c6b4da26fcbad44b3bb5ab69728f5f4` / `2488ec0d0ff1ba5ac6a8b8c887aafaaad36e21d95a2a76422d8e48d4e05d133c` |

### v2ke7_ts4_78031M.bpk

| | |
|---|---|
| Lineage | V2k-e rev 7 live mid-run checkpoint (`v2ke7_ts4/checkpoints/1797344012`, 78,031.4M steps; seeded from V2k-d 77,465.3M; 10% drill slice; normal-game chain cap 5% since 77,630M; 270-wide obs, dash macro + wheel obs on). **TS4 (30 Hz) only**: play it with [`rlbot_indococo_ppo_ts4/`](../rlbot_indococo_ppo_ts4/), not the TS8 pack. **Not promoted**: team_best stays TM13 62386.1M. Testing notes: [`v2ke7_ts4_78031M.md`](v2ke7_ts4_78031M.md). |
| H2H | Recovery gate vs `1797194517` (v2kb_seed, the rev 7 gate opponent) (2026-12-15 9:42 AM ET): 29.2% 3v3 (63-153) / 36.6% 1v1 (79-137) / 25.5% 2v2 (55-161), PASS. |
| md5 / sha256 | `d0d10998759b1d42e8ecccd2bb43ec9f` / `e873f249f2e3b38fb3833cf9ad6eaf3b5b035f830d18845b2545862a79c353ea` |

### v2kd_ts4_77465M.bpk

| | |
|---|---|
| Lineage | V2k-d live mid-run checkpoint (`v2kd_ts4/checkpoints/1797257421`, 77,465.3M steps; 270-wide obs, dash macro + wheel obs on; hop fix 2b746af). **TS4 (30 Hz) only**: play it with [`rlbot_indococo_ppo_ts4/`](../rlbot_indococo_ppo_ts4/), not the TS8 pack. **Not promoted**: team_best stays TM13 62386.1M. Testing notes: [`v2kd_ts4_77465M.md`](v2kd_ts4_77465M.md). |
| H2H | Reported vs rollback `1797194517`: 42.6% 1v1 / 24.1% 2v2 / 13.9% 3v3 (below the 45% kill line). |
| md5 / sha256 | `e407f17e51071895a3cb9f3dd7bbc3e9` / `933cfa244e888303fd0febfca35732e8ab2d27d31785c050b510f87654fe4d4c` |

### v2j_ts4_75912M.bpk

| | |
|---|---|
| Lineage | V2j Step 2 live mid-run checkpoint (`v2j_ts4/checkpoints/1797174365`, 75,912.2M steps, +471.0M into TS4 from the TS6 final 75,441.2M; 270-wide obs, dash macro + wheel obs on). **TS4 (30 Hz) only**: play it with [`rlbot_indococo_ppo_ts4/`](../rlbot_indococo_ppo_ts4/), not the TS8 pack. **Not promoted**: team_best stays TM13 62386.1M. Testing notes: [`v2j_ts4_75912M.md`](v2j_ts4_75912M.md). |
| H2H | None yet for this mid-run checkpoint. |
| md5 / sha256 | `a999757a849cf704a8466e30cb731a49` / `142683a7aa98b0cd7570a3f3086be6bc52566c3b3c8a020d36c184d7a70a6fac` |

### v2i_76064M.bpk

| | |
|---|---|
| Lineage | V2i peak-A-links checkpoint (`exp_V2i/checkpoints/1797042648`, 76063.7M steps, +601.2M from V2h 75,462.5M; 270-wide V2d inputs, dash macro + wheel obs on, async CPU search distillation with 10% aux cap). **Not promoted**: team_best stays TM13 62386.1M. Testing notes: [`v2i_76064M.md`](v2i_76064M.md). Copy into [`rlbot_indococo_ppo/weights/`](../rlbot_indococo_ppo/) and run either `bot.toml` (raw policy) or `bot_chain_search.toml` (live chain search on top). |
| H2H | A-links eval at 76,063.7M (2,000 g vs TM13, no search): 1v1 **60.8%**, 2v2 **51.7%**, 3v3 **43.2%**, pooled A-links **0.0734 / car-min** (1v1 0.0813, 2v2 0.0733, 3v3 0.0699, mean chain len 1.046). Mid-eval vs V2d (104 g): 1v1 **47.1%**, 2v2 **45.2%**, 3v3 **31.1%**. |
| md5 / sha256 | `24982bfee4801c4b7a388a709f3f1803` / `90e1ad08d29c6ca8a92f339677dc45d979194f0052076eeeca77ba2d8c3faf7b` |

### v2g2_79841M.bpk

| | |
|---|---|
| Lineage | V2g2 final (V2g continued from a V2g checkpoint, V2g from V2d 74,841.2M; 270-wide V2d inputs, V2e obs and link trigger off, ts8 dash macro, wheel-contact obs; first run that pays only for real two-wheel links, stay-down hold, Titan press-pose chain seeds, Galactus defence drills), `exp_V2g2/checkpoints/1796756603` (79841.3M steps), run ended 2026-12-08 2:07 PM ET. **Not promoted**: team_best stays TM13 62386.1M. Testing notes: [`v2g2_79841M.md`](v2g2_79841M.md). Play it in-game by copying it into [`rlbot_indococo_ppo/weights/`](../rlbot_indococo_ppo/) with the deploy-r5 pack binaries; it loads as a 270-wide actor like `v2d_74841M.bpk`, no flags. |
| H2H | Final mid at 79,841.3M (104 g): vs TM13 1v1 **62.5%** (65-39), 2v2 **61.5%** (64-40), 3v3 **47.1%** (49-55). vs V2d 1v1 **46.2%** (48-56), 2v2 **40.4%** (42-62), 3v3 **36.5%** (38-66). vs Galactus (sim, 104 g 1v1): **28.8%** (30-74). A-links 0.170 per car-min (V2d 0.116), mean chain length 1.02. |
| md5 / sha256 | `176a06da3d1cf278bff2bbe4068f8626` / `e63ee803f07033d3e633519deff9def61731f8e3946fdb1dd29b48c035df8e8e` |

### v2f2_77065M.bpk

| | |
|---|---|
| Lineage | V2f2 mid-checkpoint of the still-running run (PPO from V2d 75,542.6M on RocketGPU CUDA; 348-wide obs, V2f2 deploy-r5 windowed 2-tick never-drop link trigger, V2f reward/setter config), `exp_V2f2/checkpoints/1796611148` (77065.7M steps). **Not promoted** (not a final): team_best stays TM13 62386.1M. Testing notes: [`v2f2_77065M.md`](v2f2_77065M.md). Play it in-game by copying over the current [`rlbot_indococo_ppo/`](../rlbot_indococo_ppo/) binaries (deploy-r5, 348-wide auto-detect; do not replace the pack default, and do not use a pre-deploy-r5 exe if you want the V2f2 trigger). |
| H2H | Mid-eval at 77,065.7M vs TM13 (104 g, dash macro + wheels on): 1v1 **75.0%** (78-26), 2v2 **67.3%** (70-34), 3v3 **58.7%** (61-43). vs V2d (104 g): 1v1 **51.9%** (54-50), 2v2 **49.0%** (51-53), 3v3 **50.5%** decisive (52-51, 1 draw). vs Galactus (sim, 104 g 1v1): **29.8%** (31-73), V2d baseline 22-82. Dodges vs TM13: 18.3 / 14.7 / 14.4 per car-min. |
| md5 / sha256 | `b637ee5a94d675f9b56a77fe43907496` / `a91c2579c693c8fad2de11d89c43be743fb00c8995f2a7764da543e3ab675a37` |

### v2e_79470M.bpk

| | |
|---|---|
| Lineage | V2e mid-checkpoint of the still-running run (PPO from V2d 75,542.6M on RocketGPU CUDA; 348-wide obs, in-step link trigger, net-chain pay; air-dribble resume at 75,863.3M with `air_dribble_carry` + `air_dribble_roof`; same ts8 dash macro and wheel-contact `on_ground` as V2d), `exp_V2e/checkpoints/1796528061` (79470.5M steps). **Not promoted** (not a final): team_best stays TM13 62386.1M. Testing notes: [`v2e_79470M.md`](v2e_79470M.md). Play it in-game by copying over the current [`rlbot_indococo_ppo/`](../rlbot_indococo_ppo/) binaries (348-wide auto-detect; do not replace the pack default, and do not use a pre-V2e Windows exe). |
| H2H | Mid-eval at 79,470.5M vs TM13 (104 g, dash macro + wheels on): 1v1 **91.3%** (95-9), 2v2 **90.4%** (94-10), 3v3 **80.8%** (84-20). vs V2d (104 g): 1v1 **70.2%** (73-31), 2v2 **83.7%** (87-17), 3v3 **69.2%** (72-32). |
| md5 / sha256 | `9512a355b4e2e805fcc07312e4d0c1b8` / `82989503e3a387ca03145080994cd96a286da252dda0ac480d54fe905a047a46` |

### v2d_74841M.bpk

| | |
|---|---|
| Lineage | V2d mid-checkpoint of the still-running run (PPO from V2c final 71013.5M on RocketGPU CUDA; chain-dash pay x(1+k) cap 4 with min-gain / monotone / low-boost gates, boost_waste, victim 0.75, playmaking demo/bump, low_air_turn + low_boost_live starts, mode mix 0.20/0.35/0.45; same ts8 dash macro, wheel-contact obs as V2c; 270-wide pred obs), `exp_V2d/checkpoints/1796398174` (74841.2M steps). **Not promoted** (not a final): team_best stays TM13 62386.1M. Testing notes: [`v2d_74841M.md`](v2d_74841M.md). Play it in-game by copying over the V2b-capable [`rlbot_indococo_ppo/`](../rlbot_indococo_ppo/) binaries (do not replace the pack default). |
| H2H | Mid-eval at 74,841.2M vs TM13 (104 g, dash macro + wheels on): 1v1 **76.0%** (79-25), 2v2 **60.6%** (63-41), 3v3 **65.4%** (68-36). vs V2c at launch (56 g): 1v1 **53.6%** (30-26), 2v2 **51.8%** (29-27), 3v3 **43.6%** (24-31, 1 draw). |
| md5 / sha256 | `65974c93c3adc5eabc09fc9526bdff52` / `5de874747c3bbf97498134ba98e7ba7e5a687b75758f4b52271d7a04facdf599` |

### v2c_70712M.bpk

| | |
|---|---|
| Lineage | V2c mid-checkpoint of the still-running run (PPO from V2b final 67386.2M on RocketGPU CUDA; role terms back, Titan-style demos, angled / recovery / demo-chase starts, wavedash metric 0.25 s; same ts8 dash macro, wheel-contact obs, chain_dash 40, vel_ball_to_goal 6 as V2b; 270-wide pred obs), `exp_V2c/checkpoints/1796310396` (70712.9M steps). **Not promoted** (not a final): team_best stays TM13 62386.1M. Testing notes: [`v2c_70712M.md`](v2c_70712M.md). Play it in-game by copying over the V2b-capable [`rlbot_indococo_ppo/`](../rlbot_indococo_ppo/) binaries (do not replace the pack default). |
| H2H | Mid-eval at 70,712.9M vs TM13 (104 g, dash macro + wheels on): 1v1 **69.2%** (72-32), 2v2 **70.2%** (73-31), 3v3 **63.5%** (66-38). vs V2b final (56 g): 1v1 / 2v2 / 3v3 all **50.0%** (28-28). |
| md5 / sha256 | `31a1d040ec330726dea486a8327f5a1a` / `e63ee3b5375a8727a67f49265bf8681efceeb884f01be7576c02ef89c4fdf5a0` |

### v2b_67386M.bpk

| | |
|---|---|
| Lineage | V2b final (PPO from TM13 62386.1M on RocketGPU CUDA, 5B cap; from 63,708.8M: ts8 dash macro, wheel-contact obs, chain_dash reward 40, vel_ball_to_goal 6; 270-wide pred obs), `exp_V2/checkpoints/1796211465` (67386.2M steps). **Not promoted**: team_best stays TM13 62386.1M. Testing notes and flags: [`v2b_67386M.md`](v2b_67386M.md). Play it in-game with [`rlbot_indococo_ppo/`](../rlbot_indococo_ppo/) (`weights/v2b`, dash macro and wheel obs on). |
| H2H | Last mid-eval vs TM13 (104 g, dash macro + wheels on): 1v1 **70.2%** (73-31), 2v2 **68.3%** (71-33), 3v3 **67.3%** (70-34). V2b-era mid means: 1v1 59.9% (from 65,011.4M), 2v2 61.2%, 3v3 59.8%. One-off 216 g at 64,811.0M: vs TM13 55.6% (120-96), vs Ripple 75.9% (164-52). |
| md5 / sha256 | `0108578d7775c8da8578708cbc19c4d7` / `4b2e32115f09f8404e667c560a41f541527527badfc6098298ad73f30b29723b` |

### tm14_65386M.bpk

| | |
|---|---|
| Lineage | TM14 final (GCO: all non-goal terms annealed to 0 over the first 500M; TM14b from 63,909.2M = GCO + `chain_dash` weight 40, collection overlap on, commit c04a547; 270-wide pred obs), `exp_TM14/checkpoints/1795959693` (65386.1M steps). Warm start was the TM13 official-finals checkpoint (62386.1M); BT pinned to TM10 all run. **Not promoted**: team_best stays TM13 62386.1M. |
| H2H | Official 504-g `tm14_final/` panel vs TM10: 2v2 **59.3%** (299-205), 3v3 **55.7%** (279-222). vs TM9 (400 g, report only): 60.3% / 56.3%. 1v1 vs ST25 **58.1%** (504 g). `TEAM_PROMOTE.json` promote true (vs TM10), score 0.4795, ext 0.384 vs 0.345. |
| Nexto / Necto / Galactus | Nexto 2v2 **68.8%** (347-157), 3v3 **61.3%** (309-195). Necto 2v2 **94.8%**, 3v3 **96.6%**. Galactus 2v2 **13.7%** (35-221 of 256), 3v3 **9.8%** (25-231 of 256), 1v1 **61.3%** (309-195 of 504); TM10 on the same panel 9.8% / 7.8%. Megabyte 2v2 **16.0%** (41-215). C++ fidelity py_exact 1v1 / 2v2 / 3v3: 0.3225 / 0.145 / 0.1225. |
| md5 / sha256 | `92ac08d422d4319de1a528b3217a52c2` / `411613f0c2fe1d319bbb66d91ee68ec2d9a528496dfac3f2c7fbda14bca07ad4` |

### tm13_62386M.bpk (current team_best)

| | |
|---|---|
| Lineage | TM13 official-finals checkpoint (GCO-lite, Galactus PFSP, entropy 0.008, pre-goal banks / lever 4; 270-wide pred obs), `exp_TM13/checkpoints/1795863914` (62386.1M steps). Distinct from the later end-of-run `tm13_62957M.bpk`. Warm start was the TM10 final; BT pinned to TM10 all run. **Promoted** to team_best, user-approved 2026-11-28 12:28 PM ET (America/New_York). The running TM14 trainer keeps its TM10 BT pin. |
| H2H | Official 504-g `tm13_final/` panel vs TM10: 2v2 **55.6%** (280-224), 3v3 **56.0%** (282-222), mean 0.5575. 1v1 vs ST25 **56.2%** (283-221 of 504). |
| Nexto / Necto / Galactus | Official panel: Nexto 2v2 **65.1%** (328-176 of 504), 3v3 **55.8%** (280-222, 2 draws). Necto 2v2 **96.4%** (486-18), 3v3 **94.6%** (477-27). Galactus 2v2 **20.3%** (52-204 of 256), 3v3 **8.20%** (21-235 of 256), 1v1 **50.4%** (254-250 of 504). Megabyte 2v2 **17.6%** (45-211 of 256). 3v3 kickoff vs Nexto at 1.5 s: win 0.232 / loss 0.318 (criterion passed). |
| sha256 | `3af43ac01236b83f0eb2aeacea761c2ce3ac353779c551efad6fae764267f530` |

### tm13_62957M.bpk

| | |
|---|---|
| Lineage | TM13 last checkpoint at END (GCO-lite, Galactus PFSP, entropy 0.008, pre-goal banks / lever 4; 270-wide pred obs), `exp_TM13/checkpoints/1795877497` (62957.3M steps). Warm start was the TM10 final; BT pinned to TM10 all run. **Not promoted.** Official 504-game `tm13_final/` panel and current team_best used an earlier checkpoint, `1795863914` (62386.1M, `tm13_62386M.bpk`). |
| H2H | End-of-run mid (200 g) vs TM10: 2v2 **54.0%** (108-92), 3v3 **55.3%** (110-89, 1 draw), mean 0.5464. Official 504-g panel at 62386.1M vs TM10: 2v2 **55.6%** (280-224), 3v3 **56.0%** (282-222), mean 0.5575. 1v1 vs ST25: mid **52.0%** (104-96 of 200); official **56.2%** (283-221 of 504). |
| Nexto / Necto / Galactus | End-of-run mid (200 g, Necto/Mega 104 g): Nexto 2v2 **70.5%** (141-59), 3v3 **62.0%** (124-76); Necto 2v2 **97.1%**, 3v3 **96.2%**. Galactus 2v2 **17.0%** (34-166), 3v3 **14.5%** (29-171), 1v1 **53.0%** (106-94). Megabyte 2v2 **20.2%** (21-83). 3v3 kickoff vs Nexto at 1.5 s: win 0.175 / loss 0.305 (win side of the criterion failed). Official 504-g / 256-g Galactus panel at 62386.1M: Nexto 65.1% / 55.8%, Galactus 20.3% / 8.20% / 1v1 50.4%, kickoff 1.5 s win 0.232 / loss 0.318 (passed). |
| sha256 | `863668f9c301222e9a7bc3800be25ad37b668ec65edcb6be382e552b339cbb35` |

### tm12_62957M.bpk

| | |
|---|---|
| Lineage | TM12 final (Nexto training kickoff_script + kickoff setter; 270-wide pred obs), last checkpoint at END, `exp_TM12/checkpoints/1795745739` (62957.3M steps). Warm start was the TM10 final; BT pinned to TM10 all run. **Not promoted** (official gate failed: mean h2h 0.5159 < 0.52). team_best stays TM10. |
| H2H | vs TM10 (504 g): 2v2 **50.0%** (252-252), 3v3 **53.2%** (268-236). vs TM9 (400 g): 2v2 **57.5%** (230-170), 3v3 **54.8%** (219-181). 1v1 vs ST25 **53.8%** (271-233 of 504). |
| Nexto / Necto / Galactus | Nexto 2v2 **67.9%** (342-162), 3v3 **56.7%** (286-218); Necto 2v2 **96.2%**, 3v3 **95.6%** (504 g). Galactus 2v2 **16.0%** (41-215 of 256), 3v3 **8.98%** (23-233 of 256), 1v1 **47.8%** (241-263 of 504). Megabyte 2v2 **14.5%** (37-219 of 256). 3v3 kickoff vs Nexto at 1.5 s: win 0.147 / loss 0.385 (criterion failed). |
| sha256 | `b461ad9ee423a030fb64e623ae2f1586e1db9787dc11cea83dbcc93f8aa773a5` |

### tm11_62386M.bpk

| | |
|---|---|
| Lineage | TM11 mid checkpoint at 62,386.1M, `exp_TM11/checkpoints/1795610268` (270-wide pred obs). **Not** the TM11 final (`tm11_62957M.bpk`) and **not promoted**. Overdue export of that mid. |
| sha256 | `e3c9d1e3bf158a58ce0f8e8a9cb7e5fb3d73b4ebda0ffebb504b0521f0b99fc0` |

### tm11_62957M.bpk

| | |
|---|---|
| Lineage | TM11 last checkpoint at END, 62957.3M, `exp_TM11/checkpoints` final. Defend-carry / kickoff-outcome run from the TM10 final, BT pinned to TM9. **Not promoted.** |
| sha256 | `9ddc8db1683702001588ec9bb024ca293838321914d10b2af93c8cc06bd418d6` |

### tm10_57957M.bpk

| | |
|---|---|
| Lineage | TM10 final (support-car playmaking demo / bump; 270-wide pred obs), `exp_TM10/checkpoints/1795503212` (57957.2M steps). Was team_best after user approval 2026-11-24 9:18 AM ET; superseded by TM13 official-finals 62386.1M on 2026-11-28 12:28 PM ET. Remains the BT pin for TM12, TM13, and the running TM14. |
| sha256 | `d1d69999c9a1bdfbbb5bc84aa6fae7ede0da5ce18eb7e41337a563d33ee73135` |

### tm9_52957M.bpk

| | |
|---|---|
| Lineage | TM9 final (3v3 kickoff same-pad / one-corner rewards, `tm9.toml` / `train_tm9.toml`, 270-wide pred obs), last checkpoint at END, `exp_TM9/checkpoints/1795388102` (52957.1M steps). Warm start for TM10. **Promoted** to team_best, user-approved 2026-11-22 7:45 PM ET (America/New_York). |
| H2H | vs TM7 pin (400 g): 2v2 **57.5%** (230-170), 3v3 **65.5%** (262-138). vs TM8 final (400 g): 2v2 **51.75%** (207-193), 3v3 **47.75%** (191-209). |
| Nexto / Necto | Nexto 2v2 **60.3%** (181-119), 3v3 **48.7%** (146-154); Necto 2v2 **95.7%**, 3v3 **92.0%** (300 g each). |
| sha256 | `848d7fd295321b80a18db554fc3ee25f1f5836de5c79ca07d87919bd0f602021` |

### tm8_47957M.bpk

| | |
|---|---|
| Lineage | TM8 final (rotation cover, kickoff roles, open-net finishing, PFSP; 270-wide pred obs), `exp_TM8/checkpoints/1795278408` (47957.0M steps). Was team_best after user approval 2026-11-21 2:22 PM ET; superseded by TM9. Shipped, then promoted. |
| H2H | vs TM7 final (400 g): 2v2 **58.5%** (234-166), 3v3 **55.25%** (221-179). vs TM6 final (400 g): 2v2 **62.0%**, 3v3 **60.75%**. |
| Nexto / Necto | Nexto 2v2 **60.3%**, 3v3 **50.0%**; Necto 2v2 **92.7%**, 3v3 **91.3%** (300 g each). |
| sha256 | `6a12762fb75cce03d35d99b68f10fdb960d7d36f650c807270504b08d7af2ae7` |

### tm8_45582M.bpk

| | |
|---|---|
| Lineage | TM8 mid-run at 45582.2M (270-wide pred obs). **Not** the TM8 final and **not promoted**. |
| H2H (mid-run) | vs TM6: 2v2 **62.0%**, 3v3 **61.3%**; 1v1 vs ST25 **61.5%**; Nexto 2v2/3v3 **60.5%** / **53.9%**. |
| sha256 | `e790cfdb7ab85a21bdf95ce4113690b0a5388faa29a13ea6031c67d6d070bd37` |

### tm7_42957M.bpk

| | |
|---|---|
| Lineage | TM7 final (close + far spacing, pass separation, role-concede; 270-wide pred obs), 42957M steps, `exp_TM7/checkpoints/1795170349`. Was team_best; still the **TM10 BT pin**. Promoted at the time, later superseded by TM8/TM9. |
| sha256 | `304d04fbb26c2da45a72f484ae36b3d1b102b678d8c363d783689cc9784d3b2f` |

### tm6_37957M.bpk

| | |
|---|---|
| Lineage | TM6 final (role-based rewards; 270-wide pred obs), 37957M steps, `exp_TM6/checkpoints/1795044069`. Was team_best; later superseded. Promoted at the time. |
| sha256 | `b1436db0f326fdbcab8a6c4e23962e14d80acf2fdb7110bf54c14885a1147647` |

### tm5r_32957M.bpk

| | |
|---|---|
| Lineage | TM5r latest at the TM6 cut-over (stronger spacing, second-commit gate; 270-wide pred obs), 32957M steps. Cut-over export, **not** a final promote. |
| sha256 | `59c89fe5f7185514ba7f83ca00220cdd9e47fb09a8ccd63cb516f8c0b48c6532` |

### tm5_31434M.bpk

| | |
|---|---|
| Lineage | TM5 latest at the TM5r cut-over (live-play spacing metrics; 270-wide pred obs), 31434M steps. Cut-over export, **not** a final promote. |
| sha256 | `7933f34854f83f124641337471f7c66bd5d2f039bb6b686a013b0f5c3e462fd0` |

### tm4_30412M.bpk

| | |
|---|---|
| Lineage | TM4 latest at the TM5 cut-over (Nexto/Necto league; 270-wide pred obs), 30412M steps, then team_best as the cut checkpoint. Later superseded. |
| sha256 | `7591bd329dd7905c5a4d57611a63d8aebf9a6b7827ba0e55e1229e49c2c33691` |

### tm3_28999M.bpk

| | |
|---|---|
| Lineage | TM3 final candidate (ball prediction + nearest big pad, obs-only; 270-wide pred obs), 28999M steps. Then team_best; later superseded. |
| H2H | vs TM1 final: 2v2 **63.7%**, 3v3 **64.7%**; 1v1 vs ST25 **49.4%**; Galactus 1v1 **55.6%**. |
| sha256 | `316b29d0264a4b9f48d0a2bd09b79cd2fc0f12741ef3b0c9c44fd4d263000b1a` |

### tm2_27275M.bpk

| | |
|---|---|
| Lineage | TM2 final (team mechanics on top of TM1; team-ext 235-wide obs), 27275M steps. Then team_best; later superseded. Distinct from the mid-run `tm2_26089M.bpk` below. This was the RLBot pack's `weights/tm2` (same sha256, since 21f7fb2) until the pack switched to V2b on `indococo-ppo-V2`. |
| H2H | vs TM1 final: 2v2 **61.1%**, 3v3 **60.9%**; 1v1 vs ST25 **51.2%**; Galactus 1v1 **55.2%**. |
| sha256 | `3c1375fbe254869c7e69bfe67932c2a46311dd4d2fa913edbfbfb59d8b9d90d8` |

### tm2_26089M.bpk

| | |
|---|---|
| Lineage | TM2 (team mode: musty / flip-reset-use / double-tap / air double touch rewards, reset_shot and musty_setup setters, `tm2.toml`, binary `indococo-train-tm2-620e718`), continued from TM1 24275M, checkpoint `exp_TM2/checkpoints/1794756839` (26088.8M steps). Taken mid-run (TM2 still training); not the TM2 final. 235-input team-ext obs (`INDOCOCO_OBS_TEAM=1`), plays 1v1, 2v2 and 3v3. Was the pack's `weights/tm2` until 21f7fb2. |
| H2H (mid-run eval at this checkpoint) | 2v2 **58.0%** vs TM1 (116-84), 3v3 **56.5%** vs TM1 (113-87), 1v1 **49.0%** vs ST25 (98-102), 200 games each |
| Galactus (mid-run eval, not the 500-game panel) | 1v1 **62.5%** (125-75, 200 games); 2v2 9.6% (10-94), 3v3 4.8% (5-99) |
| Megabyte | 2v2 6.7% (7-97) |
| sha256 | `f76f1867a8d3090a8346ff59042995c59cf3efa9d641550aba621db0393c82e4` |

### tm1_24275M.bpk

| | |
|---|---|
| Lineage | TM1 final (first 2v2/3v3 team IPPO from ST36; team-ext 235-wide obs), 24275M steps. Then team_best; later superseded. |
| H2H | vs seed: 2v2 **85.7%**, 3v3 **88.5%**. |
| sha256 | `b5c752f90acae45b589d1cb71d2b088fc2c8a6ba4b18adbaa1bdab1d3ef61e5f` |

### st36_21349M.bpk

| | |
|---|---|
| Lineage | ST36 (PBRS `shadow_box` weight 30, gamma 0.998, not zero-sum, on the ST35 PFSP tree, `train_st36p.toml`, binary `indococo-train-st36-1cbe86c`), continued from ST35 20938.1M, selected chunk `1794658145` (21349.1M steps). 106-input obs (`INDOCOCO_OBS_EXT=1`). **Not promoted** (h2h 50.0 vs ST35, gate needs ≥52). ST25 remains current best. |
| H2H | **50.0%** vs ST35 (250-250) over 500 games |
| Pool | **92.88** on pool400 (ST35 93.0, ST25 93.33): 1v1.pt 81.2, 430M 84.5, Nexto 96.5, Necto 98.8, Element 99.5, Immortal 96.8 |
| Botpack5 | **69.99** avg (ST35 69.54, ST25 69.21): Ripple 71.0, Kira 71.4, Dice 64.2, Chronos 72.8, Galactus 40.8, Seer 99.8 |
| Galactus | **41.4%** over 500 games (ST35 37.6%, ST25 40.8%) |
| Megabyte | **84.2%** over 500 games (report-only; ST25 84.0%) |
| Gen panel | min **0.414** / mean **0.8149** (ST35 0.376 / 0.8126, ST25 0.408 / 0.8132) |
| sha256 | `7306467f253fb0213dbb9bb4c536ed91a2651ef1fbd16cb96b5b835fdcb18347` |

### st25_20728M.bpk (current best)

| | |
|---|---|
| Lineage | ST25 (ST24 config = ST23 recipe + `ST20r_final` @ 2.0, OPPCH 0.70, 1 PPO epoch, binary `9d4b2a6`; demo_threat setter retuned to 0.15 of starts at 1800-3000 uu, normal play x0.875, aerial_defense 0.15), continued from ST24 19727.3M, selected chunk `1794413355` (20727.5M steps; training ended there). 106-input obs (`INDOCOCO_OBS_EXT=1`). **Manual promote**, user-approved 2026-11-11 12:16 PM ET. Auto gate failed only on FR4 (78.4 vs ST23 79.6, 1.2 below; tolerance 1.0) |
| H2H | **56.2%** vs ST23 (281-219), **78.4%** vs FR4 (ST23 79.6%), over 500 games each |
| Pool | **93.33** on pool400 (ST23 93.21): 1v1.pt 85.75, 430M 86.75, Nexto 92.5, Necto 99.25, Element 99.0, Immortal 96.74 |
| Botpack5 | **69.21** avg (ST23 68.67): Ripple 68.25, Kira 66.5, Dice 61.75, Chronos 78.75, Galactus 40.25, Seer 99.75 |
| Galactus | **40.8%** over 500 games (ST23 35.4%), best so far |
| Megabyte | **84.0%** over 500 games (report-only; ST23 83.2%) |
| Gen panel | min **0.408** / mean **0.8132** (ST23 0.354 / 0.8087) |
| sha256 | `db3f77b4cdbbec57c7f227e32fd5210c450fda250b042dfabe704d0989923ed8` |

### st23_19016M.bpk

| | |
|---|---|
| Lineage | ST23 (ST21 recipe + OPPCH 0.70 + 1 PPO epoch, ST21 setters, no `air_dribble_wall_challenge`, GAL_WEIGHT 6.429, MEGA_WEIGHT 2.0, Ripple toml 1.286, ENT 0.016), continued from ST21 18053.6M, keep-best chunk `1794367057` (19015.7M steps; training ended at 19053.8M). 106-input obs (`INDOCOCO_OBS_EXT=1`). **Auto promote**, user confirmed 2026-11-10 11:30 PM ET. All gates passed. The OPPCH bump and the 1-epoch switch are confounded, and the wall-challenge setter was also dropped |
| H2H | **56.0%** vs ST21 (280-220), **79.6%** vs FR4 (ST21 75.4%), over 500 games each |
| Pool | **93.21** on pool400 (ST21 92.75): 1v1.pt 86.5, 430M 85.0, Nexto 91.8, Necto 98.8, Element 99.0, Immortal 98.2 |
| Botpack5 | **68.67** avg (ST21 68.17): Ripple 67.25, Kira 68.5, Dice 65.25, Chronos 75.25, Galactus 36.25, Seer 99.5 |
| Galactus | **35.4%** over 500 games (ST21 35.6%) |
| Megabyte | **83.2%** over 500 games (report-only; ST21 81.6%) |
| Gen panel | min **0.354** / mean **0.8087** (ST21 0.356 / 0.8034) |
| sha256 | `b135fae887d0a0733c2ef712cccdd0737a979af54a69bbfdd4c2e0b5f4f81e57` |

### st21_18054M.bpk


| | |
|---|---|
| Lineage | ST21 (ST20r recipe + Galactus 25% / Ripple 5% / Megabyte 7.8%, GAL_WEIGHT 6.429, MEGA_WEIGHT 2.0, Ripple toml 1.286, OPPCH 0.60, ENT 0.016, gal4 setters), continued from ST20r 17642.6M, keep-best chunk `1794296692` (18053.6M steps; training ended at 18642.8M). 106-input obs (`INDOCOCO_OBS_EXT=1`). **Manual promote** 2026-11-10 08:57 ET (user). The auto gate failed only on bp5 68.17 vs ST20r 69.74 (about 1.6 short of the −1.0 tolerance). All other gates passed |
| H2H | **52.8%** vs ST20r (264-236), **75.4%** vs FR4 (ST20r 75.8%), over 500 games each |
| Pool | **92.75** on pool400 (ST20r 92.42): 1v1.pt 85.5, 430M 85.0, Nexto 92.5, Necto 98.25, Element 98.5, Immortal 96.75 |
| Botpack5 | **68.17** avg (ST20r 69.74): Ripple 71.75, Kira 66.5, Dice 57.25, Chronos 76.75, Galactus 37.0, Seer 99.75 |
| Galactus | **35.6%** over 500 games (ST20r 34.2%) |
| Megabyte | **81.6%** over 500 games (report-only; ST20r 79.2%) |
| Gen panel | min **0.356** / mean **0.8034** (ST20r 0.342 / 0.8107) |
| sha256 | `505b0249d4c233bdf8b40e46a5b4422065fdef79c5b8890ebde36b107bd6a9e5` |

### st20r_17643M.bpk


| | |
|---|---|
| Lineage | ST20r (repeat of the ST20 recipe: ST19 gal4 setters + Rust Ripple v1.1 at 5%, GAL_WEIGHT 5.143 ~20%, MEGA_WEIGHT 2.0, OPPCH 0.60, ENT 0.016), continued from ST20 16880.9M, chunk `1794276990` (17642.6M steps). 106-input obs (`INDOCOCO_OBS_EXT=1`). **Manual promote** 2026-11-10 00:16 ET (user). The auto gate was scored against ST20 (wrong baseline) and the formal h2h vs ST19r was skipped. A 500-game h2h vs ST19r finished just before and is report-only: 56.4% (282-218). Every gate vs ST19r passes |
| H2H | 56.4% vs ST19r (282-218, report-only), 58.4% vs ST20 (292-208), **75.8%** vs FR4 (ST19r 71.6%), over 500 games each |
| Pool | **92.42** on pool400 (ST19r 92.62): 1v1.pt 82.75, 430M 83.25, Nexto 94.25, Necto 98.5, Element 99.0, Immortal 96.75 |
| Botpack5 | **69.74** avg (ST19r 67.38): Ripple 72.5, Kira 67.5, Dice 67.7, Chronos 76.75, Galactus 34.25, Seer 99.75 |
| Galactus | **34.2%** over 500 games (ST19r 34.2%) |
| Megabyte | **79.2%** over 500 games (report-only; ST19r 81.0%) |
| Gen panel | min **0.342** / mean **0.811** (ST19r 0.342 / 0.800) |
| sha256 | `4711f09d65be97030088f49af76a7b8f9bfec53b69aea9f12f4eb5df77ef78a4` |

### st19r_15919M.bpk

| | |
|---|---|
| Lineage | ST19r (ST19 recipe continued from ST19 15307.4M: aerial_defense 0.15 + demo_threat 0.05, GAL_WEIGHT 4.5, MEGA_WEIGHT 2.0, OPPCH 0.60, ENT 0.016), chunk `1794217094` (15918.8M steps). 106-input obs (`INDOCOCO_OBS_EXT=1`). **Manual promote** 2026-11-09: auto gate failed on h2h vs ST16 (50.4%, needs ≥52) and FR4 (−3.0 vs −1.0 tol). Galactus, Megabyte, pool, botpack5 and the gen panel improved |
| H2H | 50.4% vs ST16 (252-248), **71.6%** vs FR4 (ST16 74.6%), over 500 games each |
| Pool | **92.62** on pool400 (ST16 92.04): 1v1.pt 82.5, 430M 83.75, Nexto 93.0, Necto 97.25, Element 99.75, Immortal 99.5 |
| Botpack5 | **67.38** avg (ST16 65.83): Ripple 65.0, Kira 67.5, Dice 60.5, Chronos 77.25, Galactus 34.0, Seer 100.0 |
| Galactus | **34.2%** over 500 games (ST16 25.0%) |
| Megabyte | **81.0%** over 500 games (report-only; ST16 71.6%) |
| Gen panel | min **0.342** / mean **0.800** (ST16 0.250 / 0.788) |
| sha256 | `5a2405ebf11dc72131ad964518366df3dad22e8487c8707f167c631845d6fe6a` |

### st16_14786M.bpk

| | |
|---|---|
| Lineage | ST16, 14786.0M steps. **Promoted**, was 1v1 BEST until ST19r. 106-input obs. |
| H2H | **52.6%** vs ST15; FR4 74.6; pool400 92.04; bp5 65.83; Galactus 25.0%; Megabyte 71.6%. |
| sha256 | `e19c66598e88304a965d5cf0edc608f88ee62ca7f44c811fa6042839d6159b74` |

### st15_14024M.bpk

| | |
|---|---|
| Lineage | ST15, 14024.3M steps. **Promoted**, was 1v1 BEST until ST16. 106-input obs. |
| sha256 | `ba13d7cfa2cb12e767cce67cea6a351ba864642ba67614e718de50d7bd2cac5f` |

### st10_10629M.bpk

| | |
|---|---|
| Lineage | ST10 generalization run (ST9 + ST7_final in EXTRA_OPPS + Megabyte@2.0 via indococo-train-mega; ENT 0.016, OPPCH 0.55, Galactus w2.5), chunk `1793988079` (10628.6M steps), warm-started from ST9 9628.4M. 106-input obs (`INDOCOCO_OBS_EXT=1`). **Manual promote** (user 2026-11-06 1:36 PM ET): auto gate failed only on FR4 −1.6 vs −1.0 tol; within ~2 pt noise on 500 games; all other metrics improved |
| H2H | **54.6%** vs ST9 9628.4M (273-227), **71.2%** vs FR4 (ST9 72.8%), over 500 games each |
| Pool | **92.29** on pool400 (ST9 91.67): 1v1.pt 82.25, 430M 82.0, Nexto 93.0, Necto 99.0, Element 98.75, Immortal 98.75 |
| Botpack5 | **66.75** avg (ST9 63.21): Ripple 62.75, Kira 72.75, Dice 64.5, Chronos 75.75, Galactus 25.5, Seer 99.25 |
| Galactus | **24.4%** over 500 games (ST9 21.8%) |
| Megabyte | **71.0%** over 500 games (report-only; ST8 Python ref ~64%) |
| Gen panel | min 24.4% (Galactus), mean 79.43% over pool400 + botpack5 + Galactus (ST9 min 21.8%, mean 77.5%) |
| sha256 | `eeaa50b734e60121def5ac2bb6c9abf1ac92fd7a40116d511ff7ba4d9680b933` |

### st11_11090M.bpk

| | |
|---|---|
| Lineage | ST11, 11090M steps (ST8_final added to EXTRA_OPPS). **Promoted**, was 1v1 BEST until later ST runs. 106-input obs. |
| H2H | **54.8%** vs ST10; FR4 73.6; pool 92.6; bp5 65.8; Galactus 30.0%; Megabyte 70.4%. |
| sha256 | `687a9932dcd4b8b76277165afae249cab4f4832513ee160697cd049a0de93bbf` |

### st9_9628M.bpk

| | |
|---|---|
| Lineage | ST9 generalization run (ST8 recipe + OPPCH 0.55; ENT 0.016, Galactus w2.5, ST4/ST5/ST6 frozen finals in EXTRA_OPPS), chunk `1793962509` (9628.4M steps), warm-started from ST8 8666.3M. 106-input obs (`INDOCOCO_OBS_EXT=1`) |
| H2H | **54.0%** vs ST8 8666.3M (270-230), **72.8%** vs FR4 (ST8 73.0%), over 500 games each |
| Pool | **91.67** on pool400 (ST8 91.58): 1v1.pt 77.25, 430M 82.5, Nexto 92.25, Necto 99.75, Element 99.25, Immortal 99.0 |
| Botpack5 | **63.21** avg (ST8 64.21): Ripple 61.0, Kira 61.0, Dice 62.75, Chronos 74.0, Galactus 21.0, Seer 99.5. Auto-promoted |
| Galactus | **21.8%** over 500 games (ST8 25.2%) |
| Gen panel | min 21.8% (Galactus), mean 77.5% over pool400 + botpack5 + Galactus (ST8 min 25.2%, mean 77.87%) |
| sha256 | `c68d16d6965ee46d7bc44532f680603beebbc790a507a7de81500866334f4e90` |

### st8_8666M.bpk



| | |
|---|---|
| Lineage | ST8 generalization run (ST7 + ST4/ST5/ST6 frozen finals in EXTRA_OPPS; ENT 0.016, OPPCH 0.50, Galactus w2.5), chunk `1793939483` (8666.3M steps), warm-started from ST7 best mid 7666.1M. 106-input obs (`INDOCOCO_OBS_EXT=1`) |
| H2H | **55.4%** vs ST6 6954.5M (277-223), **73.0%** vs FR4 (ST6 71.2%), over 500 games each |
| Pool | **91.58** on pool400 (ST6 92.21): 1v1.pt 79.25, 430M 83.25, Nexto 92.0, Necto 97.5, Element 98.75, Immortal 98.75 |
| Botpack5 | **64.21** avg (ST6 63.42): Ripple 58.0, Kira 61.75, Dice 62.75, Chronos 77.25, Galactus 25.5, Seer 100.0. Auto-promoted |
| Galactus | **25.2%** over 500 games (ST6 23.8%) |
| Gen panel | min 25.2% (Galactus), mean 77.87% over pool400 + botpack5 + Galactus (ST6 min 23.8%, mean 77.63%) |
| sha256 | `5b6a77a692934b30bf8379d04910bb388dac84f37b1dd59c7dfc9b43f6d03679` |

### st6_6955M.bpk

| | |
|---|---|
| Lineage | ST6 generalization run (ST5 broader league + opponent chance 0.50), chunk `1793887366` (6954.5M steps), warm-started from ST5 6192.8M. 106-input obs (`INDOCOCO_OBS_EXT=1`) |
| H2H | **56.2%** vs ST5 6192.8M, **71.2%** vs FR4 (ST5 69.2%), over 500 games each |
| Pool | **92.21** on pool400 (ST5 91.21): 1v1.pt 83.75, 430M 80.75, Nexto 92.75, Necto 98.25, Element 99.25, Immortal 98.5 |
| Botpack5 | 63.42 avg (ST5 63.46): Ripple 61.0, Kira 55.25, Dice 60.25, Chronos 78.5, Galactus 26.0, Seer 99.5. Auto-promoted |
| Galactus | 23.8% over 500 games (ST5 23.4% over 1000) |
| Gen panel | min 23.8% (Galactus), mean 77.6% over pool400 + botpack5 + Galactus (ST5 min 23.4%, mean 77.3%) |
| sha256 | `63aedce21fc80e1ce7891da4404d3a747563a5f3a2bdf57143a953ba3cb7b199` |

### st5_6193M.bpk

| | |
|---|---|
| Lineage | ST5 generalization run (ST4 recipe + broader league: 7 extra frozen checkpoints X0/ADB/AUD/FR6/FR8c/FR9c/ST3 at w1.0, Galactus w2.5), chunk `1793851923` (6192.8M steps), warm-started from ST4 6032.3M. 106-input obs (`INDOCOCO_OBS_EXT=1`) |
| H2H | **57.4%** vs ST3 5771.6M (574-426), **69.2%** vs FR4, over 1000 games each |
| Pool | **91.21** on pool400 (ST3 91.17): 1v1.pt 80.25, 430M 82.0, Nexto 89.5, Necto 98.5, Element 99.25, Immortal 97.75 |
| Botpack5 | 63.46 avg (ST3 61.5): Ripple 65.25, Kira 61.0, Dice 62.25, Chronos 68.5, Galactus 23.75, Seer 100.0. Auto-promoted |
| Galactus | 23.4% over 1000 games (ST3 20.4%) |
| Gen panel | min 23.4% (Galactus), mean 77.3% over pool400 + botpack5 + Galactus (ST3 min 20.4%, mean 76.3%) |
| sha256 | `78bc5a40cbd8e3878abe613579a1462f66cf5c9bf55b08d1d1315c223fd61fc5` |

### st3_5772M.bpk

| | |
|---|---|
| Lineage | ST3 strength run (ST2 recipe + entropy 0.008, LR 4e-5 cosine to 0.25x), chunk `1793809757` (5771.6M steps), warm-started from ST2 5511.6M. 106-input obs (`INDOCOCO_OBS_EXT=1`) |
| H2H | **53.4%** vs ST2 5511.6M (534-466), **69.1%** vs FR4, over 1000 games each |
| Pool | **91.17** on pool400 (ST2 89.12): 1v1.pt 77.75, 430M 84.5, Nexto 91.5, Necto 98.0, Element 98.25, Immortal 97.0 |
| Botpack5 | 61.5 avg (ST2 61.58): Ripple 56.75, Kira 60.75, Dice 56.25, Chronos 74.25, Galactus 21.25, Seer 99.75. Auto-promoted |
| Galactus | 20.4% over 1000 games (ST2 20.8%) |
| sha256 | `bd72a8a7293f88f463b536242cce51873c1af0a4dd8f1541b2f97d14e0d23b75` |

### st2_5512M.bpk

| | |
|---|---|
| Lineage | ST2 strength run (ST1 recipe + gamma 0.997, 200k/iter, mb 100k), chunk `1793792743` (5511.6M steps), warm-started from ST1 5051.6M. 106-input obs (`INDOCOCO_OBS_EXT=1`) |
| H2H | **68.2%** vs FR8-final (682-318), **64.4%** vs FR4, over 1000 games each |
| Pool | **89.12** on pool400 (FR8-final 86.95): 1v1.pt 75.5, 430M 75.5, Nexto 91.25, Necto 96.75, Element 99.0, Immortal 96.75 |
| Botpack5 | **61.58** avg (FR8-final 58.0): Ripple 58.75, Kira 61.5, Dice 54.75, Chronos 72.25, Galactus 22.25, Seer 100. Auto-promoted |
| sha256 | `1fc134ee15bae7c810a07b6c62095a2f1b0d488a4d0caec366388ecfebc37bc3` |

### st1_5052M.bpk

| | |
|---|---|
| Lineage | ST1 strength run (no reset rewards/drills, no KL anchor, league of FR4/FR7/FR8/FR9/FR9b/1v1.pt + self), chunk `1793773641` (5051.6M steps), warm-started from FR8-final. 106-input obs (`INDOCOCO_OBS_EXT=1`) |
| H2H | **62.2%** vs FR8-final (622-378), **61.6%** vs FR4, over 1000 games each |
| Pool | **86.62** on pool400 (FR8-final 86.95; Nexto 85.8 vs 88.5) |
| Botpack5 | 56.25 avg (FR8-final 58.0; Ripple 48.8, Kira 51.0). Not auto-promoted (rule allows at most a 1-point botpack drop) |
| sha256 | `eec1a3b2a162138a26c21a341adc3e5cab787dd1856e0f3e07b8993db9fc4297` |

### aud.pt
The AUD 1132M policy (same weights as `aud_1132M.bpk`) converted to the Python `DiscreteFF` state_dict format with `indococo_ppo_bot/tools/bpk_to_pt/`. It's byte-identical to `rlbot_submission/policies/1v1.pt` on master (sha256 `15e16300…53f68`). To test it in the Python bot: `cp checkpoints_to_test/aud.pt rlbot_submission/policies/1v1.pt`.

### fr6_2632M.bpk

| | |
|---|---|
| Lineage | FR6 arm (FR4-final + behaviour cloning of a scripted reset expert, then 1.2B steps of PPO in 50M chunks, each followed by a BC refresh anchored to FR4-final), 2631.6M steps (trainer dir `1793540902`) |
| H2H | **48.0%** vs FR4-final (480-520), **47.6%** vs AUD-final (476-524), over 1000 games each |
| Pool | **85.0**: 1v1.pt 65.8, 430M 69.3, Nexto 85.8, Necto 96.5, Element 98.3, Immortal 94.5 |
| Flip resets | First checkpoint here that *uses* resets: on `rates_fr3.toml` (300k steps) 9 resets, **4 uses**, 0 goals after a reset. All 4 uses came in `reset_curriculum` start states; kickoff-started play had 1 reset and 0 uses. Curriculum level-0 success 29.8% greedy (FR4: 1.9%), ~94% of resets used. |
| sha256 | `4fe4736eeb0a92dce7c7347945d9e8b693856427720ec3a435c2b885df9cefb5` |

### fr4_1432M.bpk

| | |
|---|---|
| Lineage | FR4 arm (reset curriculum on the AUD air rewards), 1431.6M steps (trainer dir `1793481832`), warm-started from AUD-final |
| H2H | **63.3%** vs ADB-best (633-367), **53.2%** vs AUD-final (532-468), over 1000 games each |
| Pool | **87.1**: 1v1.pt 68.0, 430M 71.0, Nexto 89.8, Necto 98.0, Element 99.5, Immortal 96.5 |
| Flip resets | 0.003 resets/min on `rates_fr3.toml`, 0 uses. The curriculum never left level 0. |
| sha256 | `a1c62359ea196833dc5915a0b96c8bf42dbc684bf8c04386ab34047c5d7c189d` |

### aud_1132M.bpk

| | |
|---|---|
| Lineage | AUD reward-audit arm (air rewards retuned: airdribble_seq 50, airdribble 50, aerial_distance 38, air_touch_height 0, goalward-only reworks), 1131.6M steps (trainer dir `1793475982`), warm-started from ADB `ckpt_831600000` |
| H2H | **64.6%** vs ADB-best (646-354 over 1000 games) |
| Pool | **87.0**: 1v1.pt 72.5, 430M 69.5, Nexto 87.2, Necto 97.5, Element 99.0, Immortal 96.5 |
| Flip resets | 0.111 resets/min with the fixed detector, 0 reset uses, none from the air_reset setter |
| sha256 | `bb48b9b1ff0594aaf0be1d70d8ed9d41b2feebdc77802e9a34cbc35027ef4773` |

### fr2_1132M.bpk

| | |
|---|---|
| Lineage | FR2 arm (flip-reset rewards with ramped air_reset/air_near_ball setters), 1131.6M steps (trainer dir `1793462035`), warm-started from ADB `ckpt_831600000` |
| H2H | **57.2%** vs ADB-best (572-428 over 1000 games) |
| Pool | **83.5**: 1v1.pt 66.8, 430M 70.0, Nexto 80.8, Necto 92.5, Element 96.2, Immortal 94.5 |
| Flip resets | 0.051 resets/min with the fixed detector (X0 0.064, ADB 0.078), 0 reset uses, none from the air_reset setter. The arm did not teach resets. |
| sha256 | `da775c2dcb9826faf6a7db0570dc9e004135e50ef85155c14bc3f7e349ba3178` |

### adb_832M.bpk

| | |
|---|---|
| Lineage | ADB arm (air-dribble bump + air_touch_height + victim-gated demo), `ckpt_831600000` (831.6M steps), warm-started from 430M |
| H2H | **63.6%** vs 430M (636-364), **52.1%** vs X0-best (521-479), over 1000 games each |
| Pool | **84.7**: 1v1.pt 65.2, 430M 65.0, Nexto 85.5, Necto 95.8, Element 99.0, Immortal 97.5 |
| sha256 | `dba1af19156079204b90e7d10c22b9a2ebd499ff0a22905789c4818067c61b0e` |

### 430M.bpk

| | |
|---|---|
| Lineage | e8b2_1v1 run from 1v1.pt imported into Burn, 430.8M steps (`policy_430800000`) |
| H2H | **60.2%** vs 1v1.pt (602-398 over 1000 games) |
| Pool | **79.0** (aggregate only; per-opponent numbers were not recorded). 1v1.pt scored 77.5. |
| sha256 | `5ea50c54fe40d760677483262f901d35c96dc12720a50fcd47607c83efa2f121` |
