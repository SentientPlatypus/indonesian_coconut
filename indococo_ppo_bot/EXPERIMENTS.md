# Experiments: flip resets and air dribble bumps

Full research write-up with figures and data: [docs/experiments/REPORT.md](../docs/experiments/REPORT.md).

## Index

Current references (do not change BEST or team_best without asking):

- **1v1 BEST:** ST25 final, `exp_ST25/checkpoints/1794413355`, 20727.5M, user-approved 2026-11-11 12:16 PM ET (America/New_York). `checkpoints_to_test/st25_20728M.bpk`.
- **team_best:** TM13 official-finals checkpoint, `exp_TM13/checkpoints/1795863914`, 62386.1M, user-approved 2026-11-28 12:28 PM ET (America/New_York). `checkpoints_to_test/tm13_62386M.bpk`. Previous pointer (TM10 final `exp_TM10/checkpoints/1795503212`) is kept in `team_best/HISTORY` and `team_best/FINAL_CKPT.bak_tm10_20261128`.
- **TM12 / TM13 / TM14 BT pin:** TM10 final, `exp_TM10/checkpoints/1795503212`. TM11 was pinned to TM9. The running TM14 trainer keeps this TM10 pin for h2h; it was not changed by the TM13 promotion.

Body sections below are in chronological-note order, not run order. This table is the "current" index. Steps are trainer cumulative timesteps.

| run | status | start → end (steps) | promoted | link |
|---|---|---|---|---|
| X0 / FR / ADB | done | 430.8M → ~881M (ADB 831.6M) | ADB shipped; X0/FR not packaged as bpks | [Results](#results) |
| FR2 | done | 831.6M → 1131.6M | shipped (`fr2_1132M.bpk`) | [Round 2: FR2](#round-2-fr2-flip-resets-with-fixed-detection) |
| FR3 | stopped | — | no | [Round 3: FR3](#round-3-fr3-staged-reset-curriculum) |
| AUD | done | 831.6M → 1131.6M | shipped (`aud_1132M.bpk`) | [Round 4: AUD](#round-4-aud-air-reward-audit) |
| FR4 | done | 1131.6M → 1431.6M | shipped (`fr4_1432M.bpk`) | [Round 5: FR4](#round-5-fr4-flip-resets-on-the-audited-rewards) |
| FR5 | done | 1431.6M → 1731.6M | no (not shipped) | [Round 6: FR5](#round-6-fr5-behavior-cloned-flip-resets-then-ppo) |
| FR6 | done | 1431.6M → 2631.6M | shipped (`fr6_2632M.bpk`) | [Round 7: FR6](#round-7-fr6-keep-fr4s-game-strength-practice-the-levels-the-eval-uses) |
| FR7 / FR7b–e | done | 2631.6M → 5211.6M | no (reset-use rule) | [Round 8: FR7](#round-8-fr7-resets-from-real-play-that-lead-to-shotsgoals) |
| FR8 / FR8b/c | done | 3491.6M → 5491.6M | no (reset-use rule; 106-wide obs) | [FR8](#fr8-previous-action--car-frame-ball-obs-planned-2026-11-02) |
| FR9 / FR9b | done | 4491.6M → 6101.6M | no (reset-use rule) | [FR9](#fr9-a-changed-recipe-for-normal-play-flip-resets-designed-2026-11-03) |
| ST1 | done | 4491.6M → 5051.6M | no; shipped `st1_5052M.bpk` | [ST](#st-strength-only-1v1-chain-started-2026-11-03-1026-pm-et) |
| ST2 | done | 5051.6M → 5511.6M | yes | REPORT §11.8h |
| ST3 | done | 5511.6M → 5771.6M | yes | [ST3 done](#2026-11-04-410-pm-et-st3-done-and-promoted-st4-running-st5-queued) |
| ST4 | ran (ST5 started from 6032.3M) | → 6032.3M | no bpk in `checkpoints_to_test` | [ST3 done / ST4 running](#2026-11-04-410-pm-et-st3-done-and-promoted-st4-running-st5-queued) |
| ST5 | done | → 6192.8M | yes | [ST5 results](#st5-results-nov-5-2026-431-am-et-promoted-new-best-st5-61928m) |
| ST6 | done | → 6954.5M | yes | [ST6 results](#st6-results-nov-5-2026-1056-am-et-promoted-new-best-st6-69545m) |
| ST7 | done | mid 7666.1M | no | [ST7 results](#st7-results-nov-5-2026-526-pm-et-not-promoted) |
| ST8 | done | → 8666.3M | yes | [ST8 results](#st8-results-nov-5-2026-1157-pm-et-promoted-new-best-st8-86663m) |
| ST9 | done | → 9628.4M | yes | [ST9 results](#st9-results-nov-6-2026-638-am-et-promoted-new-best-st9-96284m) |
| ST10 | done | → 10628.6M | yes (manual) | [ST10 results](#st10-results-nov-6-2026-131-pm-et-manual-promote-new-best-st10-106286m) |
| ST11 | done | → 11090M | yes | REPORT §11.8o; `st11_11090M.bpk` |
| ST12 | queued (add ST9_final) | — | n/a (no results section) | [ST12](#st12-generalization-add-st9_final-to-extra_opps-at-w10) |
| ST15 | done | → 14024.3M | yes | `st15_14024M.bpk` (no dedicated results heading) |
| ST16 | done | → 14786.0M | yes | [ST16 results](#st16-results-nov-8-2026-737-am-et-promoted-new-best-st16-147860m) |
| ST17 | design (OPPCH 0.50→0.60) | — | n/a | [ST17](#st17-generalization-oppch-050---060) |
| ST18 | design (Galactus focus) | — | n/a | [ST18](#st18-galactus-focus-league-pruned-galactus-20-of-iterations) |
| ST19r | done | → 15918.8M | yes (manual) | [ST19r results](#st19r-results-nov-9-2026-802-am-et-manual-promote-new-best-st19r-159188m) |
| ST20 | done | — | no | [ST20 results](#st20-results-nov-9-2026-not-promoted) |
| ST20r | done | → 17642.6M | yes (manual) | [ST20r results](#st20r-results-nov-10-2026-0016-et-manual-promote-new-best-st20r-176426m) |
| ST21 | done | → 18053.6M | yes (manual) | [ST21 results](#st21-results-nov-10-2026-0857-et-manual-promote-was-best-until-st23) |
| ST22 | done | → 18564.8M | no | [ST22 results](#st22-results-nov-10-2026-not-promoted) |
| ST23 | done | → 19015.7M | yes | [ST23 results](#st23-results-nov-10-2026-1130-pm-et-promote-was-best-until-st25) |
| ST24 | done | selected 19727.3M | no | [ST24 results](#st24-results-st20r_final--20-for-bp5--dice-recovery-not-promoted-2026-11-11) |
| ST25 | done; **current 1v1 BEST** | selected 20727.5M | yes (manual, user-approved) | [ST25](#st25-training-after-st24-demo_threat-retuned-to-the-galactus-demo-failure-mode-2026-11-11) |
| ST26 | done | selected 21639.5M | no | [ST26 results](#st26-results-st25-without-st20r_final-not-promoted-2026-11-11) |
| ST27 | done | selected 21749.9M | no | [ST27 results](#st27-results-fr4_final--20-not-promoted-2026-11-12) |
| ST28 | done | — | no | [ST28 results](#st28-results-st27-league--demo-penalty-x3-from-st25-not-promoted-2026-11-12) |
| ST29 | done | — | no | [ST29 results](#st29-results-st25-league--demo-penalty-x3-from-st25-not-promoted-2026-11-12) |
| ST30 | done | — | no | [ST30](#st30-queued-after-st29-real-galactus-pre-demo-states-mixed-with-the-demo_threat-drill-revised-after-cross-exam-2026-11-12) |
| ST31 | done | — | no | [ST31 results](#st31-results-pre-concede-replay-not-promoted-2026-11-13) |
| ST32 | done | from ST25 | no (user declined) | [ST32 results](#st32-results-recoverable-demo_threat-not-promoted-user-declined-2026-11-13) |
| ST33 | done | from ST25 | no (user declined) | [ST33 results](#st33-results-galactus-conditioned-threat-starts-not-promoted-user-declined-2026-11-13) |
| ST34 | done | — | no | [ST34 results](#st34-results-face_ball-10---01-and-off-the-zero-sum-path-not-promoted-2026-11-13) |
| ST35 | done | — | no (user declined) | [ST35 results](#st35-results-pfsp-with-galactus-clamp-not-promoted-user-declined-2026-11-14) |
| ST36 | done | selected 21349.1M | no; shipped `st36_21349M.bpk` | [ST36 results](#st36-results-pbrs-shadow_box-w30-from-st35-not-promoted-2026-11-14) |
| TM1 | done | from ST36 → 24275M | yes (then team_best); `tm1_24275M.bpk` | [TM1 results](#tm1-results-team-training-from-st36-team-best--tm1-final-2026-11-15) |
| TM2 | done | → 27275M (mid export 26089M) | yes (then team_best) | [TM2 results](#tm2-results-team-mechanics-on-top-of-tm1-team-best--tm2-final-2026-11-15) |
| TM3 | done | → 28999M | yes (then team_best); 270-wide pred obs | [TM3 results](#tm3-results-team-best--tm3-final-2026-11-16) |
| TM4 | cut over to TM5 | cut at 30412M | yes (cut checkpoint was team_best) | [TM4 results](#tm4-results-team-best--tm4-cut-checkpoint-2026-11-16) |
| TM5 | cut over to TM5r | cut at 31434M | cut-over export, not a final promote | `tm5_31434M.bpk` |
| TM5r | cut over to TM6 | cut at 32957M | cut-over export, not a final promote | `tm5r_32957M.bpk` |
| TM6 | done | → 37957M | yes (then team_best) | [TM6 results](#tm6-results-team-best--tm6-final-2026-11-18) |
| TM7 | done | → 42957M | yes (then team_best); still TM10's BT pin | [TM7 results](#tm7-results-team-best--tm7-final-2026-11-20) |
| TM8 | done | → 47957.0M final (`tm8_47957M.bpk`); mid export 45582M | yes (then team_best; user-approved 2026-11-21 2:22 PM ET) | [TM8 results](#tm8-results-team-best--tm8-final-2026-11-21) |
| TM9 | done | → 52957.1M | yes (then team_best; user-approved 2026-11-22 7:45 PM ET); superseded by TM10 | [TM9 results](#tm9-results-team-best--tm9-final-2026-11-22) |
| TM10 | done (was team_best) | from TM9 → 57957.2M | yes (user-approved 2026-11-24 9:18 AM ET); superseded by TM13 on 2026-11-28; `tm10_57957M.bpk`. Remains the BT pin for TM12, TM13, and the running TM14. | [TM10 cross-exam](#tm10--cross-exam-note-support-car-playmaking-demo--bump-staged-2026-11-21-auto-starts-after-tm9) |
| TM11 | done | from TM10, BT=TM9 → 62957.3M (mid export 62386.1M) | no; exported `tm11_62957M.bpk`, `tm11_62386M.bpk` | [TM11 cross-exam](#tm11--cross-exam-note-defending-grounded-carries--3v3-kickoff-outcome-staged-2026-11-23-auto-starts-after-tm10) |
| TM12 | done | from TM10, BT=TM10 → 62957.3M | no (gate failed; team_best stays TM10); `tm12_62957M.bpk` | [TM12 results](#tm12-results-not-promoted-team_best-stays-tm10-2026-11-26) |
| TM13 | done; **current team_best** | from TM10, BT=TM10 → last 62957.3M; official finals / promoted 62386.1M | yes (user-approved 2026-11-28 12:28 PM ET); `tm13_62386M.bpk` (promoted), also `tm13_62957M.bpk` (last ckpt, not promoted) | [TM13 results](#tm13-results-team-best--tm13-official-finals-623861m-2026-11-28) |
| TM14 | training (as of 2026-11-28 12:28 PM ET) | from TM13 `1795863914` (62386.1M), **BT_PIN=TM10** (unchanged by the TM13 promotion; h2h stays vs TM10) | n/a | [TM14 cross-exam](#tm14--cross-exam-note-gco-goal--concede-only-after-a-500m-anneal-staged-2026-11-27) |
| V2 | training (launched 2026-12-01 3:06 AM ET) | from TM13 `1795863914` (62386.1M) on RocketGPU CUDA; phase-1 BC/DAgger from Ripple lost the gate, not used | n/a | [V2](#v2-rocketgpu-sim-bcdagger-from-ripple-short-reward-set--launched-2026-12-01) |
| V2b | finished 2026-12-02 6:39 AM ET | V2 + chain dashing (ts8 dash macro, wheel obs, chain_dash setter + reward) + vel_ball_to_goal 6; 5B cap at 67386.2M | n/a (not promoted; team_best stays TM13). Last mid vs TM13 104 g: 1v1 73-31, 2v2 71-33, 3v3 70-34. `checkpoints_to_test/v2b_67386M.bpk`, pack `rlbot_indococo_ppo/` | [V2b](#v2b-chain-dashing--vel_ball_to_goal-staged-2026-12-01) |
| V2c | training (launched 2026-12-02 3:05 PM ET, tmux `v2c`) | from V2b final `exp_V2/checkpoints/1796211465` (67386.2M); role terms back, Titan-style demos, angled / recovery / demo-chase starts; 5B cap. Mid export 70712.9M for Gene's manual test: `checkpoints_to_test/v2c_70712M.bpk` | n/a (not promoted; team_best stays TM13). Mid vs TM13 104 g: 1v1 72-32, 2v2 73-31, 3v3 66-38; vs V2b 56 g: 28-28 in all three. | [V2c launch](#v2c-launch-2026-12-02) |
| V2d | training (launched 2026-12-03 11:56 AM ET, tmux `v2d`) | from V2c final `exp_V2c/checkpoints/1796316536` (71013.5M); chain-dash pay, boost_waste, low-air / low-boost starts; 5B cap to 76013.5M. Mid export 74841.2M for Gene's manual test: `checkpoints_to_test/v2d_74841M.bpk` | n/a (not promoted; team_best stays TM13). Mid vs TM13 104 g: 1v1 79-25, 2v2 63-41, 3v3 68-36; vs V2c 56 g: 30-26 / 29-27 / 24-31 (1 draw in 3v3). | [V2d](#v2d-chain-dash-pay-boost_waste-low-air--low-boost-starts-demo-support-v2c-stopped-at-710135m-2026-12-03) |
| V2e | training (launched 2026-12-04; resumed in tmux `v2e2` at 75,863.3M) | from V2d 75,542.6M; 348-wide obs, in-step link trigger, net-chain pay; air-dribble resume (`air_dribble_carry` + `air_dribble_roof`). Mid export 79470.5M for Gene's manual test: `checkpoints_to_test/v2e_79470M.bpk` | n/a (not promoted; team_best stays TM13). Mid vs TM13 104 g: 1v1 95-9, 2v2 94-10, 3v3 84-20; vs V2d 104 g: 73-31 / 87-17 / 72-32. | [V2e mid-checkpoint 79470.5M](#v2e-mid-checkpoint-794705m-pushed-for-genes-test-2026-12-05) |
| V2f2 | training (launched 2026-12-06 5:36 AM ET, tmux `v2f2`) | from V2d 75,542.6M; 348-wide obs, V2f2 deploy-r5 2-tick never-drop link trigger, V2f reward/setter config. Mid export 77065.7M for Gene's manual test: `checkpoints_to_test/v2f2_77065M.bpk` | n/a (not promoted; team_best stays TM13). Mid vs TM13 104 g: 1v1 78-26, 2v2 70-34, 3v3 61-43; vs V2d 104 g: 54-50 / 51-53 / 52-51 (1 draw); sim Galactus 31-73 (V2d baseline 22-82). | [V2f2 mid-checkpoint 77065.7M](#v2f2-mid-checkpoint-770657m-pushed-for-genes-test-2026-12-06) |
| Eval fidelity (E1–E3) | report-only tooling + findings (2026-11-23) | — | n/a (no promotion rule changed) | [Eval fidelity](#eval-fidelity-galactus-headline-metric-diag-fix-rust-vs-c-engine-2026-11-23) |

Three arms, all warm-started from the full 430.8M checkpoint (actor, critic
and optimizer state) and trained ~450M steps with identical learner settings
(`experiments/train_template.toml`):

- **Opponent pool:** 25% of iterations against a frozen opponent drawn by
  weight from 1v1.pt, the 430M checkpoint and saved past versions.
- **LR schedule:** flat for the first 150M steps, then cosine to 0.2x by the
  end of the run.
- **Reset mix:** kickoff 30%, random 10% + 10%, `air_near_ball` 25% (car
  under the ball, wheels toward it, flip spent), `wall_air_dribble` 25%. The
  same mix in every arm, so X0 isolates the reward change.
- **Base rewards:** E8B2 with victim-gated bumps (`common_rewards.toml`).

| arm | rewards | file |
|---|---|---|
| X0 | base only | `x0.toml` |
| FR | + `flip_reset_gated` 100 for 150M steps, then 40 | `fr_ramp.toml`, `fr.toml` |
| ADB | + `air_touch_height` 30, + `air_dribble_bump` 40 | `adb.toml` |

## Where the designs come from

Discord research (RLGym and bot-dev channels):

- **Flip reset reward:** pay when the car touches the ball, `has_flip` goes
  false -> true and the ball is within 45 degrees of the car's down vector;
  pay again for the next touch after using the reset flip; clear on the
  ground. RocketSim counts wheels on the ball as ground contact, so "in the
  air" is a height test (`z > 150`), and the ball must be above air-dribble
  height. A reset only counts if the car's own flip was already spent.
- **Setters matter more than the reward:** a sparse reset reward alone was
  not learned in 11B steps; reset setups made the difference. Hence the 25%
  `air_near_ball` share in every arm.
- **Farming:** a high reset weight dropped one bot to Nexto level until it
  was lowered; a low weight kept about half the resets. Hence the ramp from
  100 to 40 after 150M steps.
- **Air dribbles:** touch height (decayed per touch) plus aerial distance is
  enough; plain proximity-while-airborne didn't work.
- **Bumps and demos:** zero-sum, gated so the knocked car is never paid (one
  author found 12% of bumps paid the loser), with about +30% for the time
  the opponent is demoed. An air dribble bump is a bump or demo by an
  airborne car that touched the ball in the air in the last ~1.25 s.
- **Tension:** lowering the reset reward was reported to make bots spam air
  dribble bumps. FR and ADB are separate arms so each effect shows alone.

## Weights

From a 4M-step dry run of the 430M policy with every new term at weight 1
(same reset mix):

- **Scale:** the dense positive reward is ~3.8 per step (airdribble_seq 1.9,
  airdribble 0.6, contact_quality 0.5, aerial_distance 0.24, ...).
- **`air_touch_height`:** 0.0078 per step at weight 1. Weight 30 is ~6% of
  the per-step reward.
- **`flip_reset_gated`:** about 0.007 resets per car-minute, far too rare to
  size by per-step share, so it is sized per event. At weight 100 (40 after
  the ramp) a reset pays 50-100 (20-40), as does the follow-up touch; a goal
  pays 1200.
- **`air_dribble_bump`:** a bump pays 12, an air dribble bump 36 (up to 2x
  with the ball going at goal), and a demo 40-120 plus ~12 over the respawn.
  At the dry-run rates (1.6 bumps, 0.4 demos per car-minute) that is ~1.5% of
  the per-step reward, growing if the behavior is learned.

## Running

`experiments/run_experiments.sh` (tmux session `ippo_exp`) runs X0, FR and
ADB one after another in sessions `ippo_X0`, `ippo_FR`, `ippo_ADB`, each with
a pool eval + keep-best every 100M steps and at the end. It keeps
`EXPERIMENTS_STATUS.md` next to the run folders up to date.

## Keep criteria

An arm wins if all three hold:

- its best checkpoint beats X0's best head to head (1000+ games, above 52%);
- its pool score stays within ~2 points of X0's;
- its targeted event rate (flip resets/min, or air dribble bumps/min)
  clearly rises over X0's.

## Results

All evals: seed 424242, nice 19, air-time clamp ON (as deployed), fresh engine per game, mirrored seeds.
Bests: X0 = 1793405254 (~881M), FR = 1793412690 (~881M), ADB = ckpt_831600000 (831.6M). All warm-started from 430.8M.

### Head-to-head (1000 games, ±1 se = 1.6 pts)

| Match | W-L | Win % |
|---|---|---|
| FR-best vs X0-best | 502-498 | 50.2 |
| ADB-best vs X0-best | 521-479 | 52.1 |
| X0-best vs 430M | 634-366 | 63.4 |
| FR-best vs 430M | 634-366 | 63.4 |
| ADB-best vs 430M | 636-364 | 63.6 |

### Pool (400 games per opponent, win %)

| Best | 1v1.pt | 430M | Nexto | Necto | Element | Immortal | Pool |
|---|---|---|---|---|---|---|---|
| X0 | 59.2 | 62.5 | 86.0 | 98.5 | 97.5 | 96.2 | 83.3 |
| FR | 63.0 | 64.2 | 84.8 | 96.5 | 98.0 | 96.0 | 83.8 |
| ADB | 65.2 | 65.0 | 85.5 | 95.8 | 99.0 | 97.5 | 84.7 |

Baseline: 430M pool 79.0, 1v1.pt pool 77.5.

### Event rates (per min, mean of last 100M steps; first 50M in brackets)

| Arm | Flip resets | Air dribble bumps | All bumps | Demos |
|---|---|---|---|---|
| X0 | 0.0085 (0.0088) | 0.644 (0.562) | 1.66 | 0.450 |
| FR | 0.0109 (0.0088) | 0.633 (0.553) | 1.68 | 0.460 |
| ADB | 0.0094 (0.0081) | 0.568 (0.546) | 1.59 | 0.440 |

Reward share of total dense positive reward (~3.9/step) over the last 100M steps:

- flip_reset_gated: 0.04%. It was non-zero in 62% of iterations, at 0.0043/step during the w=100 ramp and 0.0017/step at w=40.
- Base flip_reset: 0.14-0.16% in every arm.
- air_touch_height: 6.55%, as designed.
- air_dribble_bump: logs exactly 0. It is zero-sum and the signed mean over both cars cancels, so its activation is invisible in metrics.

### Verdicts (keep = >52% h2h vs X0 over 1000, pool within 2 pts, targeted rate clearly up)

- **FR: not kept.** It tied X0 (50.2%), with pool +0.5. Flip resets went from 0.0085 to 0.0109/min, which is still about one per 90 minutes.
- **ADB: stronger, but no behaviour change.** It beat X0 52.1% (+1.3 se, p about 0.09, so not significant), had the best pool score (84.7) and the best result vs 1v1.pt (65.2). But air dribble bumps fell (0.568 vs 0.644), so the targeted-rate criterion fails.
- **Overall best: ADB-best.** It is the only best that won h2h vs X0, and it beats 430M 63.6% over 1000 games. Packaged as rlbot_indococo_ppo_adb_832M. The gain most likely comes from the air_touch_height shaping and the victim-gated demo, not from bumps.

### Diagnosis

1. **The flip-reset detector misses most real resets.** This is a bug in the metric and in the base flip_reset reward.
   - A RocketSim probe built air_near_ball-style setups with zero input. 268/300 got the flip back on contact, usually with on_ground() true on that step: RocketSim counts wheels on the ball as ground contact.
   - events.rs is_flip_reset and flip_reset.rs both bail out or clear state when on_ground() is true. With 8-tick steps, has_flip is already true by the next step, so the rising edge is never seen.
   - Result: every arm undercounts resets, and the w=70 base reward barely pays.
2. **flip_reset_gated does fire, but it is far too sparse.** It does not gate on on_ground(). Still, at 0.04% of reward against airdribble_seq at ~1.9/step, it gives no gradient toward seeking resets in open play.
3. **The setters are used at their configured share, but the resets they produce are passive.** The 0.25/0.25 shares match the config. About 89% of air_near_ball setups give a reset with no input, so the obtain reward pays for something the policy does not control.
4. **The ADB event is too loose, and the reward is symmetric.** The event already flags about 40% of all bumps, so it measures aerial 50/50s rather than dribble bumps. Because the reward is zero-sum in self-play, the victim learns avoidance as fast as the attacker learns to bump. Total bumps and ADB events both fell, and the term's share was only about 1.5%.

### Next-round fixes

1. **Fix reset detection.** Count a reset whenever has_flip rises above about 150 uu, with the ball within about 220 uu under the wheels, regardless of on_ground(), or check it per tick.
   - Apply this in events.rs, flip_reset.rs and flip_reset_gated.
   - Add a RocketSim-based test.
   - Re-measure the true rates of all bests.
2. **Reward using a reset, not getting one.** Put most of the weight on a dodge within 1.5 s of the reset that touches the ball goalward. Keep the obtain payout small, and pay nothing for obtain in the first 0.5 s of air_near_ball episodes.
3. **Make air_near_ball require action.** Start 400-800 uu from the ball with mismatched velocities. Ramp the share to about 35%.
4. **Tighten ADB.** The event needs at least 2 attacker air touches in the last 1.5 s, the ball within 250 uu, and the bump landing on the challenger. Make the reward attacker-only (or log its absolute value), and raise its share to about 4-5%.
5. **Improve logging.** Add RewardAbs/<term>, RewardNonzero/<term> and per-setter episode counts.
6. **New base for the next round.** Keep air_touch_height (w=30) and the victim-gated demo as the base, and use the ADB config as the next control.

Packaged: ~/ippo_runs/exp_ADB/bots/rlbot_indococo_ppo_adb_832M (+ .tar.gz), agent_id indonesian_coconut/indococo_ppo_adb_832m.

## Round 2: FR2 (flip resets with fixed detection)

### The detection bug

RocketSim treats wheels on the ball like a landing: with three or more
wheels in contact (ball included) `is_on_ground` is true and on that tick the
jump is re-armed and `has_flipped` / `has_double_jumped` are cleared. Round 1
counted a reset only on a step where the car was *not* `on_ground()`, touched
the ball and `has_flip` rose, so it missed almost every reset. The base
`flip_reset` reward (weight 70) also cleared its state on `on_ground()`, so it
almost never paid either. Wheel contacts also do not raise `CarHitBall`, so
the touch requirement missed more.

Fix (`src/resets.rs`): a reset is a re-armed jump/flip flag while the wheels
touch the ball and nothing else, with the car above 150 uu and the ball
center above 250 uu (so landing on a rolling ball does not count). It is checked
every physics tick through `SharedInfoProvider::on_tick`, so a reset followed
by a jump inside the same 8-tick step still counts. The events, `flip_reset`,
`flip_reset_gated` and `flip_reset_use` all use it, and a step-level version
of the rule covers states without tick data. `tests/flip_reset_sim.rs` checks
it in RocketSim: a scripted reset under the ball is detected (tick and step
rule), a reset followed by a jump in the same step is detected, floor and
wall landings are not, and the two rules agree on every step of 400 setter
episodes.

### Design

- **Reward `flip_reset_use`, weight 80** (`experiments/fr2.toml`; the base
  `flip_reset` is set to 0 because the fix would make it pay 70 per obtained
  reset plus dense shaping):
  - obtain 0.1 (8 points), 0.5x for each repeat, at most 3 per flight, ball
    above 300 uu and under the wheels. Nothing in an episode's first 0.5 s.
  - use 1.0 (20-80): a dodge within 1.5 s of the reset, then within 0.6 s a
    touch that sends the ball toward the opponent goal, scaled by that speed
    up to 2000 uu/s.
  - shot 0.5 (40) if the ball heads on target at 500+ uu/s within 3 s of the
    reset; goal 1.0 (80) if the team scores within 3 s.
- **Setter `air_reset`**: the car starts 400-800 uu from the ball, up to 50°
  off straight under it, with a 200-700 uu/s velocity mismatch in a random
  direction and its wheels up to 90° off the ball. With no input it resets in
  0% of 200 episodes; `air_near_ball` resets passively in 89%.
- **Setter shares** ramp over three 100M stages: `air_reset` 0.15 / 0.23 /
  0.30 and `air_near_ball` 0.05 (20% / 28% / 35% reset setups), with kickoff
  0.35 / 0.27 / 0.20, random 0.1 + 0.1, and `wall_air_dribble` 0.25.
- **Base**: the ADB rewards, warm-started from ADB-best (`ckpt_831600000`),
  with the same opponent pool. LR 5e-5, held for 100M steps, then cosine to
  0.4x by 300M.
- **Metrics**: `RewardAbs/` and `RewardNonzero/` per term, `Setters/<kind>
  share`, and `Events/Flip Resets per min @<kind>`. Each 100M eval also runs
  `indococo-train rates` (300k steps vs 430M over
  `experiments/rates_mix.toml`) and stores the result under
  `flip_reset_rates`.

Run: `ARMS=FR2 WARM=<ADB-best checkpoint> SEED_BEST=<exp_ADB/bots/best>
RATES_STEPS=300000 experiments/run_experiments.sh`.

### FR2 result

FR2's final checkpoint (1132M) beat ADB-best 57.2% head to head but scored
83.5 on the pool (ADB-best 84.7). Its true reset rate was 0.051/min, with no
earned resets from `air_reset`, no uses and one goal after a reset. The
policy almost never reaches a reset position, so the sparse use reward
rarely fires.

## Round 3: FR3 (staged reset curriculum)

### Design

- **Setter `reset_curriculum`, 28% of episodes** (`src/curriculum.rs`):
  adaptive levels 0-9 from "ball almost on the wheels" to `air_reset`
  difficulty, blended by `t = (level / 9)^1.5`.
  - Level 0: 40-80 uu wheel gap, wheels within 10 degrees, closing at
    60-120 uu/s while spinning at 1.5-2.5 rad/s. Without input the wheels
    usually turn away before contact.
  - Level 9: 500-800 uu gap, wheels up to 90 degrees off, 200-700 uu/s
    velocity mismatch.
  - Success is an earned reset: after 0.33 s of control and within 3 s.
  - After 200 attempts at the current level, >60% success advances a level
    and <25% backs off one. 20% of episodes replay an easier level.
  - **Baselines per level** (150 setups each, `tests/reset_curriculum_sim.rs`):

    | Level | No input | Random input | Scripted wheel alignment (pitch/roll only) |
    |---|---|---|---|
    | 0 | 0.073 | 0.000 | 0.547 |
    | 1 | 0.047 | 0.000 | 0.440 |
    | 2 | 0.007 | 0.000 | 0.127 |
    | 3 | 0.007 | 0.000 | 0.053 |
    | 4-9 | ≤0.007 | 0.000 | ≤0.027 |

- **Reward `reset_align`, weight 400** (`src/rewards/reset_align.rs`):
  - While airborne above 300 uu, within 400 uu of a ball above 300 uu:
    `phi = max(0, underside cos) * (1 - dist / 400)`.
  - It is potential-based: each step pays `phi - phi_prev`, so loops sum to
    zero and hovering pays nothing.
  - Positive pay is capped at 1 (400 points) per episode.
- **`flip_reset_use`, weight 600** (FR2's parameters, obtain grace 0.3 s):
  - obtain 60, then 30, then 15;
  - use 150-600 for a dodge within 1.5 s plus a goalward touch;
  - shot 300; goal 600 on top of the goal term.
  - The base `flip_reset` stays at 0.
- **Setter mix** (`experiments/train_fr3_template.toml`):
  - kickoff 0.32 for the first 100M steps, then 0.30;
  - random 0.1 + 0.1, `air_near_ball` 0.05, `reset_curriculum` 0.28,
    `wall_air_dribble` 0.15;
  - `air_reset` dropped (the curriculum's top level covers it).
- **Base**: the ADB rewards, warm-started from ADB-best (`ckpt_831600000`,
  the best pool score). FR2-final won the head-to-head but has a lower pool
  score and learned no resets, so it adds nothing for this round.
  Training setup:
  - LR 5e-5 held for 100M steps, then cosine to 0.4x by 300M;
  - opponent pool and keep-best as in FR2.
- **Evals** every 100M steps: pool plus `indococo-train rates` (300k steps vs
  430M over `experiments/rates_fr3.toml`). Rates cover kickoff/open play,
  `air_reset`, and the curriculum pinned at level 2. They report resets/min,
  the earned share and uses/min.

### Smoke runs

| Run | Change | Steps | Level-0 success | `reset_align` share of \|reward\| | sps |
|---|---|---|---|---|---|
| 1 | first design: align w=10, improvement-only, use w=80, level-0 spin 2-3.5 rad/s | 17M | 0.8% | 0.016% | 45-57k (with the start eval) |
| 2 | spin 1.5-2.5, ease 1.5, align w=400, use w=600 | 23M | 1.2% (no-input baseline 7%) | 0.64% | 58-69k |
| 3 | potential-based `reset_align`, obtain grace 0.3 s | 39M (to 870M) | 0.6-1.7%, flat (no-input 7%) | 1.8% (signed mean −0.06: no farming) | 49-66k |
| 4 (the run) | fallback: level-0 gap 30-60 uu, spin 1-2 rad/s (no-input 18%, scripted 56%), window 100, entropy 0.025, air dribble/aerial/contact_quality terms off in curriculum episodes | first 35M | 4.3% → 5-6%, still level 0 | 1.5-1.9% | 45-64k |

In run 2, improvement-only shaping paid nothing at level 0: the car spawns
near its best alignment, so cancelling the spin earned nothing. Hence the
potential-based version in run 3.

Run 4's fallback adds `setter_scale` to the reward config: per setter kind,
term weight multipliers. In `reset_curriculum` episodes `airdribble`,
`airdribble_seq`, `air_touch_height`, `aerial_distance` and `contact_quality`
are 0, because nose/roof touches of the raised ball paid those terms (about
21% of |reward| in total) right away and competed with wheel contact. The
level-0 table above is for runs 2-3; run 4's easier level 0 measures no input
0.18, random 0, scripted 0.56 (level 1: 0.13 / 0 / 0.52).

Run: `ARMS=FR3 WARM=<ADB-best checkpoint> SEED_BEST=<exp_ADB/bots/best>
RATES_STEPS=300000 RATES_MIX=rates_fr3.toml experiments/run_experiments.sh`.

Run 4 was stopped at 895.6M steps (last checkpoint 881.7M) on 2026-10-31
around 2:16 PM ET to run the air reward audit first. Its curriculum never left
level 0: level-0 success averaged 4.8% over the last 50 iterations (no-input
baseline 18%), resets 0.037/min overall and 0.118/min in curriculum episodes.
The run folder is `exp_FR3_run4` (note in `STOPPED.md`).

## Round 4: AUD (air reward audit)

### Why

The four air dribble terms are E8B2 ports from the Python stack
(`freestyleMechs.py` `AirdribbleReward`, `AirDribbleSequenceReward`;
`customRewardsGYM.py` `AerialDistanceReward`), plus `air_touch_height` (added
for ADB). Per car-step, last third of each run (weighted):

| Run | airdribble | airdribble_seq | air_touch_height | aerial_distance | share of positive shaping | share of \|reward\| | goal term \|r\| |
|---|---|---|---|---|---|---|---|
| E8B2 400-600M | 0.59 | 1.86 | - | 0.22 | 73% | - | - |
| ADB | 0.61 | 1.95 | 0.25 | 0.24 | 75% | - | - |
| FR2 | 0.62 | 2.09 | 0.26 | 0.25 | 77% | 22.7% | 2.31 |
| FR3 run 3 | 0.59 | 1.92 | 0.24 | 0.23 | 73% | 20.9% | 2.52 |

One goalward touch under the ball pays all four: height 3x, goalward ball
speed 3x, carry distance 2x. `airdribble_seq` pays at least 0.55 x 55 = 30
per chained touch in any direction, with no decay or cap; `aerial_distance`
pays car and ball travel in any direction; `airdribble` pays the last toucher
for flying near the ball without touching it, with 0.15 / 0.35 floors when
the ball goes away from goal. Cars are airborne 52% of the time but touch the
ball on ~6.7% of steps, and no goal-from-aerial metric existed.

### Design (`experiments/aud.toml`, extends ADB)

- `air_touch_height` 30 -> 0.
- `airdribble_seq` 55 -> 50 (see try 1 below): touch + chain bonus x max(0.1, goalward ball
  speed), 0.8 decay per touch in a chain, capped at 6 touches, carry only
  ball progress toward goal.
- `airdribble` 40 -> 50: goal-direction and push floors 0, pays only within
  0.5 s of the carrier's last touch.
- `aerial_distance` 40 -> 38: ball progress toward goal only.
- Try 1 (`exp_AUD_try1`, stopped at 846.2M, 14.6M steps in): with `airdribble_seq`
  20, `airdribble` 20, `aerial_distance` 15 the four terms were 3.8% of
  |reward| (target 8-12%), too little aerial pay. The run uses x2.5:
  `airdribble_seq` 50, `airdribble` 50, `aerial_distance` 38, with the same
  structural reworks; at 15.5M steps the four terms are 9.0% of |reward|.
- New metric `Events/Aerial Goals per min` (and `Events/Goals per min`).

Arms: AUD and CTRL (`adb.toml` unchanged), each 300M steps from ADB-best
(`ckpt_831600000`), run one after another with the same opponent pool, setter
mix and LR schedule (`train_template.toml`). The trainer has no seed option,
so RNG seeds differ. Pass: the four air terms at 8-12% of |reward|, aerial
goals/min not lower than CTRL, 1000-game h2h AUD vs CTRL >= 50% (seed
424242), pool score within one se.

Run: `ARMS="AUD CTRL" WARM=<ADB-best checkpoint> SEED_BEST=<exp_ADB/bots/best>
RATES_STEPS=300000 experiments/run_experiments.sh`.

### CTRL dropped; FR4 next

CTRL (an unchanged ADB continuation) was dropped at the user's request, so
AUD's result can't be fully separated from 300M more steps of training. AUD is
compared against ADB-best instead (1000-game h2h, seed 424242, and the 400-game
pool). Right after AUD's training ends, FR4 starts from AUD's final checkpoint.

### AUD result

AUD-final (1131.6M) beat ADB-best 646-354 (**64.6%**, ±1.5) over 1000 games
(seed 424242) with a 400-game pool score of **87.0** (1v1.pt 72.5, 430M 69.5,
Nexto 87.2, Necto 97.5, Element 99.0, Immortal 96.5; ADB-best 84.7). The four
air terms ended at 8.35% of |reward| (last 20 iterations), inside the 8-12%
target, and aerial goals held at about 0.40/min. Flip resets on
`rates_mix.toml`: 0.111/min, 0 uses. Without CTRL the gain can't be split
from 300M more steps. Shipped as `checkpoints_to_test/aud_1132M.bpk`.

## Round 5: FR4 (flip resets on the audited rewards)

`experiments/fr4.toml` = `aud.toml` + the FR3 run-4 reset setup:
`flip_reset_use` 600 (obtain grace 0.3 s), potential-based `reset_align` 400,
and `setter_scale.reset_curriculum` zeroing `airdribble`, `airdribble_seq`,
`aerial_distance` and `contact_quality` (`air_touch_height` is already 0).
`train_fr4_template.toml` is the FR3 template (curriculum 28%, kickoff
0.32 then 0.30, entropy 0.025, LR 5e-5) with the LR hold moved to
1131.6M + 100M, then cosine to 0.4x. 300M steps (1131.6M -> 1431.6M), run
folder `exp_FR4`, tmux session `ippo_FR4`.

### FR4 result

FR4-final (1431.6M) beat ADB-best 633-367 (**63.3%**) and AUD-final 532-468
(**53.2%**, ±1.6) over 1000 games each (seed 424242), with the best pool score
so far, **87.1** (1v1.pt 68.0, 430M 71.0, Nexto 89.8, Necto 98.0, Element 99.5,
Immortal 96.5). No resets: the curriculum stayed at level 0 for all 300M steps
(level-0 success about 4% against 18% for no input), and `rates_fr3.toml` gave
0.003 resets/min with 0 uses. The chain's FR4 driver exited before training
ended, so the final evals were run by hand (`~/ippo_runs/fr4_final/`).
Shipped as `checkpoints_to_test/fr4_1432M.bpk`. Full write-up:
`docs/experiments/REPORT.md` sections 7-8.

## AUD 1132M -> rlbot_submission 1v1.pt (2026-10-31)

The Rust actor has the same layout as the Python `DiscreteFF` (92 -> 2048-2048-1024-1024 -> 90, ReLU, softmax). Its observations match `DefaultObs` and its actions match `LookupTableAction`, so the weights convert directly:
`indococo-train export <ckpt> x.safetensors`, then `tools/bpk_to_pt/convert.py x.safetensors <old 1v1.pt> out.pt`
(the old file is read only for key order and dtype).

Parity checks:
- Fixed test input: Rust and torch probabilities differ by at most 9.3e-10; both pick the same action.
- 10,030 recorded RocketSim observations: Rust `V2DefaultObs` and `rlbot_submission/obs.py` differ by at most 6.0e-8. Policy argmax agrees on 100%.
- 200 games in pool_eval: the converted file beat the previous 1v1.pt 135-65 (67.5% ±3.3).

master f571bf7 replaced `rlbot_submission/policies/1v1.pt` (sha256 15e16300…53f68). The previous version is at tag `pre-aud-1v1` (sha256 e1823a33…c4a24e).

## Round 6: FR5 (behavior-cloned flip resets, then PPO)

### Why

FR2-FR4 never left curriculum level 0: the PPO policy earned a reset ~4% of
level-0 episodes, doing nothing earns 18%, and the continuous scripted
aligner 56%. FR5 first teaches the skill by imitation, then lets PPO refine it.

### Phase A: discrete expert (`src/expert.rs`)

Level-0 earned success (480 episodes, same setups; `indococo-train curr`):

| policy | success | uses per success |
|---|---|---|
| no input | 17.9% | 0 |
| aligner, nearest table action | 39.6-43.3% | 0 |
| one-step lookahead, alignment score | 31.0-34.2% | 0 |
| lookahead + 4-step aligner rollout (final expert) | 51.7-55.4% | 98% |
| continuous aligner (per tick, reference) | 56% | - |

Discretizing the aligner costs about a quarter of its success; a short
lookahead recovers almost all of it. The use phase only worked once two
RocketSim facts were handled: wheels on the ball count as ground, so the
first jump press jumps off the ball (a second press dodges), and the
table's directional jump actions all carry `handbrake = true`.
Expert success by level: L1 44.5%, L2 15.4%, L3 5.3%, L4 3.1%, L5 1.2%
(no input: 10.2%, 3.1%, 0.6%, 0.2%, 0%). The old advance bar (60% over the
window) is above even the expert at level 0, which is one reason FR2-FR4
never advanced; FR5 advances at 35% and backs off below 12%.

### Pretraining (`tools/bc/bc_pretrain.py`)

Data: 712k expert-labelled flier states (L0 8k episodes, L1 5.5k, L2 3k,
L3 2k; 10-15% random executed actions in most of them, labels always the
expert's) and 600k normal-play observations from FR4-final (sampled actions,
the FR4 setter mix without the curriculum). Loss: cross-entropy to the
expert on curriculum states + KL(FR4-final || student) on normal states,
Adam, batch 4096+4096.

| actor | steps, lr | label acc | L0 greedy | L0 sampled | uses/success (greedy) | 200-game h2h vs FR4-final |
|---|---|---|---|---|---|---|
| FR4-final | - | - | 1.9% | 2.9% | 11% | - |
| bc_v1 | 3k, 5e-5 | 12% | 19.6% | 10.2% | 81% | - |
| **bc_v2** | 10k, 1e-4 | 19% | **31.5%** | 18.3% | 89% | **47.0%** (94-106, se 3.5) |
| bc_v3 (+ DAgger data from v2) | 15k, 1e-4 | 18% | 28.3% | 18.3% | 93% | 44.5% |

Label accuracy stays low because the lookahead expert breaks near-ties
between similar actions; what matters is the success rate. bc_v2 went to
phase B: 16x FR4's level-0 success greedy, ~6x sampled, uses the regained
flip on ~90% of its resets, and stays within one standard error of FR4-final
head to head.

### Phase B: PPO (`experiments/train_fr5.toml`, `experiments/fr5_launch.sh`)

Warm start at 1431.6M: bc_v2 actor, FR4-final critic and return stats, 10M
steps of critic-only warm-up, then 290M steps of PPO with `fr4.toml`
rewards, entropy 0.015 (FR4: 0.025), curriculum 30% of episodes (advance
35%, back off 12%), fixed opponents 1v1.pt and FR4-final. Run folder
`~/ippo_runs/exp_FR5`, tmux `ippo_FR5`; after training the script runs the
1000-game h2h vs FR4-final and AUD-final (seed 424242), the 400-game pool,
`rates` and `curr` (L0-2, greedy and sampled) into `~/ippo_runs/fr5_final`.

First attempt (plain PPO): over the 10M-step critic warm-up the training
level-0 success (sampled, against the opponent mix) held at 13-14%; in the
first ~15M PPO steps it fell to 8% (25-report means: 14.2, 13.0, 11.9, 12.2,
10.9, 8.2%) while policy entropy fell too (3.66 -> 3.53), so PPO was
actively moving away from the cloned skill, not flattening it. Stopped and
restarted from the warmed-up 1441.6M checkpoint (BC actor unchanged).

Restart: a BC auxiliary loss inside PPO would need a framework change, so
`fr5_launch.sh` alternates instead: PPO in 25M-step chunks, and after each
chunk a short BC refresh of the latest actor (1500 steps, lr 5e-5: expert
cross-entropy on the curriculum + DAgger data, KL to the chunk's own PPO
actor on normal play). The PPO actor is kept as `actor_ppo.bpk` in that
checkpoint, and `logs/bc_refresh.jsonl` records level-0 success (greedy and
sampled) of both actors at every refresh.

### FR5 result

Training ended at 1731.6M (checkpoint dir `exp_FR5/checkpoints/1793494122`;
11 BC refreshes, 1466.6M-1716.6M). PPO-only greedy level-0 success after each
25M chunk climbed from 7.9% to 25.2% (BC-refreshed actor flat at ~30%), so
the cloned skill now survives PPO. Final checkpoint (`fr5_final/curr.jsonl`,
960 eps): L0/L1/L2 greedy 27.4/18.4/8.5%, sampled 19.1/12.3/4.6%, ~91% of
resets used. Real play (`rates_fr3.toml`, 300k steps): 7 resets in 1067
episodes, **0 uses**. The curriculum level never left 0 in training (train L0
success ~9% over the last 100M vs the 35% bar).

**Eval bug:** the final export failed (`logs/final_policy.safetensors`
already existed and burn-store doesn't overwrite by default), so the h2h
(44.8% vs FR4-final, 44.1% vs AUD-final) and pool400 (82.8, Nexto 85.5)
scored the stale bc_v2 warm start (sha256 matches an export of
`checkpoints/1431600000`), not 1731.6M. `curr`/`rates` are valid. Fixed:
`export` now overwrites, and `fr5_launch.sh` removes the target and aborts on
export failure. Re-run with a fresh export (`fr5_final_fixed/`): 1731.6M
scored 44.9% vs FR4-final, 46.6% vs AUD-final (1000 games, seed 424242),
pool400 83.0 (Nexto 82.8%); 0 real-game reset uses.

Not shipped: no reset use in games and <50% vs FR4 fails the keep rule (uses resets in games
while >=48% vs FR4, or >50% vs FR4). Next: BC/KL term inside the PPO loss;
curriculum levels nearer real game states; reset-use reward only when it
leads to a shot/goal; lower the reset_curriculum share (27-30%). Full
write-up: `docs/experiments/REPORT.md` section 9.

## Round 7: FR6 (keep FR4's game strength, practice the levels the eval uses)

### Why
FR5 never used a reset in games and lost strength. Fresh re-eval of FR5 1731.6M
(`fr5_final_fixed/`, the original numbers scored a stale export): 44.9% vs
FR4-final, 46.6% vs AUD-final (1000 games, seed 424242), pool400 83.0 (Nexto
82.8). Diagnosis: (1) the adaptive curriculum never left level 0 while
`rates_fr3.toml` pins level 2; (2) each BC refresh distilled toward the
*current* actor, so normal play drifted with nothing pulling it back;
(3) reset practice was 27-30% of episodes.

### Small tests (`fr6_bc/`, 3000 BC steps, use-phase weight 3, KL to FIXED FR4-final)
Expert data: FR5 sets + new DAgger sets from FR5-final at L1/L2/L3 + expert L4.

| start | KL | curr L0 / L2 greedy | rates 100k resets/uses | h2h vs FR4 (200 g) |
|---|---|---|---|---|
| FR5-final | 2 | 30.2% / 9.6% | 3 / 2 | 33.0% |
| FR5-final | 5 | 30.6% / 10.6% | 5 / 1 | 40.5% |
| FR4-final | 5 | 20.6% / 4.4% | 0 / 0 | 52.5% |

The FR5 actor's skill comes with weaker play that the BC anchor doesn't fix;
FR4+BC keeps strength and still has a cloned skill. Chosen: FR4-final + BC (KL 5).

### Setup (`experiments/train_fr6.toml`, `experiments/fr6_launch.sh`)
- Start: FR4-final actor after the BC above (`fr6_bc/t_fr4_kl5`), FR4 critic, 10M critic warm-up; 1431.6M -> 2631.6M.
- Rewards: `fr4.toml` unchanged (flip_reset_use 600 with shot/goal bonus, reset_align 400).
- Setters: kickoff 0.40, random 0.15+0.15, air_near_ball 0.05, wall_air_dribble 0.10,
  reset_curriculum **fixed** levels 1/2/3 at 0.04/0.05/0.03, air_reset 0.03 (reset practice 15%).
- FR4-final opponent weight 1.5 (was 1.0); entropy 0.015; LR hold to 2131.6M then cosine to 0.4x.
- Every 50M: BC refresh (1500 steps, `bc_pretrain.py --teacher` = FR4-final, KL 5, use weight 3)
  then a mid-run eval into `logs/mid.jsonl` (rates 100k steps + 200-game h2h vs FR4-final).
- Final evals into `fr6_final/` (FR5 conventions; export target deleted first, aborts on failure).
- Keep rule: real-game uses > 0 and >= 48% vs FR4-final over 1000 games, or > 50% vs FR4.

### FR6 result
Training ended at 2631.6M (checkpoint dir `exp_FR6/checkpoints/1793540902`, BC-refreshed actor;
fresh export, final evals in `fr6_final/`, seed 424242):

| measure | FR6-final | FR4-final |
|---|---|---|
| h2h vs FR4-final (1000 g) | **48.0%** (480-520) | — |
| h2h vs AUD-final (1000 g) | 47.6% (476-524) | 53.2% |
| pool400 | 85.0 (1v1.pt 65.8, 430M 69.3, Nexto 85.8, Necto 96.5, Element 98.3, Immortal 94.5) | 87.1 |
| rates_fr3 300k | 9 resets, **4 uses**, 0 goals after reset (all uses in reset_curriculum spawns; kickoff 1 reset, 0 uses) | 0 uses |
| curr L0/L1/L2 greedy | 29.8 / 22.0 / 9.5% (~93% used) | 1.9% L0 |

Mid-run (24 chunks): 1-9 resets and 0-4 uses per 100k steps, 0 goals after reset in every
check, 200-game h2h vs FR4 43-58% (mean 48.8%), no trend.

Shipped: meets the keep rule (uses > 0 and >= 48% vs FR4, at exactly 48.0%) as
`checkpoints_to_test/fr6_2632M.bpk`. First checkpoint that uses resets in play, but rarely,
never from kickoff play, and never yet into a goal. Next: use reward only when it leads to a
shot/goal; spawns from real aerial situations; BC/KL term inside the PPO loss. Full write-up:
`docs/experiments/REPORT.md` section 10.

## Round 8: FR7 (resets from real play that lead to shots/goals)

### Why
FR6-final (2631.6M, 48.0% vs FR4) was the first bot to use resets in games,
but all 4 uses (300k-step rates) came from practice setters, none from
kickoff play, and 0 goals after a reset. Its synthetic setups (air_reset,
reset_curriculum) do not look like the aerials the bot reaches on its own,
and `flip_reset_use` paid most of its value for any goalward dodge touch.

### Changes (config-gated, `experiments/fr7.toml`, `train_fr7.toml`, `fr7_launch.sh`)
- **Real-play practice:** new `replay` setter + `indococo-train snapshots`
  (README "Real-play snapshots"). 1M steps of FR6-final self-play
  (kickoff/random) gave 11,786 aerial-near-ball states (`fr7_snap/train.f32`),
  each taken 0-1 s before the car is under the ball. 18% of training
  episodes start there. Eval states come from FR4-final self-play
  (`fr7_snap/eval.f32`, 5,758 states) so evals don't replay training states.
- **Outcome-gated reset reward:** `flip_reset_use` use_weight 1.0 -> 0.4,
  shot_bonus 0.5 -> 1.5, goal_bonus 1.0 -> 3.0.
- **Earned resets in normal play pay more:** `setter_scale` flip_reset_use
  x2 in kickoff/random/replay episodes, x0.5 in reset_curriculum/air_reset.
- Synthetic drills 15% -> 8% (curr L1/L2 3% each, air_reset 2%); kickoff
  38%, random 26%, wall_air_dribble 6%, air_near_ball 4%.
- FR6-final added as a fixed opponent (weight 1.0, FR4 1.5, 1v1.pt 1.0).
- Kept from FR6: BC refresh after each 50M chunk (expert CE + KL 5 to fixed
  FR4-final), 10M critic warm-up, cosine LR (hold 600M).
- Mid-run (`logs/mid.jsonl`): `rates_fr7.toml` 150k steps split by setter
  (kickoff, random, replay, air_reset, reset_curriculum) + 200-game h2h vs FR4.
- Not done: the BC/KL-inside-PPO-loss framework change (deferred; the
  per-chunk BC refresh already anchors strength and the framework pin is
  unchanged).

### Small tests (2026-11-01)
- `snapshots` 50k steps on FR6-final: 337 states in 9 s (16 threads).
- `rates` 60k steps of FR6-final on rates_fr7 with those states: replay
  episodes start with the car airborne 46% of the time (49/106 vs 0/136 for
  kickoffs); FR6-final gets 0 resets anywhere in 60k steps, so the baseline
  on real-play states is ~0.
- First FR7 PPO iterations: 59.7k sps, setter shares as configured.

### Run
Warm start FR6-final (actor + critic, step 2631.6M) -> 3631.6M. Runs dir
`~/ippo_runs/exp_FR7`, finals `~/ippo_runs/fr7_final` (1000-game h2h vs
FR4-final and FR6-final, pool400, rates_fr3 + rates_fr7 300k, rates_fr7 300k
on FR6-final as reference, curriculum L0-2). After the finals the driver
continues automatically (FR7b, FR7c, FR7d: 1.0B each from the best chunk by
normal-play uses+goals with h2h_FR4_200 >= 0.48) so the GPU never idles.

Restart, Nov 1 11:12 AM ET: the first attempt (9:18 AM to 11:10 AM ET) never got
past chunk 1. The driver seeded the start checkpoint in a dir named by the step
count (`2631600000`), but trainer checkpoint dirs are named by unix time
(~1.79e9) and both the trainer and the driver pick the highest name, so every
chunk resumed from the start dir, trained the same 50M steps, and the BC refresh
was applied to the start actor, not the PPO result (5 chunks, mid h2h vs FR4 0.43
to 0.495). The launcher now names the seeded dir after START_CK's own timestamp
and dies if a chunk's steps do not advance. The bad attempt is kept in
`~/ippo_runs/exp_FR7_bugged`; FR7 restarted from FR6-final.

### Results (2026-11-01, REPORT.md §11)
Trained 11:12 AM -> 4:30 PM ET, finals done 4:51 PM ET. Seed 424242, fresh exports.
- FR7-final (3631.6M, `exp_FR7/checkpoints/1793568505`): 47.2% vs FR4-final,
  48.6% vs FR6-final (1000 g), pool400 84.9 (Nexto 85.3). rates_fr3 300k:
  9 resets / 2 uses / 0 goals_after_reset (uses from reset_curriculum);
  rates_fr7 300k: 4 / 1 / 0, kickoff+random+replay 0 / 0 / 0 (FR6-final on
  the same mix: 2 / 0 / 0). Curriculum greedy L0 29.0%, L1 22.6%, L2 10.2%.
- Mid-run (20 checks, 150k steps each): 37 resets, 8 uses, 1 goal after a
  reset (3491.6M, from a reset_curriculum spawn, the first ever); only
  normal-play use was 1 kickoff use at 2891.6M; replay episodes never reset.
  h2h vs FR4 (200 g) 42.5-56.0%, mean 50.0%.
- 3491.6M chunk (`fr7_keep/3492M`, evals in `fr7_keep/3492M/eval`): 52.5% vs
  FR4, 51.3% vs FR6 (1000 g), pool400 85.9; rates_fr3 300k 9 / 1 / 0,
  rates_fr7 300k 2 / 0 / 0.
- Push rule: not met. Final < 48% vs FR4; 3491.6M is strong enough but has
  no normal-play uses or goals on the 300k checks and fewer uses than FR6.
  Nothing pushed to checkpoints_to_test.
- Verdict: real-play spawns plus the outcome-gated reward kept strength but
  did not move resets into normal play.
- Follow-up: driver auto-started FR7b at 4:51 PM ET from 2891.6M
  (`exp_FR7/checkpoints/1793554256`, the chunk with the kickoff use), same
  config, 1.0B steps (~7 h), then FR7c/FR7d.


### FR7b results (2891.6M -> 3891.6M, finals 10:51 PM ET Nov 1)
Same FR7 config from the 2891.6M chunk. Final 3891.6M (`exp_FR7b/checkpoints/1793590116`,
kept in `~/ippo_runs/fr7_keep/fr7b_3892M`): 49.7% vs FR4-final, 50.8% vs FR6-final
(1000 g, seed 424242), pool 86.5 (Nexto 87.8), botpack5 Ripple 51.5 / Kira 52.5 /
Dice 48.2 / Chronos 68.2 / GalactusV2 14.5. rates_fr7 300k: 3 resets / 1 use / 0 goals
(use from reset_curriculum); rates_fr3 300k: 5 / 2 / 0 (FR6: 9 / 4 / 0). Curriculum
greedy L0 31.6%, L1 26.8%, L2 10.1%. Mid checks: 43 resets, 11 uses (1 normal-play,
random, at 3401.6M), 0 goals after a reset; h2h vs FR4 (200 g) 42-55.5%.
Not pushed (no normal-play uses or goals at the finals). FR7c started from FR7 3491.6M
(52.5% > 49.7%). REPORT.md §11.5, `docs/experiments/data/fr7b_mid.csv`.

## Benchmark: RLBot v5 botpack ML bots (2026-11-01)

### Why
The old pool (Nexto, Necto, Element, Immortal) is saturated: FR4/FR6 win
86-99% against it, so it no longer tells strong checkpoints apart. The RLBot v5
botpack (github.com/RLBot/botpack @ ef7fb02, "Add 8 new Nexto+ bots", merged
Nov 1 2026) ships several stronger ML bots with weights.

### Survey (bots with a trained policy file)
| bot | repo | format | 1v1 | status |
|---|---|---|---|---|
| Nexto, Necto | VirxEC/NectoFamily | TorchScript | yes | already in pool.toml |
| Element | VirxEC/Elementv5 | pickled torch | yes | already in pool.toml |
| Immortal | RLBot/RLBotPack (v4) | TorchScript | yes | already in pool.toml |
| Ripple v1.1 (v1.0 too) | Rolv-Arild/Ripple-RLBot | ONNX (+BC base) | yes | **added** |
| Kira | stepkrav06/Kira | GigaLearn TorchScript | yes | **added** |
| Dice | V1XT1/Dice-BotPackV5 | GigaLearn | yes | **added** |
| Chronos | KingJake3113/Chronos | GigaLearn | yes | **added** |
| GalactusV2 | SoldierDoge/GalactusV2 | GigaLearn | yes | **added** |
| Fury 200B | HappyBavarian07/FuryBotpack | GigaLearn | yes | skipped: custom 400-line obs + kickoff code + own action parser |
| Wisp v2, Willo 24k | NicEastvillage/RLBot-Wisp-v2-py, RLBot-Willo-24k | GigaLearn (Python runtime) | Wisp yes, Willo 3s-focused | skipped for now: obs needs RLBot ball prediction + ETA features via its packet adapter |
| Ducky | bccessnadev/RLBot-Ducky | RocketForge/GigaLearn | ? | skipped: RocketForge `agent_setup.json` pipeline |
| Swishy | bccessnadev/RLBot-Swishy | GigaLearn | hoops | skipped: hoops only |
| ChadGPT | thecosmicskye/ChadGPT | bf16 sharded relational model | 3v3 hivemind | skipped: 3v3 only |
| TensorBot (v4, v5) | HappyBavarian07/TensorBot-v5 | torch `.pt`, blue/orange models | ? | skipped: separate per-team models, undocumented obs |
| Seer | RLBot/RLBotPack (v4) `RLBotPack/Seer` | LSTM state dict `Seer.pt` | yes | **added** (packet shim, see below) |
| Omus, Monkey, Vector, Engine | RLBot/RLBotPack | SB3 zip | yes | skipped: old SB3 bots, weaker than Necto |

### Setup
`tools/pool_eval/pool_botpack5.toml` (separate from `pool.toml` so old pool
scores stay comparable), adapters in `poolkit/botpack5.py`, weights fetched by
`fetch_bots.sh` (not committed: Ripple is CC BY-NC-SA 4.0, the GigaLearn bots
state no license). Same protocol as pool400: 400 games per opponent (200 seeds
x both sides), seed 424242, first goal wins. Ripple runs with its action mode
fixed to `kl` (its bandit's first arm). Sanity: every new bot beats zero and
random 6-0 and beats Nexto and Immortal side-symmetrically (Ripple 29-11 vs
Nexto, Kira 29-11, Dice 34-6, Chronos 27-13, Galactus 17-3).

### Results (400 games each, decisive win %, ±1 se)
| opponent | FR6-final | FR4-final |
|---|---|---|
| Chronos | 67.2 ± 2.4 (269-131) | 68.5 ± 2.3 (274-126) |
| Kira | 53.0 ± 2.5 (212-188) | 54.8 ± 2.5 (219-181) |
| Dice | 53.0 ± 2.5 (212-188) | 54.5 ± 2.5 (218-182) |
| Ripple v1.1 (kl) | 55.8 ± 2.5 (223-177) | 52.0 ± 2.5 (208-192) |
| **GalactusV2** | **15.5 ± 1.8 (62-338)** | **17.8 ± 1.9 (71-329)** |
| mean (5 bots) | 48.9 | 49.5 |

| Seer | 100.0 (400-0) | 99.5 ± 0.4 (398-2) |

A repeat FR4-final vs Galactus run gave 70-330 (17.5%). No timeouts.

Seer (added the same day): Neville Walo's 1v1 LSTM bot from the v4 pack
(commit 0033a98, pack license MIT; the RLRL source repo named in its bot.cfg
is not public). The adapter runs its own `helper.py` (network, feature
imputation, one-hot previous action) on a v4-packet view: RLBot euler angles
(RLGym `quat_to_euler`, checked: facing +y gives yaw pi/2, right side down
gives positive roll), demo timer counting up, v4 pad timers (seconds since
pickup), its own has_flip rule, LSTM state reset per game, greedy actions.
Sanity: beats zero and random 6-0, but loses to every old pool bot (Nexto
2-38, Necto 1-19, Immortal 3-17, Element 4-15-1 over 20-40 games, symmetric
by side). Feeding pad cooldowns instead of v4 pad timers changed nothing
(6-34 vs Element). Seer is a 2022 bot, older than Necto, so this is probably
its real strength, but a shim mismatch can't be fully ruled out. Either way
it is too weak to be a useful benchmark (FR6-final 400-0).
Figure: `docs/experiments/figures/botpack5_bench.png`
(`make_figures_botpack5.py`; data `docs/experiments/data/botpack5_bench.jsonl`).

### Takeaways
- Kira, Dice and Ripple are near coin flips: they separate checkpoints far
  better than the old pool.
- GalactusV2 (201B steps) beats both our best checkpoints about 5 to 1. It is
  the first bot in any of our pools that we clearly lose to, and the obvious
  target for the next benchmark and for a fixed training opponent (it would
  need a Rust port of GalactusOBS + ball prediction to train against).
- FR6-final and FR4-final are within noise of each other on this pool.

## Round 9: FR7c (Discord recipe + reset reward audit) and TV2 (2v2)

### Why
FR7/FR7b held ~FR4 strength but resets stayed rare in normal play (FR7b:
first normal-play use at 3401.6M, while the 200-game h2h vs FR4 slid to 42%).
The Nov 1 Discord read (RLGym server) gave a common recipe: air dribbles
first (touch height + aerial distance), ~20% reset setters with a very high
reset reward ramped down once resets show up, lower entropy (Chronos: double
resets back within ~50M steps), a farming alarm at ~0.1% of steps, and,
first, check the reset reward for bugs (Galactus V2: after fixing a reset
reward bug, resets grew exponentially within 100M steps).

### Reset reward audit (2026-11-01)
Checked against RocketSim 0.3.3 source (`car/base.rs`) and the tick tracker:
* Detection is right: RocketSim re-arms `has_flipped`/`has_double_jumped`
  only when >= 3 wheels have contact (`is_on_ground`), ball contact
  included; `resets.rs` requires a re-armed flag, wheels on the ball and no
  other wheel contact, car > 150 uu and ball > 250 uu, so ground jumps, floor
  and wall landings never fire (unit + RocketSim tests). One verdict per
  re-arm, so no double counting while the wheels stay on the ball. Tracker
  car order = `GameState` car order (both `0..num_cars`), also in 2v2.
  rlgym_rs runs `SharedInfo::update` (closes the tick tracker's step) before
  rewards, so the reward sees the same step's resets.
* After a reset the flip never expires (RocketSim keeps
  `air_time_since_jump` at 0 while `has_jumped` is false), as in the game.
* The obtain part is paid in normal play too (0.1 x 600 x 2 in
  kickoff/random/replay), not only drills.
* **Bug 1 (fixed):** `flip_reset_use` waited for a touch in a step AFTER
  the dodge step. A dodge that hits the ball inside the same 8-tick step,
  the usual way a reset is spent at contact range, was never paid as a use
  and never counted in `rates` (`uses` reuses this reward). Now paid on the
  dodge step. Test `dodge_and_touch_in_the_same_step_counts_as_a_use`.
* **Bug 2 (fixed):** a second reset while the first was still "usable"
  reset the shot/goal-paid flags, so tapping the ball again with the wheels
  re-paid the same shot (1.5) and goal (3.0) bonus (the ICBM quick-multiple-
  reset farm). Flags now carry over from any reset inside its 3 s follow
  window. Test `a_second_reset_does_not_repay_the_same_shot`.
* Note: the shot/goal bonus pays within 3 s of a reset whether or not the
  reset was used (by design since FR7: "reset that leads to a shot").
* Scale: in FR7b, flip_reset_use paid on 6e-6 of car-steps
  (|reward| 0.0005/step) against reset_align 0.19 and the air terms ~0.7, so
  the event reward is a tiny share of the signal; the 20% setters and x3
  drill scale target that.

### FR7c changes (`fr7c.toml`, `train_fr7c.toml`, `fr7c_launch.sh`)
| | FR7 / FR7b | FR7c |
|---|---|---|
| start | FR6-final / FR7 2891.6M | best 1000-g h2h vs FR4: FR7 3491.6M (52.5%) unless FR7b final is higher |
| flip_reset_use | 600; use 0.4, shot 1.5, goal 3.0 | same weights, audit fixes in code |
| reset scale, normal play (kickoff/random/replay) | x2 | x2 |
| reset scale, drills (reset_curriculum, air_reset, air_near_ball) | x0.5 (air_near_ball x1) | x3.0 -> x1.0 (from 100M: >= 2 normal-play uses or >= 5 resets in a chunk; else at 300M) -> x0.5 (600M) |
| air_touch_height | 0 | 8 (min ball 300, decay 0.7, wall/ceiling margin 300 uu, cap 2.0 per car per episode; 0 in reset_curriculum) |
| airdribble / airdribble_seq / aerial_distance | 50 / 50 / 38 (goalward) | unchanged |
| setters | kickoff 38, random 13+13, replay 18, wall_air_dribble 6, air_near_ball 4, reset_curriculum L1 3 + L2 3, air_reset 2 (practice 8%) | kickoff 34, random 12+12, replay 18, wall_air_dribble 4, air_near_ball 4, reset_curriculum L1 6 + L2 6, air_reset 4 (practice 20%) |
| entropy | 0.015 | 0.012 |
| farming alarm | none | flip_reset_use nonzero on > 0.1% of car-steps in a chunk: FARM_ALARM, drills x0.5, normal x1.0 |
| guard | follow-up pick needs >= 48% | plus: 2 chunks < 45% -> roll back to the best >= 48% chunk, halve drills |
| KL anchor | BC refresh, KL 5 to FR4-final | same |
Follow-ups FR7d, FR7e run the same config from the best chunk.
Push rule as FR7 (>= 48% vs FR4 over 1000 games and normal-play uses or a
goal after a reset), name `fr7c_<N>M.bpk`.

### TV2: 2v2 (`tv2.toml`, `train_tv2.toml`, `tv2_launch.sh`)
* Team mode via `INDOCOCO_TEAM_SIZE=2` (README "Team mode"), obs 132.
* Seed: FR7 3491.6M, input layer widened (`tools/team/widen_1v1.py`), new
  critic with 20M critic-only steps.
* Rewards: FR7c rewards with flip_reset_use 300 (half) and x1.0 everywhere
  (Chronos: a low reset weight kept half the resets and made team play much
  stronger).
* Setters: kickoff 55, random 15+15, air_near_ball 5, reset_curriculum L1 5,
  air_reset 5. Self-play with past versions (20%); no 1v1 fixed opponents.
* Eval: `indococo-train h2h` 200 games per chunk vs the seed and the previous
  chunk, with resets/uses per side; 1000 games at the end. No 2v2 Nexto/Necto
  pool yet (`tools/pool_eval` is a 1v1 harness).
* Shares the L4 with FR7c (see below).

### Same box or queued? (measured 2026-11-01 ~8:30 PM ET)
FR7b alone: median 64.8k steps/s (24 threads). With a 2v2 run beside it on
8 threads: FR7b 43.2k, 2v2 34.3k (critic warm-up phase), together 77.5k
(+20% total), GPU 100%, 10.7 GB of 23 GB. Both run: FR7 runs ~1/3 slower,
but the box does more total work and 2v2 starts now instead of in ~7 h.

### TV2 stopped early (2026-11-01 9:10 PM ET)
Paused on the user's request: no 2v2 until 1v1 shows good normal-play flip
resets AND a 1v1 checkpoint beats the current best (FR7 3491.6M, 52.5% vs
FR4-final over 1000 games). TV2 ran 8:43-9:10 PM ET and reached 70.6M steps of
its first 50M PPO chunk (after 21.5M critic-only warm-up); it was stopped 0.9M
steps before the first save at 71.5M, so the only kept checkpoint is the seed
`tv2_init/1793583625` (21.5M, critic warmed). No 2v2 evals exist. The code,
configs and run dir (`exp_TV2`) are kept; `~/ippo_runs/TV2_NO_FOLLOWUP` blocks
the TV2b/TV2c chain. FR7b went back to ~64-68k steps/s alone (24 threads).

### FR7c results (3491.6M -> 4491.6M, finals 4:28 AM ET Nov 2)
Trained 10:51 PM ET Nov 1 -> 4:08 AM ET Nov 2 from FR7 3491.6M. No FARM ALARM, no
48% GUARD; drill ramp on the step schedule (x1 at 3851.6M, x0.5 at 4151.6M).
Final 4491.6M (`exp_FR7c/checkpoints/1793610395`): 45.6% vs FR4-final, 49.2% vs
FR6-final (1000 g, seed 424242), pool 85.4 (Nexto 83.2), botpack5 Ripple 49.2 /
Kira 53.0 / Dice 46.2 / Chronos 63.2 / GalactusV2 16.2. rates_fr7 300k: 3 resets /
0 uses / 1 goal after a reset (replay episode, no use); rates_fr3 300k: 6 / 1 / 0
(FR6: 9 / 4 / 0). Curriculum greedy L0 30.3%, L1 22.4%, L2 11.0%. Mid checks: 48
resets, 19 uses (all drill setters, 0 normal-play), 0 goals; h2h vs FR4 (200 g)
42-58%. Not pushed (below 48% vs FR4; no qualifying mid chunk). FR7d started 4:28 AM
ET from the 3901.6M chunk (58% in 200 g). REPORT.md §11.6, `docs/experiments/data/fr7c_mid.csv`.

### FR7d results (3901.6M -> 4901.6M, finals 10:05 AM ET Nov 2)
Trained 4:28 AM -> 9:46 AM ET Nov 2 from FR7c 3901.6M, FR7c config (drill x3 -> x1 at
4261.6M -> x0.5 at 4561.6M). No FARM ALARM, no 48% GUARD.
Final 4901.6M (`exp_FR7d/checkpoints/1793630629`): 49.7% vs FR4-final, 52.4% vs
FR6-final (1000 g, seed 424242), pool 86.4 (Nexto 87.2), botpack5 Ripple 52.2 /
Kira 58.8 / Dice 46.8 / Chronos 66.2 / GalactusV2 16.2. rates_fr7 300k: 0 / 0 / 0;
rates_fr3 300k: 5 / 1 / 0 (curriculum; FR6: 9 / 4 / 0). Curriculum greedy L0 27.0%,
L1 27.8%, L2 11.8%. Mid checks: 41 resets, 6 uses (all reset_curriculum, 0
normal-play), 0 goals; h2h vs FR4 (200 g) 45.5-58%. Not pushed (no normal-play uses).
Best model still FR7 3491.6M. FR7e (last of the chain) started 10:05 AM ET from the
4211.6M chunk (58% in 200 g). REPORT.md §11.7, `docs/experiments/data/fr7d_mid.csv`.

### FR7e results (4211.6M -> 5211.6M, finals 3:42 PM ET Nov 2)
Trained 10:05 AM -> 3:22 PM ET Nov 2 from FR7d 4211.6M, FR7c config (drill x3 -> x1 at
4521.6M -> x0.5 at 4821.6M). No FARM ALARM, no 48% GUARD.
Final 5211.6M (`exp_FR7e/checkpoints/1793650831`): 49.8% vs FR4-final, 49.4% vs
FR6-final, 49.3% vs FR7 3491.6M (1000 g, seed 424242), pool 86.2 (Nexto 85.2),
botpack5 Ripple 57.0 / Kira 53.2 / Dice 48.5 / Chronos 66.0 / GalactusV2 15.8.
rates_fr7 300k: 4 / 1 / 0 (use from curriculum); rates_fr3 300k: 9 / 2 / 0 (curriculum;
FR6: 9 / 4 / 0). Curriculum greedy L0 33.3%, L1 26.7%, L2 10.5%. Mid checks: 42 resets,
14 uses (all reset_curriculum, 0 normal-play), 0 goals; h2h vs FR4 (200 g) 42.5-54.5%.
Not pushed (no normal-play uses). Best model still FR7 3491.6M. End of the FR7c-config
chain; FR8 (obs change) started 3:43 PM ET via the hand-off watcher.
REPORT.md §11.7b, `docs/experiments/data/fr7e_mid.csv`.

## FR8: previous action + car-frame ball obs (planned 2026-11-02)

### Why
FR7c and FR7d made 0 reset uses in normal play over 40 checks. The policy has no
memory and its obs has no previous action: on a decision it cannot tell "I just
regained the flip off the ball and am still holding jump" from other aerial states,
and the ball-to-car geometry it needs for the follow-up dodge must be rebuilt from
world coordinates by the MLP. Lucy-SKG (Necto's architecture) appends the last 5
actions to the query for the same reason. Attention itself was not the
bottleneck for a fixed 1v1 entity set (REPORT §11.8).

### Change (obs only; everything else = FR7c config)
- Obs 92 -> 106: 8 held controls (previous action) + ball position / velocity
  relative to the own car in the car frame (/ 4096, / 2300). Compact controls
  instead of a 90-way one-hot: the lookup table maps every action to its
  controls, so the 8 floats carry the same information in 8 inputs instead of
  90, they are what RLBot reports (`last_input`), and they match RLGym's own
  previous-action encoding.
- Warm start: FR7 3491.6M with actor and critic first layers widened by zero
  columns (`indococo-train widen`), so the FR8 start plays exactly as FR7:
  max |logit diff| 0.0 and max |value diff| 0.0 on 1,024 env obs (Rust), and
  0.0 on 6,016 recorded obs through the Python poolkit path. Seeded dir
  `fr8_init/1793565816` (FR7 3491.6M's own past timestamp name).
- Rewards `fr7c.toml` (drill ramp x3 -> x1 -> x0.5, normal x2, touch-height),
  `train_fr7c.toml` (entropy 0.012, 20% reset practice, critic warm-up 10M), farm
  alarm, 45%/48% guard, BC refresh + KL 5 to FR4-final every 50M chunk. BC data
  holds base obs: extended with the exact car-frame terms and a zero previous
  action (not recorded); the FR4 teacher sees its own 92 floats.
- 1.0B steps (3491.6M -> 4491.6M). Finals: 1000-g h2h vs FR4-final and vs FR7
  3491.6M (seed 424242), pool400, pool_botpack5 (400), rates_fr3 / rates_fr7 300k, curr.
  Then one follow-up FR8b from the best chunk.

### Parity and smoke (2026-11-02, ~2:50 PM ET)
- `cargo test --test obs_ext`: 8,000 car-steps, prev action == taken action's
  controls on every step, car-frame terms vs direct RocketSim max rel err 2.4e-7,
  base obs unchanged, RLBot view identical; episode starts have zero prev action.
- `obs_ext_parity.py`: 6,016 recorded rows, Python vs Rust max rel err 0.0.
- Smoke `exp_FR8smoke` (4 threads, 32 games, 2M steps, scaled-down evals; FR7e
  untouched): two chunks with PPO, BC refresh (student 106 / teacher 92), rates,
  h2h, then the full finals chain (h2h FR4 / FR7, pool, botpack5, rates, curr)
  all ran; DONE in ~6 min.
- RLBot: Linux and Windows (`x86_64-pc-windows-gnu`) binaries rebuilt; the bot
  reports `actor input 92, extended obs false` for the shipped weights and
  `actor input 106, extended obs true` for an FR8 actor.

### Launch
Auto: `fr8_handoff.sh` (tmux `ippo_handoff`) starts FR8 in tmux `ippo_FR8` when
`fr7e_final/DONE` appears (or FR7e's driver is gone for 10 min); if FR8 is not
ready or fails within 20 min it starts FR7f (FR7c config from FR7e's final).

### FR8 results (3491.6M -> 4491.6M, finals 10:29 PM ET Nov 2)
Trained 3:43 PM -> 10:00 PM ET Nov 2 (disk-full crash 5:38 PM ET, resumed 6:19 PM ET
from 3801.6M). Drill x3 -> x1 at 3851.6M -> x0.5 at 4151.6M. No FARM ALARM, no 48% GUARD.
Final 4491.6M (`exp_FR8/checkpoints/1793674697`): 51.85% vs FR4-final, 53.3% vs FR7
3491.6M (1000 g, seed 424242), pool 87.0 (Nexto 88.5), botpack5 Ripple 56.0 / Kira 60.2 /
Dice 51.0 / Chronos 67.0 / GalactusV2 14.8 / Seer 99.0.
rates_fr7 300k: 3 / 0 / 0; rates_fr3 300k: 6 / 1 / 0 (curriculum; FR6: 9 / 4 / 0).
Curriculum greedy L0 30.2%, L1 25.6%, L2 10.3%. Mid checks: 29 resets, 6 uses (all
reset_curriculum, 0 normal-play), 1 goal after a reset (reset_curriculum, no use);
h2h vs FR4 (200 g) 43.5-56%. New best by strength (beats FR7 3491.6M 53.3%, pool 87.0),
but not pushed (no normal-play uses). 2v2 stays paused (reset gate not met).
FR8b started 10:29 PM ET from the 4001.6M chunk (56% in 200 g).
REPORT.md §11.8b, `docs/experiments/data/fr8_mid.csv`.

### FR8b results (4001.6M -> 5001.6M, finals 4:17 AM ET Nov 3)
Trained 10:29 PM ET Nov 2 -> 3:49 AM ET Nov 3 from FR8 4001.6M, FR8 config. Drill x3 ->
x1 at 4361.6M -> x0.5 at 4661.6M. No FARM ALARM, no 48% GUARD.
Final 5001.6M (`exp_FR8b/checkpoints/1793695617`): 50.7% vs FR4-final, 51.7% vs FR7
3491.6M, 49.7% vs FR8-final (1000 g, seed 424242), pool 85.7 (Nexto 85.5), botpack5
Ripple 55.0 / Kira 56.2 / Dice 45.0 / Chronos 61.8 / GalactusV2 18.5 / Seer 99.2.
rates_fr7 300k: 4 / 1 / 0; rates_fr3 300k: 7 / 2 / 0 (all uses reset_curriculum).
Curriculum greedy L0 29.5%, L1 25.3%, L2 8.3%. Mid checks: 33 resets, 6 uses (all
reset_curriculum, 0 normal-play), 0 goals after a reset; h2h vs FR4 (200 g) 39-56.5%.
Not pushed; FR8-final stays best. FR8c started 4:17 AM ET Nov 3 from FR8-final
(4491.6M -> 5491.6M), then FR8d. REPORT.md §11.8c, `docs/experiments/data/fr8b_mid.csv`.

## FR9: a changed recipe for normal-play flip resets (designed 2026-11-03)

### Diagnosis
Five runs on the FR7c recipe (FR7c, FR7d, FR7e, FR8, FR8b; 5.0B steps, the
per-chunk 150k-step rates in `exp_<run>/logs/mid.jsonl`):

| setters | episodes | resets | uses | goals after a reset |
|---|---|---|---|---|
| normal play (kickoff + random + replay) | 52,752 | 63 | **0** | 0 |
| reset_curriculum drills | 6,704 | 117 | 51 | 1 |
| air_reset drills | 6,805 | 13 | 0 | 0 |

* **Reaching the states is not the bottleneck.** FR6-final self-play
  (`fr7_snap/train.f32`, 11,786 aerial triggers per 1M steps) has a car within
  400 uu below the ball with its wheels toward it (cos > 0.5) in ~21% of the
  triggers, i.e. ~2,400 reset-able approaches per 1M steps, against ~6 resets
  (63 resets in ~11M normal-play rates steps).
* **The policy does not go for the reset from its own states.** FR8-final
  rates (300k steps, `fr9_snap/rates_fr9.toml`) starting from those exact
  states (`reset_replay`, filtered below): 1 reset / 0 uses in 628 episodes,
  vs 2 / 0 in 623 plain `replay` episodes.
* **The drills teach a different situation.** Drill episodes start with the
  flip used and the ball parked on the wheels; 44% of their resets become a
  use. The normal-play resets (wheel taps, jump still unused) never do. The
  drills earned all 51 paid uses, and with the x3 drill ramp nearly all of the
  reset reward, so the value of "use a reset" was learned only in drill states.
* **The use reward is the sparsest part.** FR7 cut use_weight 1.0 -> 0.4 to
  pay outcomes (shot 1.5, goal 3.0). With 0 normal uses that outcome term has
  never been seen in normal play; flip_reset_use is nonzero on ~2e-5 of
  car-steps.

### Changes (`fr9.toml`, `train_fr9.toml`, `fr9_launch.sh`)
1. **`reset_replay` setter (16%)**, new `SetterKind::ResetReplay` (the replay
   setter, own label, so it never counts as normal play in rates/mid.jsonl).
   States: `indococo-train snapshots` from FR8-final self-play (4M steps,
   48,371 aerial triggers) plus the FR6 set, filtered by
   `tools/snap/filter_reset_spots.py` (car airborne above 300 uu, ball above
   it within 450 uu, wheels toward the ball cos > 0.4): 14,208 + 3,492 =
   17,700 states in `~/ippo_runs/fr9_snap/near.f32`. These are the bot's own
   approaches (0-15 steps before the trigger), the bridge between drills and
   real games, and they start mid air-dribble as often as not.
2. **Pay the use again:** use_weight 0.4 -> 1.0 (shot 1.5, goal 3.0 kept).
   New `dodge_aim` 0.1 (`flip_reset_use.rs`, default 0 so older configs are
   unchanged): paid once when the car dodges after a reset with its nose at a
   ball within 500 uu (cos > 0.5), the first half of a use.
3. **Normal play x4** (was x2), reset_replay x3 (`min(3, 0.75 x normal)`),
   **synthetic drills x0.5 flat** (no x3 -> x1 ramp).
4. **Mix:** kickoff .30, random .10 + .10, replay .14, reset_replay .16,
   wall_air_dribble .06 (was .04), drills .14 (was .20: air_near_ball .03,
   L1 .04, L2 .04, air_reset .03).
5. Kept: 106 obs, entropy 0.012, BC refresh + KL 5 to FR4-final per chunk,
   FARM_ALARM (> 0.1% of car-steps paid -> drills x0.5, normal x1, near x0.75),
   48% guard (2 chunks < 45% vs FR4 -> roll back to the best >= 48% chunk).
   Considered and not taken: a dense under-ball reward in normal play
   (reset_align 400, potential-based, already does this and hovering is
   farmable); scaling the drills to 0 (they still hold the only use skill).
6. Start: FR8-final 4491.6M (`exp_FR8/checkpoints/1793674697`), 1.0B steps,
   then FR9b from the best chunk (FOLLOWUPS=1). Notify/push rule as FR7c, name
   `fr9_<N>M.bpk`.

### Smoke (2026-11-03, 5:23-5:28 AM ET, beside FR8c)
`RUN=FR9smoke`, 4 threads, 64 games, 2 chunks of 1M: trains, BC refresh,
rates, h2h and finals all run (EXIT 0). Live config rendered as intended
(normal x4, reset_replay x3, drills x0.5, use_weight 1.0, dodge_aim 0.1);
measured setter share reset_replay 15.4%, replay 13.0%; h2h vs FR4 0.55 (20 g)
after 2M steps. Lib tests 51/51 (new `dodge_aim` test). Smoke dir deleted.

### Hand-off
`experiments/fr9_handoff.sh` (tmux `ippo_handoff3`, log
`~/ippo_runs/fr9_handoff.log`). `~/ippo_runs/FR8_NO_FOLLOWUP` stops FR8c from
exec-ing FR8d; the watcher waits for `fr8c_final/DONE` (or the FR8c driver
gone 10 min) and starts FR9 in tmux `ippo_FR9`. Fallback: FR9 not ready, or
dead within 20 min -> FR8d from FR8c's final checkpoint (old behaviour).

### FR8c results (4491.6M -> 5491.6M, finals 10:11 AM ET Nov 3)
Trained 4:17 AM -> 9:43 AM ET Nov 3 from FR8-final 4491.6M, FR8 config. Drill x3 ->
x1 from 4801.6M -> x0.5 from 5101.6M. No FARM ALARM, no 48% GUARD.
Final 5491.6M (`exp_FR8c/checkpoints/1793716845`): 48.6% vs FR4-final, 51.3% vs FR7
3491.6M, 50.5% vs FR8-final (1000 g, seed 424242), pool 87.9 (Nexto 88.5, 1v1.pt 74.0),
botpack5 Ripple 47.5 / Kira 50.0 / Dice 52.5 / Chronos 64.5 / GalactusV2 19.0 / Seer 99.8.
rates_fr7 300k: 3 / 1 / 0; rates_fr3 300k: 3 / 2 / 0 (all reset_curriculum).
Curriculum greedy L0 24.4%, L1 22.7%, L2 9.6%. Mid checks: 30 resets, 3 uses (all
reset_curriculum, 0 normal-play), 0 goals after a reset; h2h vs FR4 (200 g) 43.5-57%.
Not pushed; FR8-final stays best. FR8d skipped: FR9 launched 10:11 AM ET Nov 3 by
the hand-off watcher. REPORT.md §11.8d, `docs/experiments/data/fr8c_mid.csv`.

### FR9 results (4491.6M -> 5491.6M, finals 3:58 PM ET Nov 3)
Trained 10:11 AM -> 3:30 PM ET Nov 3 from FR8-final 4491.6M, FR9 recipe (drills x0.5,
normal x4, reset_replay x3). No FARM ALARM, no 48% GUARD.
Final 5491.6M (`exp_FR9/checkpoints/1793737699`): 53.3% vs FR4-final, 54.1% vs FR7
3491.6M, 48.3% vs FR8-final (1000 g, seed 424242), pool 87.5 (Nexto 87.2, 1v1.pt 73.2),
botpack5 Ripple 49.5 / Kira 53.5 / Dice 53.0 / Chronos 64.5 / GalactusV2 16.2 / Seer 100.0.
rates_fr7 300k: 0 / 0 / 0; rates_fr3 300k: 3 / 0 / 0 (reset_curriculum).
Curriculum greedy L0 28.5%, L1 25.2%, L2 9.0%. Mid checks: 29 resets, 7 uses (all
reset_curriculum, 0 normal-play), 0 goals after a reset; h2h vs FR4 (200 g) 44-58%.
Not pushed; FR8-final stays best (FR9-final loses to it 48.3% head to head).
FR9b running from the FR9 5101.6M chunk (auto follow-up). REPORT.md §11.8e,
`docs/experiments/data/fr9_mid.csv`.

### FR9b results (5101.6M -> 6101.6M, finals 9:45 PM ET Nov 3)
Trained 3:58 -> 9:17 PM ET Nov 3 from the FR9 5101.6M chunk, FR9 recipe. No FARM ALARM,
no 48% GUARD.
Final 6101.6M (`exp_FR9b/checkpoints/1793758509`): 50.7% vs FR4-final, 53.7% vs FR7
3491.6M, 50.4% vs FR8-final (1000 g, seed 424242), pool 86.8 (Nexto 86.5, 1v1.pt 72.0),
botpack5 Ripple 51.8 / Kira 54.5 / Dice 48.0 / Chronos 64.5 / GalactusV2 15.5 / Seer 99.8.
rates_fr7 300k: 5 / 1 / 0 (use in reset_curriculum; random 1 and replay 1 reset, no use);
rates_fr3 300k: 5 / 1 / 0. Curriculum greedy L0 30.5%, L1 23.9%, L2 9.4%.
Mid checks: 28 resets, 8 uses (all reset_curriculum, 0 normal-play), 1 goal after a reset
(replay setter, last check at 6101.6M, no use counted); h2h vs FR4 (200 g) 45.5-58.5%.
Not pushed; FR8-final stays best (FR9b-final ties it 50.4%). FR9c running from the FR9b
final (6101.6M -> ~7101.6M, FOLLOWUPS=3 so FR9d follows). REPORT.md §11.8f,
`docs/experiments/data/fr9b_mid.csv`.

## ST: strength-only 1v1 chain (started 2026-11-03 10:26 PM ET)

Goal change (user, Nov 3 10:23 PM ET): drop flip resets, make the 1v1 bot
measurably stronger than FR8-final 4491.6M (51.85% vs FR4, 53.3% vs FR7
3491.6M, pool 87.0). FR9c (reset recipe, 6101.6M -> ) was stopped at
10:26 PM ET after one checkpoint (exp_FR9c/checkpoints/1793762362, kept);
FR9_NO_FOLLOWUP set so FR9d never starts.

Evidence from FR7c-FR9b (7 runs, ~7B steps): every run ended within noise of
the previous best (FR8c 50.5%, FR9 48.3%, FR9b 50.4% vs FR8-final), all with
the same constraints: reset terms + drills taking 20-36% of episodes, and a
BC refresh + KL 5 to FR4-final after every 50M chunk that pulls the policy
back toward FR4. FR9 beat the older models (53.3% vs FR4, 54.1% vs FR7) but
not FR8, i.e. the anchor and the reset budget cap progress, not the steps.

Changes for every ST run (experiments/st.toml, train_st.toml, st_launch.sh):
* rewards = aud.toml: no flip_reset_use, reset_align, air_touch_height, dodge_aim.
* setters 100% normal play: kickoff 45%, random 15% + 15%, replay 25%
  (no reset_replay, reset_curriculum, air_reset, air_near_ball, wall_air_dribble).
* no BC refresh / KL anchor to FR4.
* league: fixed opponents FR4-final, FR7 3491.6M, FR8-final (x2), FR9-final,
  FR9b-final, 1v1.pt (x0.5) + past versions; opponent chance 0.25 -> 0.35.
* mid eval per 50M chunk: 200 g vs BEST (FR8-final) and vs FR4 (seed 424242);
  guard: 2 chunks < 45% vs FR4 -> roll back to the best chunk.
* finals use the best chunk (by vs BEST, >= 48% vs FR4): 1000 g vs BEST and FR4,
  pool400, pool_botpack5, then st_promote.py -> PROMOTE.json.

Promotion: >= 52% decisive in 1000 g vs the current best (seed 424242) AND
vs FR4 >= best's - 1 pt AND pool400 mean >= best's - 1 AND bp5 mean >= best's - 1.
Promoted -> export checkpoints_to_test/<run>_<N>M.bpk on indococo-ppo.

Queue (~/ippo_runs/ST_QUEUE, each from the previous run's best chunk, 1.0B steps):
1. ST1: the changes above, FR9 PPO settings (gamma 0.995, 100k/iter, mb 50k,
   lr 5e-5 cosine after 600M, entropy 0.012). Tests the anchor/reset-budget hypothesis.
2. ST2: gamma 0.997 + 2x batch (200k/iter, mb 100k): longer horizon, less gradient noise.
3. ST3: entropy 0.008, lr 4e-5 cosine from the start to 0.25x over 800M (sharpen).
Empty queue -> the last variant repeats as <RUN>r. Bigger nets / attention left for
later (3-4x SPS cost, no 1v1 evidence).

### ST1 results (finals 2026-11-04 4:20 AM ET)
Best chunk 5051.6M (exp_ST1/checkpoints/1793773641): 62.2% vs FR8-final and 61.6% vs FR4
(1000 g, seed 424242), pool400 86.62 (FR8 86.95; Nexto 85.8 vs 88.5), botpack5 56.25
(FR8 58.0; Ripple 48.8 vs 56.0, Kira 51.0 vs 60.2). Mid checks vs FR8-final 48-71% (200 g),
59.5-71% from 4901.6M on. NOT promoted (bp5 -1.75 > 1.0 tolerance); FR8-final stays best,
no bpk pushed. Big h2h gain with a small outside-bot loss suggests league overfitting; a
later variant should add outside bots (Nexto etc.) or more past-version play to the league.
ST2 running from ST1 5051.6M (-> 6051.6M), ST3 queued. REPORT.md 11.8g, data/st1_mid.csv.

### ST2 results (finals 2026-11-04 10:07 AM ET) -- PROMOTED, NEW BEST
Best chunk 5511.6M (exp_ST2/checkpoints/1793792743): 68.2% vs FR8-final and 64.4% vs FR4
(1000 g, seed 424242), pool400 89.12 (FR8 86.95; Nexto 91.25 vs 88.5), botpack5 61.58
(FR8 58.0; Ripple 58.75, Kira 61.5, Galactus 22.25). Mid checks vs FR8-final 58-74.5% (200 g).
Promoted: shipped as checkpoints_to_test/st2_5512M.bpk; later runs are measured vs ST2.
Longer horizon + bigger batch fixed ST1's outside-bot loss. REPORT.md 11.8h, data/st2_mid.csv.
ST3 running from ST2 5511.6M (-> 6511.6M). Queued: ST4 = ST2 recipe with gamma 0.998,
300k/iter, mb 100k (experiments/st_ST4.env), from ST3's best chunk.

### Galactus tracking (added 2026-11-04 12:20 PM ET, user request)

Galactus (SoldierDoge/GalactusV2, botpack5) is the one outside bot we have not
beaten (ST2: 22.25% over 400 g). It is now its own eval: 200 g per 50M chunk
(`galactus_200` in mid.jsonl; 100 g take ~23 s on 16 procs) and 1000 g in finals
(`galactus1000.jsonl`, seed 424242), shown in PROMOTE.json as `galactus` /
`best_galactus`. It only blocks promotion on a drop of more than 4 pts vs the
best (~2 SE of the difference at 1000 g). Applies from ST4 via st_launch.sh; ST3
(already running the old script) gets the same evals from galactus_sidecar.sh.
Galactus in the training league is not feasible as-is: league opponents are
indococo .bpk policies run inside the Rust trainer, while Galactus is a
GigaLearn-style net with its own obs (GalactusOBS, ball prediction) run by the
Python poolkit adapter; it would need a Rust port of its obs + net.

### Galactus in the league (Rust port, 2026-11-04 2:30 PM ET, user request)

User: "Port over galactuses betwork to rust for training." Galactus is now a
frozen training opponent inside the Rust trainer (`src/galactus.rs`, framework
`ExternalPolicy` in indococo-ppo `22c3575`; README "Galactus as a league
opponent"). Source checked: `~/eval_bots/src/GalactusV2` (SoldierDoge, GGLBot
`bob` branch, checkpoint 201.35B); its README matches the port (258 obs, 90
actions, tick skip 8, action delay 7, 2 shared + 4 policy layers of 1024,
LayerNorm + LeakyReLU). No license file upstream: weights are not committed,
private training use only. The C++ `GalactusOBS` refreshes its ball prediction
every 32 ticks in training; the port (like the Python adapter and RLBot
deployment) predicts fresh at every decision.

**Parity** (2433 Galactus decisions from 40 Rust games vs ST2-final, each
state replayed through `poolkit.botpack5.Galactus`, `tools/galactus/parity.py`):

| Check | Result |
|---|---|
| obs without ball prediction (228 floats) | max abs diff 4.8e-7 (float rounding) |
| network, same obs (Burn vs torch) | logits max diff 1.5e-4; argmax identical on 100% |
| action masks | identical on 100% |
| end to end (own obs incl. own ball prediction) | argmax identical on 99.3% |
| ball prediction (Rust RocketSim vs Python RocketSim) | median 4e-4, p99 0.09 (normalized; grows with horizon: diverging bounces) |

The 0.7% end-to-end disagreement is entirely the ball prediction: the Rust
RocketSim port and the C++ RocketSim behind the Python adapter drift apart
after bounces on the 1.5-2 s samples.

**Win-rate check** (`indococo-train galactus-h2h`, first goal wins, kickoff
starts, both sides, no spawn jitter; Python eval has a 60 uu / 4 deg jitter):

| Candidate | vs Rust Galactus (400 g) | vs Python Galactus |
|---|---|---|
| ST2-final 5511.6M | 16.25% (65-335) | 20.8% (1000 g) |
| FR8-final 4491.6M | 15.5% (62-338) | n/a |

Close to the eval adapter (difference ~1.2 combined SE); the port plays
Galactus at full strength.

**Throughput** (smoke, 8 threads, 1 pool, 128 games, 100k steps/iter, 4 iters
each, run beside ST3 on the same GPU; learner steps collected per second):

| Iteration type | collected steps/s |
|---|---|
| pure self-play | ~102k |
| fixed .bpk opponent (ST2) | ~14.5k |
| Galactus | ~13.2k |

A Galactus iteration costs ~9% more than a fixed-opponent iteration (ball
prediction: 240 ball-only ticks per Galactus decision, plus the 5.5M-param net).
In ST4 Galactus gets weight 2.5 of 13.0 (~19% of opponent iterations, ~7% of
all at chance 0.35), so the expected overall cost is under 1%. (Side note:
opponent iterations in general collect far fewer learner steps per second
than self-play here; that was already the case for the fixed league.)

**ST4 (queued) now:** ST2 recipe pushed further (gamma 0.998, 300k batch, 100k
minibatch, LR 5e-5, entropy 0.012) plus Galactus at weight 2.5 and, new in the
pool, ST1-final (`exp_ST1/checkpoints/1793773641`, weight 1.0) and ST2-final
(`exp_ST2/checkpoints/1793792743`, weight 2.0); the pool had been frozen at
ST1's start. Rewards unchanged (`st.toml`; the base E8B2 flip_reset term stays
at 70, per the user). Trainer binary `code_fr9/bin/indococo-train-gal` (same
code plus external opponents); `st_ST4.env` sets `B0` and `GAL_WEIGHT`.
Dry run of the generated ST4 config: all 8 .bpk opponents and Galactus load,
iterations run.

### Opponent-iteration slowdown: diagnosis (2026-11-04 3:00 PM ET)

The "~7x" gap between pure self-play and frozen-opponent iterations in the
Galactus smoke (8 threads, 128 games, run beside ST3) is mostly a test artifact.
It is not a cost of real training.

**Production numbers (ST3, last 1500 iterations, 200k steps per iteration, opponent chance 0.35):**

| | slow iterations (opponent) | fast iterations (self-play) |
|---|---|---|
| collection (s) | 2.51 | 1.15 |
| env step (s) | 1.48 | 0.71 |
| inference (s) | 0.94 | 0.38 |
| PPO update (s) | 2.12 | 2.07 |

Opponent iterations take about 2.2x as long to collect. Almost all of that is
inherent. Only the learner's team is recorded, so reaching the same 200k
learner steps takes twice as many game steps. Env time per game step is
unchanged (2.08x for 2x steps). Inference per game step is only 1.24x higher
(two half-size forward passes instead of one full one). Net effect on the whole
run: ST3 averages 58.8k steps/s overall vs 62.3k on the clearly self-play
iterations. Modeling it as 35% of iterations at +1.2 s on a ~3.2 s iteration
puts the cost at about 12% overall. About 10 points of that are the unavoidable
2x data cost; the inference overhead that could be fixed is about 2%.

**Why the smoke showed 7x:** per decision, an opponent step has about 4 GPU
sync points (two pageable H2D uploads that wait on each other's forward pass,
plus two readbacks) vs about 2 in self-play. Beside the running ST3 the GPU is
time-sliced between the two processes, so every extra sync costs about 1 ms
(submit time 4.3 ms per step vs 1.0 ms). `indococo-train bench-infer <ckpt>
<rows> <iters>` (new) shows the same pattern under contention: one full-batch
submit 0.49 ms vs two indexed submits 1.15 ms at 256 rows. On an unshared GPU
(the real run) the overhead is the 1.24x above.

**Decision:** no framework change deployed. The fixable part is ~2% of
throughput (one upload instead of two, plus resident index tensors), and it
would mean a new trainer binary mid-chain. If wanted later: upload the full
obs buffer once per decision and `select` rows on the GPU for both models.
Cutting the inherent 2x would require training on the opponent's half of the
data, which is off-policy and not done.

## 2026-11-04 4:10 PM ET: ST3 done and promoted; ST4 running; ST5 queued

ST3 (entropy 0.008, LR 4e-5 cosine to 0.25x, from ST2 5511.6M) finals on the best
chunk 5771.6M (`exp_ST3/checkpoints/1793809757`): 53.4% vs ST2, 69.1% vs FR4
(1000 g), pool400 91.17 (ST2 89.12), botpack5 61.5 (ST2 61.58), **Galactus 20.4%**
(1000 g; ST2 20.8%). Promoted; shipped as `checkpoints_to_test/st3_5772M.bpk`.
Mid-run Galactus (200 g per chunk) stayed flat at 16-29%, so sharpening alone does
not close the Galactus gap. REPORT.md 11.8i, data/st3_mid.csv.

ST4 (gamma 0.998, 300k/iter, mb 100k, LR 5e-5, entropy 0.012, Galactus league
weight 2.5) started 4:09 PM ET from ST3 5771.6M, measured against ST3.

Queued ST5 (`experiments/st_ST5.env`): ST4 with one change, Galactus league weight
6.0 (about 35% of opponent iterations, 12% of all, vs 19% / 7% in ST4). Starts from
ST4's best chunk. If ST4's Galactus trend is flat this tests whether more exposure
helps; if ST4 already climbs, it tests whether the trend scales.

## 2026-11-04 5:15 PM ET: ST5 redesigned for generalization (replaces "Galactus weight 6")
Goal clarified by the user: a policy that holds up against many opponent styles. Galactus is one benchmark, not the target, so ST5 no longer raises his league weight (6.0 would make him ~35% of opponent iterations and risk overfitting to one bot).

ST3 finals, weakest matchups (decisive win rate): Galactus 20.4% (1000 g), dice 56.3%, ripple 56.8%, kira 60.8%, chronos 74.3%, 1v1.pt 77.8%, ppo_430M 84.5%. Strong: Nexto 91.5%, Immortal 97%, Necto 98%, Element 98%, Seer 99.8%.
The botpack bots (dice/ripple/kira/chronos) are Python and can't join the Rust league cheaply, so ST5 widens style coverage with our own frozen checkpoints.

ST5 (`experiments/st_ST5.env`): ST4 recipe with one change, a broader league. It adds 7 frozen checkpoints from different eras and styles at weight 1.0 each: X0 and ADB (early, ~880M), AUD, FR6, FR8c, FR9c, and ST3-final. That gives 15 fixed opponents plus past versions. Galactus stays at weight 2.5, which drops him from ~19% to ~12% of opponent iterations. The league fraction stays 0.35, and flip_reset stays 70.
Mechanism: `st_launch.sh` reads `EXTRA_OPPS="name:ckpt:weight ..."` from the variant env. It copies the checkpoints at run start and appends `[[opponents.fixed]]` entries. Same trainer binary (indococo-train-gal); old-obs (pre-ext) actors load like FR4 does.
Generalization panel: `st_promote.py` now adds `gen_panel` / `best_gen_panel` to PROMOTE.json (min, weakest, and mean over pool400 + bp5 + Galactus, 12 matchups). It's reported only; the gate is unchanged. ST3: min 20.4% (Galactus), mean 76.3%; ST2: min 20.8%, mean 75.2%.
Read-out: ST5 succeeds on generalization if the panel mean rises and the botpack minimums (dice/ripple/kira) go up without losing vs BEST/FR4/Nexto.

## ST6 (generalization): larger league fraction (OPPCH 0.50)
One change on top of ST5's broader league: raise `OPPCH` from 0.35 to 0.50 so half of iterations face the diverse fixed/external pool (Galactus 2.5 + ST5 EXTRA_OPPS + base FR/ST finals) instead of self-play. Same gamma/batch/LR/entropy and flip_reset 70. From ST5 best chunk. Targets robustness across styles without overweighting any single opponent.

### Finals trimmed (Nov 4, 2026, 11 PM ET)
Finals were not actually slow: ST1-ST4 finals took 26-30 min each (h2h BEST 1000 g ~5-7 min, h2h FR4 ~5-7 min, pool400 ~7 min, botpack5 ~8 min, Galactus 1000 g ~3.5 min). ST4: 02:52-03:22 UTC.
From ST6 on, finals = 500 g vs BEST + 500 g vs FR4 + pool400 + Galactus 500 g (galactus_final.jsonl); botpack5 dropped (opt-in FIN_BP5_ON=1). Expected ~15-17 min.
st_promote.py: bp5 gate removed (52% vs BEST, FR4 -0.01, pool -1.0, Galactus -0.04 unchanged); gen panel = pool400 + Galactus.
ST4 (best chunk 6032.3M): 51.0% vs ST3 (1000 g), 69.2% vs FR4, pool 90.33 (ST3 91.17), bp5 62.42, Galactus 27.6% (1000 g; ST3 20.4%). Not promoted (<52%). ST5 started from ST4 6032.3M chunk, BEST stays ST3.
ST5 was already running when this landed, so ST5 finals still use the old set; the change applies from ST6.

### Finals: botpack5 restored (Nov 4, 2026, ~11:55 PM ET)
User: "eval against the public bots too." From ST6 on, finals keep 500 g vs BEST/FR4 + pool400 + Galactus 500 g and restore botpack5 by default (`FIN_BP5_ON=1`; clear to skip); st_promote.py bp5 gate (>= BEST - 1.0) and gen_panel bp5 are back. ST5 (already running under the pre-a89ff17 script) still finishes with its launch-time finals set.

## ST7 (generalization): higher entropy under diverse league (ENT 0.016)
One change on top of ST6 (broader league + OPPCH 0.50): raise entropy from 0.012 to 0.016 so the policy explores more against the diverse fixed/external pool and is less likely to overfit self-play or any single style. Same Galactus 2.5, same EXTRA_OPPS, flip_reset 70, same gamma/batch/LR. From ST6 best chunk. Hypothesis: mid-run Galactus still sticky ~20–25% and vs-BEST noisy — more entropy under a half-league schedule should lift the weakest panel matchups without regressing FR4/pool.

## ST5 results (Nov 5, 2026, 4:31 AM ET): PROMOTED, new best ST5 6192.8M
Finals ckpt = best chunk 6192.8M (exp_ST5/checkpoints/1793851923). 57.4% vs ST3 (1000 g), 69.2% vs FR4 (ST3 69.1%), pool400 91.21 (ST3 91.17), bp5 63.46 (ST3 61.5), Galactus 23.4% (1000 g; ST3 20.4%). Gen panel min 23.4% (Galactus), mean 77.3% (ST3 20.4% / 76.3%).
Per-bot vs ST3: Ripple +8.5, Dice +6.0, Kira +0.25, Galactus(bp5) +2.5, 1v1.pt +2.5, Necto/Element/Immortal +0.5..1.0; Chronos −5.75, ppo_430M −2.5, Nexto −2.0.
Read-out: broader league helped the weakest public-bot matchups and Galactus without large regressions; watch Chronos/Nexto in ST6. Shipped checkpoints_to_test/st5_6193M.bpk. ST6 now runs from this chunk, measured vs ST5.

## ST6 results (Nov 5, 2026, 10:56 AM ET): PROMOTED, new best ST6 6954.5M
Finals ckpt = best chunk 6954.5M (exp_ST6/checkpoints/1793887366). 56.2% vs ST5 (500 g), 71.2% vs FR4 (ST5 69.2%), pool400 92.21 (ST5 91.21), bp5 63.42 (ST5 63.46), Galactus 23.8% (500 g; ST5 23.4%). Gen panel min 23.8% (Galactus), mean 77.6% (ST5 23.4% / 77.3%).
Per-bot vs ST5: Chronos +10.0, 1v1.pt +3.5, Nexto +3.25, Galactus(bp5) +2.25, Immortal +0.75; Kira −5.75, Ripple −4.25, Dice −2.0, ppo_430M −1.25.
Read-out: OPPCH 0.50 helped league-style opponents and Chronos but cost some Kira/Ripple/Dice. Shipped checkpoints_to_test/st6_6955M.bpk. ST7 runs from this chunk, measured vs ST6.

## ST8 (generalization): add recent frozen snapshots ST4/ST5/ST6 to the league
One change on top of ST7: three more frozen self-checkpoints (ST4-final 6032.3M, ST5-final 6192.8M, ST6-final 6954.5M) join EXTRA_OPPS at weight 1.0 each. Hypothesis: the newest generations play differently from the older eras already in the pool, and ST6 lost ground on Kira/Ripple/Dice-style play, so more distinct recent opponents should keep the policy from specializing against the old snapshots. Galactus stays 2.5, flip_reset 70, entropy as in ST7.

## ST7 results (Nov 5, 2026, ~5:26 PM ET): NOT promoted
Finals ckpt = best mid 7666.1M (exp_ST7/checkpoints/1793909607). 51.8% vs ST6 (500 g; under 52% bar), FR4 72.8%, pool400 92.12 (ST6 92.21), bp5 64.38 (ST6 63.42), Galactus 23.0% (ST6 23.8%). BEST stayed ST6. ST8 auto-launched from this chunk.

## ST8 results (Nov 5, 2026, 11:57 PM ET): PROMOTED, new best ST8 8666.3M
Finals ckpt = 8666.3M (exp_ST8/checkpoints/1793939483). 55.4% vs ST6 (500 g), 73.0% vs FR4 (ST6 71.2%), pool400 91.58 (ST6 92.21; within 1.0), bp5 64.21 (ST6 63.42), Galactus 25.2% (ST6 23.8%). Gen panel min 25.2% (Galactus), mean 77.87% (ST6 23.8% / 77.63%).
Per-bot vs ST6: Kira +6.5, Dice +2.5, 430M +2.5, Galactus +1.4, Seer +0.5, Immortal +0.25; 1v1.pt −4.5, Ripple −3.0, Chronos −1.25, Necto −0.75, Nexto −0.75, Element −0.5, Galactus-bp5 −0.5.
Read-out: adding recent ST eras helped FR4/botpack/Galactus enough to clear every gate despite a small pool dip. Shipped checkpoints_to_test/st8_8666M.bpk. ST9 runs from this chunk, measured vs ST8.

## ST9 (generalization): raise OPPCH 0.50 → 0.55
One change on top of ST8: more of each iteration faces the diverse fixed/external pool. Same ENT 0.016, Galactus 2.5, flip_reset 70. From ST8 best chunk.

## ST10 (generalization): add ST7_final to EXTRA_OPPS at w1.0
One change on top of ST9: fold the newest entropy-bumped style into the league. Same OPPCH 0.55 / ENT 0.016 / Galactus 2.5. From ST9 best chunk.

## ST11 (generalization): add ST8_final (new BEST) to EXTRA_OPPS at w1.0
One change on top of ST10: face the newly promoted best in-league. Same OPPCH 0.55 / ENT 0.016 / Galactus 2.5. From ST10 best chunk.

## ST9 results (Nov 6, 2026, ~6:38 AM ET): PROMOTED, new best ST9 9628.4M
Finals ckpt = best mid 9628.4M (exp_ST9/checkpoints/1793962509). 54.0% vs ST8 (500 g), 72.8% vs FR4 (ST8 73.0%), pool400 91.67 (ST8 91.58), bp5 63.21 (ST8 64.21; at −1.0 tol), Galactus 21.8% (ST8 25.2%; within −4 pts). Gen panel min 21.8% (Galactus), mean 77.5% (ST8 25.2% / 77.87%).
Per-bot vs ST8: Ripple +3.0, Necto +2.25, Element +0.5, Immortal +0.25, Nexto +0.25; Chronos −3.25, 1v1.pt −2.0, Galactus −3.4, Galactus-bp5 −4.5, 430M −0.75, Kira −0.75, Seer −0.5; Dice flat.
Read-out: OPPCH 0.55 cleared every gate vs ST8, with a clear Ripple gain and a Galactus regression that still stayed inside the 4-pt bar. Mid peak Galactus 34.5% at 8826.8M. Shipped checkpoints_to_test/st9_9628M.bpk. ST10 (ST9 + ST7_final + Megabyte@2.0 via indococo-train-mega) auto-started from this chunk; ST11 then ST12 queued.

## ST10 (generalization): add ST7_final + Megabyte@2.0
On top of ST9: fold ST7_final into EXTRA_OPPS at w1.0 and add Megabyte (SubparN0va/ByteBotpack; strong air-dribble-bump dodge) at weight 2.0 via `indococo-train-mega` (`MEGA_WEIGHT=2.0`). Galactus stays 2.5, flip_reset 70. From ST9 best chunk. Megabyte mid/final evals are report-only (not a promotion gate).

## ST10 results (Nov 6, 2026, ~1:31 PM ET): MANUAL PROMOTE, new best ST10 10628.6M
Finals ckpt = best mid 10628.6M (exp_ST10/checkpoints/1793988079). 54.6% vs ST9 (500 g), 71.2% vs FR4 (ST9 72.8%; −1.6 vs −1.0 tol → auto promote=false), pool400 92.29 (ST9 91.67), bp5 66.75 (ST9 63.21), Galactus 24.4% (ST9 21.8%), Megabyte 71.0% (report-only). Gen panel min 24.4% (Galactus), mean 79.43% (ST9 21.8% / 77.5%).
User override 1:36 PM ET: FR4 drop within ~2 pt noise; all other gates + gen panel improved. Shipped checkpoints_to_test/st10_10629M.bpk. BESTF=/home/ubuntu/ippo_runs/st10_final. ST11 mid/finals re-pointed to ST10; st_launch follow-up refreshes BESTF from latest promote=true when the current run does not promote.

## ST11 (generalization): add ST8_final to EXTRA_OPPS at w1.0
One change on top of ST10: face the previously promoted ST8 best in-league. Same Megabyte@2.0 / Galactus 2.5. From ST10 best chunk (training weights); measured vs ST10 after the manual override.

## ST12 (generalization): add ST9_final to EXTRA_OPPS at w1.0
One change on top of ST11: fold ST9_final into the league at w1.0. Same Megabyte@2.0 / Galactus 2.5 / OPPCH 0.55 / ENT 0.016. From ST11 best chunk. BEST for measurement is ST10 (manual) unless ST11 promotes. Hypothesis: after Galactus dipped on ST9 finals, keeping Megabyte diversity while facing recent strengths in-league should stabilize the panel without overweighting any single style.

## Demo-hunter opponent (for ST14+): fine-tune to teach demo dodging

### Motivation
Community experience: a bigger penalty for getting demoed doesn't teach dodging—training against opponents that actively hunt demos does. The demos_against metric (added Nov 7, 2026) now tracks how often agents get demoed, revealing that demo dodging needs specific opponent pressure to improve.

### Design (`config/demo_hunter.toml`)
A short fine-tune (100–200M steps) from ST11 (`checkpoints_to_test/st11_<N>M.bpk`) with heavily weighted demo rewards:
* **demo weight 250** (up from 50): incentivize hunting demos
* **aerial_attack_extra 5.0** (up from 1.9): reward supersonic aerial approaches
* **ground_attack_extra 3.5** (up from 1.5): reward ground demo chases
* Loosened gates: lower boost/angle/distance requirements for demo opportunities
* **Goals stay on** (goal 1200, goal_prob 40, vel_ball_to_goal 12): ensures it still plays real Rocket League, not pure kamikaze
* **Getting-demoed penalty stays**: victim_punishment 1.0 at weight 250

### Training commands
Build the trainer with a distinct binary name (to avoid replacing running ST13):
```bash
cd indococo_ppo_bot
cargo build --release --features torch,cuda --bin indococo-train
cp target/release/indococo-train target/release/indococo-train-hunt
```

Run the fine-tune from ST11 checkpoint:
```bash
# Copy ST11 checkpoint to the demo-hunter checkpoint dir
mkdir -p checkpoints_demo_hunter
cp -r checkpoints_to_test/st11_11090M_checkpoint/* checkpoints_demo_hunter/1/

# Train for 100-200M steps (monitor demos_per_min metric)
target/release/indococo-train-hunt train experiments/train_demo_hunter.toml

# Stop when demos_per_min plateaus or behavior becomes too extreme
# Check mid-run with: tail -f <metrics.jsonl> | grep "Events/Demos per min"
```

### Export and add to league
```bash
# Export the final checkpoint (adjust number)
target/release/indococo-train-hunt export checkpoints_demo_hunter/<final_N> \
    checkpoints_to_test/demo_hunter_<N>M.bpk

# Add to ST14's frozen opponent league via EXTRA_OPPS:
# In experiments/st_ST14.env:
EXTRA_OPPS="... demo_hunter:checkpoints_to_test/demo_hunter_<N>M.bpk:1.0"
```

### Metrics and monitoring
* **Events/Demos per min**: should rise significantly above ST11's ~0.4-0.5
* **Events/Demoed per min**: also tracked; hunter still gets demoed
* **h2h vs ST11**: expect to lose (demo-hunting trades game strength for teaching utility)
* **demos_against in ST14 training**: target metric to validate that ST14 learns to dodge

### Notes
* The demo-hunter is a **training tool**, not a competitive bot
* Its aggressive style makes it an effective sparring partner for learning evasion
* Do NOT replace the main bot's reward weights—those stay unchanged (demo 50, air_dribble_bump 40, flip_reset 70)
* The hunter's .bpk joins the frozen league; the main bot trains against it like any other opponent

## ST16 results (Nov 8, 2026, ~7:37 AM ET): PROMOTED, new best ST16 14786.0M
Finals ckpt = best mid 14786.0M (exp_ST16/checkpoints/1794133863; training reached 15024.5M). Recipe: ST15 + ST13_final@1.0 + HUNT@2.0, mega2, MEGA_WEIGHT 2.0, GAL_WEIGHT 3.0, OPPCH 0.50, ENT 0.016.
Panel vs ST15 BEST: 52.6% vs ST15 (263-237 / 500 g, pass ≥52), FR4 74.6% (373-127; ST15 75.6%, exactly at the −1.0 gate), pool400 92.04 (ST15 91.67), bp5 65.83 (ST15 65.12), Galactus 25.0% (125-375 / 500 g; ST15 26.6%, within −4), Megabyte 71.6% (358-142 / 500 g, fixed mega2, report-only; ST15 75.4%; sim may still be optimistic vs real RLBot). Gen panel min 25.0 (Galactus) mean 78.83 (ST15 26.6 / 78.3).
Pool vs ST15: 1v1.pt 81.5 (79.2), ppo_430M 81.2 (82.0), Nexto 93.2 (93.5), Necto 99.2 (97.5), Element 99.5 (99.2), Immortal 97.5 (98.5).
bp5 vs ST15: Ripple 65.8 (61.8), Kira 68.0 (70.5), Dice 56.5 (56.5), Chronos 78.8 (74.8), Galactus-in-bp5 26.2 (27.8), Seer 99.8 (99.5).
demos_against per 200 g: vs BEST 57 cand / 78 opp (ST15 44/97); vs FR4 12/142 (ST15 19/119). Mid-run peak Galactus 33.0% at 14685.8M (<40%). Auto `promote=true` on every gate. Shipped checkpoints_to_test/st16_14786M.bpk. ST17 (OPPCH 0.60) auto-started from this chunk measuring against ST16; queue ST18 (ST15_final@1.0).

## ST17 (generalization): OPPCH 0.50 -> 0.60

## ST17 (generalization): OPPCH 0.50 -> 0.60

Ended early by user request on 2026-11-08 at 15046.7M (last saved checkpoint, about 260M of 1B); no finals, no promotion. Checkpoints and logs kept in exp_ST17. BEST stays ST16.

## ST18 (Galactus focus): league pruned, Galactus ~20% of iterations

Why: Galactus at finals was flat around 25% from ST2 to ST16 despite GAL_WEIGHT 2.5-6.0. Diagnostic (diag_gal, 200 g ST16 vs Galactus): 36% of conceded goals were aerial shots, 29% came within seconds of us being demoed (Galactus 93 demos vs our 9; win rate ~10% in games where we were demoed vs ~33% otherwise), 21% ground shots while out of position; kickoffs fine (112-25). Galactus was only ~4-6% of training iterations because every run added frozen extras that diluted its weight; mid-eval h2h vs BEST had no correlation with Galactus.

Changes vs ST17: base league in train_st.toml pruned to FR4_final@1.0 (dropped FR7/FR8/FR9/FR9b/ST1/ST2/1v1.pt); extras pruned to ST13..ST16 finals @1.0 and HUNT@1.0 (was 2.0); GAL_WEIGHT 3.0 -> 4.5. Kept OPPCH 0.60, ENT 0.016, MEGA_WEIGHT 2.0 (indococo-train-mega2), flip_reset 70. Share = OPPCH * w / total, total = past versions 1 + FR4 1 + ST13..16 4 + HUNT 1 + Mega 2 + Galactus 4.5 = 13.5: Galactus 20.0%, Megabyte 8.9%, each other opponent 4.4%, self-play 40%. From BEST ST16 (14786.0M), 1B steps, measured vs ST16.

## ST Galactus improvements (Nov 8, 2026)

**Motivation:** Galactus (~25% win rate, flat for ~9B steps) is the weakest benchmark. Diagnostic of 200 games found:
- 36% of conceded goals are aerial/air shots (ball > 300uu at Galactus's last touch)
- 29% come within 3.5s of us being demoed
- 21% are ground shots with us on wrong side of ball
- Kickoffs are fine

**Changes implemented:**

### 1. Promotion gate: absolute Galactus floor (`st_promote.py`)

**OLD RULE:** Galactus blocks promotion only on regression beyond noise: `>= BEST's - 0.04` (~2 SE). This ratcheted down across promotions (e.g., if BEST drops from 0.28 to 0.25, the gate becomes 0.21).

**NEW RULE:** Two conditions, both must hold:
1. **Absolute floor:** candidate must achieve `>= GALACTUS_FLOOR` (default 0.27, configurable)
2. **Relative guard:** candidate must be `>= BEST's - 0.04` (prevents catastrophic regressions). ST32 put this back to the agreed 4-point rule; the code had been `0.08` since this note was written.

**Configuration:**
- CLI: `st_promote.py F BF --galactus-floor 0.27`
- Env: `ST_GALACTUS_FLOOR=0.27`
- Default: 0.27 (measured on 500-game finals)

The floor doesn't ratchet down: even if BEST drops to 0.24, candidates still need 0.27. The relative guard (-0.04) allows minor noise/variance but blocks severe drops.

**Output:** promotion JSON now includes `"galactus_floor": 0.27` field.

### 2. Enhanced final checkpoint selection (`st_select_final.py`, `st_launch.sh`)

**OLD RULE:** Pick the single best chunk by `h2h_BEST_200` (200 games) with FR4 >= 48%.

**NEW RULE:** Multi-candidate re-evaluation with combined scoring:
1. Select top N candidates by `h2h_BEST_200` (with FR4 >= 48% guard)
2. Re-evaluate each on 500 games vs BEST + 500 games vs Galactus (CPU, between runs)
3. Pick by combined score: `score = h2h_weight * h2h_wr + galactus_weight * galactus_wr`
4. Fall back to old rule if any re-eval fails

**Configuration (env vars):**
- `ST_REEVAL_ENABLED` (default 1): set to 0 to force old rule
- `ST_REEVAL_TOP_N` (default 3): how many candidates to re-evaluate
- `ST_REEVAL_H2H` (default 500): games vs BEST per candidate
- `ST_REEVAL_GAL` (default 500): games vs Galactus per candidate
- `ST_REEVAL_H2H_WEIGHT` (default 0.6): h2h weight in combined score
- `ST_REEVAL_GAL_WEIGHT` (default 0.4): Galactus weight in combined score

The weighting makes Galactus performance explicit: a candidate with 54% h2h + 26% Galactus (score 0.428) beats one with 56% h2h + 22% Galactus (score 0.424). Adjustable for balancing generalization vs. targeted improvement.

**Fallback:** Robust to eval failures (export, network, timeout). Warns to stderr, always returns a valid checkpoint.

### 3. Aerial-defense training starts (`src/setters.rs`)

**Motivation:** 36% of Galactus goals are aerials, 29% follow demos. Need training scenarios for aerial defense and demo evasion.

**New setters:**

#### `aerial_defense` (configurable, default off)
Ball airborne (300-1500uu by default) moving toward blue goal, orange car positioned to contest/shoot, blue car at varied defensive positions.

**Parameters (all optional, with defaults):**
```toml
[[state_setters]]
kind = "aerial_defense"
weight = 0.15  # default off (weight = 0); ~15% recommended
ball_height = [300.0, 1500.0]
ball_dist_from_goal = [1500.0, 4000.0]
ball_speed = [400.0, 1200.0]
ball_lateral = [-800.0, 800.0]
attacker_dist = [300.0, 800.0]
defender_goal_side_frac = 0.6  # 60% spawn goal-side, 40% out of position
defender_goal_dist = [500.0, 1500.0]
defender_ball_dist = [800.0, 1800.0]
boost = [20.0, 100.0]
```

The defender spawns goal-side 60% of the time (good positioning), out of position 40% (recovery practice). Attacker is aerial-capable, moving to contest/shoot.

#### `demo_threat` (configurable, default off)
Opponent supersonic heading toward our car. Trains demo awareness and evasion.

**Parameters (all optional, with defaults):**
```toml
[[state_setters]]
kind = "demo_threat"
weight = 0.05  # default off; ~5% recommended
distance = [800.0, 1500.0]
attacker_speed = [2250.0, 2300.0]  # supersonic
supersonic = true
ball_dist = [1000.0, 3000.0]
boost = [30.0, 100.0]
```

ST32 adds three optional fields, all default off so every existing `train_st*.toml` keeps this drill: `target_goal_dist` (keeper distance to its own goal line), `attacker_speed_range` (closing speed with no 2200 floor; an `attacker_speed` whose top is at or below 2200 is also used as written), and `ball_threat` (ball driven into the defended net). `dist_range` is an alias of `distance`. See ST32.

#### `air_dribble_wall_challenge` (configurable, default off)
Mid air dribble with the other car on a wall between the ball and its own goal, wheels on the wall and jump still available. Trains keeping the ball when a wall defender (Galactus, Megabyte) jumps off, boosts, and 50/50s the dribble. Which car dribbles is random and the field is mirrored, so each team practices both roles. Same side wall 60%, back wall by the challenger's goal 25%, opposite side wall 15% (`same_wall_frac`, `back_wall_frac`, `opposite_wall_frac`). Absent from a mix, weight is 0 and existing configs are unchanged. ST22 is the first run to schedule it, at 10% of starts.

**Integration:** Exposed via the `[[state_setters]]` toml config chain (train_st.toml, st.toml, etc.) following the existing pattern. Existing configs with no `aerial_defense`, `demo_threat`, or `air_dribble_wall_challenge` entry behave identically (weight = 0 when absent).

**Metrics:** Per-setter episode counts and flip-reset rates already tracked via the `Setters/<kind> share` metrics.

**Usage example (train_st.toml):**
```toml
[[state_setters]]
kind = "aerial_defense"
weight = 0.15

[[state_setters]]
kind = "demo_threat"
weight = 0.05
```

Total setter weight auto-normalizes. A typical recipe: reduce kickoff from 0.45 to 0.25, add aerial_defense 0.15 + demo_threat 0.05 to keep focused on the weakness profile.

## ST19 (queued 2026-11-08): ST18 recipe + defensive state setters

- Why: diag_gal (200 g ST16 vs Galactus) showed 36% of conceded goals were aerial and 29% came right after we were demoed.
- Same as ST18: pruned league, GAL_WEIGHT 4.5 (Galactus about 20% of iterations), MEGA 2.0, OPPCH 0.60. Chains from ST18's selected final.
- New: `aerial_defense` 0.15 and `demo_threat` 0.05 state setters from 57dd650. Normal play is scaled x0.8 to kickoff 0.36, random 0.12 + 0.12, replay 0.20 (`experiments/train_st19.toml`, selected with `TRAIN_TMPL`).
- Binary: `indococo-train-gal2`, built at 57dd650, which includes the d998340 mega2 Megabyte fix.
- Finals selection: multi-candidate re-eval (`st_select_final.py`; top 3 at 500 g vs BEST + 500 g vs Galactus, score 0.6/0.4).
- Promotion: absolute Galactus floor 0.27 plus a -0.08 relative guard (`st_promote.py`).
- Smoke (`rates`, 20k CPU steps each, ST16 ckpt): both setters parse and run with no panic. aerial_defense ball z 300-1500 with velocity toward the blue goal by construction.
- Known setter issues, to be fixed by a cloud agent:
  - The aerial_defense attacker spawns on the goal side of the ball (`ball_pos - (-to_goal)*d`), not behind it.
  - About 0.4% of attacker spawns land below the floor.
  - The `demo_threat.supersonic` field is unused.
  - Both drills always defend blue.

## Ripple v1.1 in the training split (ST20, 2026-11-09): about 5% from train_st20.toml

Ripple v1.1 (Rolv-Arild/Ripple-RLBot @ 7ca4273a, CC BY-NC-SA 4.0) joins the training game split as an external opponent, same mechanism as Galactus and Megabyte (`src/ripple.rs`, README "Ripple v1.1 as a league opponent"). Weights are not vendored. They load from `RIPPLE_DIR`, default `/home/ubuntu/eval_bots/ripple/bots/v1.1`.

On the EC2 launcher the Ripple share is the ripple entry's weight in `train_st20.toml`: `1.286`, about 5% of iterations. Galactus stays 20% and Megabyte 7.8%. `st_ST20.env` exports `RIPPLE_DEVICE=cuda` and does not set `RIPPLE_WEIGHT`. With `RIPPLE_WEIGHT` unset, `st_launch.sh` does not run per-chunk Ripple evals. Trainer binary md5 `3c6dbe7c`.

`RIPPLE_WEIGHT` is an optional override at trainer load. A positive value replaces the toml ripple weight or adds the opponent; `0` removes it; unset leaves the toml weight. `RIPPLE_DEVICE=cuda` selects the LibTorch nets (build `--features torch,ripple`, plus `cuda` on the training box) and fails if CUDA or the safetensors are missing. `RIPPLE_DEVICE=cpu` forces ONNX. Unset uses CUDA when the safetensors and a CUDA device are available.

```sh
# st_ST20.env
RIPPLE_DEVICE=cuda
```

```toml
# train_st20.toml
[[opponents.external]]
kind = "ripple"
weight = 1.286   # about 5% of iterations
```

The 10% share was estimated at +15% to +28%, over the 15% slowdown budget, so the toml weight targets about 5% (pre-run estimate +7.6% to +13.8%). The rip33 pools=2 smoke measured a Ripple iteration at about 2.1× a normal one. Early ST20 production does not: Ripple was the opponent in 17/346 iterations (4.9%), the median Ripple iteration took about 5.5 s (the same as other iterations), and throughput is 51.2k steps/s vs 54.5k for ST19r (about −6%).

Verification on the GPU box, rip33, commit `e429d1a`:

- Clean build and link. 87/87 lib tests pass on CPU and with Ripple on CUDA.
- GPU vs ONNX action agreement 100%. Replay 197/197 blue and 195/197 orange. Idle 100/100.
- Bench: 0.0118 ms/row at 1024 rows and 0.0237 ms/row at 256. Forward cost about 5 ms per call.
- The pools=2 trainer smoke saved a checkpoint. RocketSim loads `collision_meshes/soccar` from the working directory, so the trainer has to be started in a directory that contains `collision_meshes`.

License: CC BY-NC-SA 4.0, NonCommercial, assets loaded at runtime.

## ST19r results (Nov 9, 2026, ~8:02 AM ET): MANUAL PROMOTE, new best ST19r 15918.8M
Finals ckpt = selected mid 15918.8M (exp_ST19r/checkpoints/1794217094; mid 200 g: 54.0% vs ST16, Galactus 37.0%). ST19 recipe (gal4 setters: aerial_defense 0.15 + demo_threat 0.05, GAL_WEIGHT 4.5 ≈ 20%, MEGA_WEIGHT 2.0, OPPCH 0.60, ENT 0.016), continued from ST19 15307.4M.
Panel vs ST16 BEST: 50.4% vs ST16 (252-248 / 500 g; auto gate needs ≥52), FR4 71.6% (358-142; ST16 74.6%, −3.0 vs −1.0 tol), pool400 92.62 (ST16 92.04), bp5 67.38 (ST16 65.83), Galactus 34.2% (171-329 / 500 g; ST16 25.0%, best so far), Megabyte 81.0% (405-95 / 500 g, report-only; ST16 71.6%). Gen panel min 34.2 (Galactus) mean 80.02 (ST16 25.0 / 78.83). Auto `promote=false` (h2h and FR4).
Pool vs ST16: 1v1.pt 82.5 (81.5), ppo_430M 83.75 (81.25), Nexto 93.0 (93.25), Necto 97.25 (99.25), Element 99.75 (99.5), Immortal 99.5 (97.5).
bp5 vs ST16: Ripple 65.0 (65.75), Kira 67.5 (68.0), Dice 60.5 (56.5), Chronos 77.25 (78.75), Galactus-in-bp5 34.0 (26.25), Seer 100.0 (99.75).
demos_against per 200 g: vs BEST 46 cand / 51 opp; vs FR4 11/103.
User override 8:41 AM ET: h2h vs ST16 is even and FR4 dropped, but Galactus (+9.2 pt), Megabyte, pool, bp5 and the gen panel improved. Shipped checkpoints_to_test/st19r_15919M.bpk (sha256 `5a2405ebf11dc72131ad964518366df3dad22e8487c8707f167c631845d6fe6a`). PROMOTE.json backed up to PROMOTE.json.bak_auto_false; promote=true + manual_override note. BESTF=/home/ubuntu/ippo_runs/st19r_final. ST20 was already running from this checkpoint with BESTF=st16_final; exp_ST20/opp_BEST.toml was re-pointed to st19r_final at ~8:43 AM ET, so later ST20 mid chunks, final selection and finals h2h measure vs ST19r. ST19r was BEST until ST20r.

## ST20 results (Nov 9, 2026): not promoted

ST20 finished. The user declined promotion. BEST stayed ST19r (`checkpoints_to_test/st19r_15919M.bpk`) until ST20r. No bpk exported.

Selected checkpoint `exp_ST20/checkpoints/1794253717` at 16880.9M (`st20_final`). Finals vs ST19r: h2h 54.4, FR4 73.6 (ST19r 71.6), pool 91.88 (92.62), bp5 67.0 (67.38), Galactus 33.0 (34.2), Megabyte 78.8 (report-only), gen-panel min 0.33 / mean 0.7954 (ST19r 0.342 / 0.800). Mixed panel.

The Ripple share was the toml weight 1.286 (about 5% of iterations). `RIPPLE_WEIGHT` was not set in the variant env. `RIPPLE_DEVICE=cuda`. The ST20 env and train toml were not committed.

## ST20r results (Nov 10, 2026, 00:16 ET): MANUAL PROMOTE, new best ST20r 17642.6M

Same ST20 recipe (Ripple 5%, Galactus 20%, Megabyte 7.8%), continued from ST20's selected checkpoint at 16880.9M. User-approved manual promote 2026-11-10 00:16 ET. Shipped `checkpoints_to_test/st20r_17643M.bpk` (commit `7504b5a`). ST19r (`st19r_15919M.bpk`) is the previous best: FR4 71.6, pool 92.62, bp5 67.38, Galactus 34.2, Megabyte 81.0, gen-panel mean 0.800.

Finals checkpoint `exp_ST20r/checkpoints/1794276990` at 17642.6M. Panel: h2h 58.4% vs ST20 (auto-gate baseline), FR4 75.8, pool400 92.42, bp5 69.74, Galactus 34.2, Megabyte 79.2 (report-only), gen-panel min 0.342 / mean 0.8107. Separate 500-game h2h vs ST19r: 282-218 = 56.4%. Gates vs ST19r: h2h 56.4 ≥ 52, FR4 75.8 ≥ 70.6, pool 92.42 ≥ 91.62, bp5 69.74 ≥ 66.38, Galactus 34.2 ≥ 30.2. All pass.

## ST21 results (Nov 10, 2026, 08:57 ET): MANUAL PROMOTE, was best until ST23

Recipe unchanged from `cd89eae`. Gal4 setters, OPPCH 0.60, Megabyte `MEGA_WEIGHT=2.0` (7.8%), binary `/opt/dlami/nvme/ippo_bins/indococo-train-rip-e429d1a`. Ripple v1.1 weight 1.286 in `experiments/train_st21.toml` (5% of iterations, `0.6*1.286/15.427`). `experiments/st_ST21.env` exports `RIPPLE_DEVICE=cuda` and does not set `RIPPLE_WEIGHT`. Galactus 25% (`GAL_WEIGHT` 6.429). League total 15.427.

Started from ST20r's checkpoint at 17642.6M and trained to 18642.8M, measured against ST20r. User-approved manual promote 2026-11-10 08:57 ET. Auto gate failed only on bp5 68.17 vs ST20r 69.74 (about 1.6 short of the −1.0 tolerance). All other gates passed. Shipped `checkpoints_to_test/st21_18054M.bpk`. ST20r (`st20r_17643M.bpk`) is the previous best: FR4 75.8, pool 92.42, bp5 69.74, Galactus 34.2, Megabyte 79.2, gen-panel mean 0.8107. ST23 later replaced ST21 as BEST.

Finals keep-best checkpoint `exp_ST21/checkpoints/1794296692` at 18053.6M. Panel vs ST20r: h2h 52.8% (264-236 / 500 g), FR4 75.4 (ST20r 75.8), pool400 92.75 (92.42), bp5 68.17 (69.74), Galactus 35.6 (34.2), Megabyte 81.6 (79.2, report-only), gen-panel min 0.356 / mean 0.8034 (0.342 / 0.8107). Gates: h2h 52.8 ≥ 52, FR4 75.4 ≥ 74.8, pool 92.75 ≥ 91.42, Galactus 35.6 ≥ 30.2 pass; bp5 68.17 vs 69.74 fails the −1.0 gate (need ≥ 68.74).

## ST22 results (Nov 10, 2026): not promoted

One change on the ST21 recipe, plus the binary that contains the setter (`experiments/st_ST22.env`, `experiments/train_st22.toml`). Galactus and Megabyte jump off the wall and 50/50 the bot mid air dribble, and it loses possession. `air_dribble_wall_challenge` (commit `9d4b2a6`) is 10% of starts (weight 0.10). The other gal4 setters keep ST21's relative proportions, scaled by 0.9: kickoff 0.324, random 0.108+0.108, replay 0.180, aerial_defense 0.135, demo_threat 0.045.

League and OPPCH stay ST21's: OPPCH 0.60, GAL 6.429, MEGA 2.0, Ripple toml 1.286, others 0.816, total 15.427. Realized shares: Galactus 25.0%, Ripple 5.0% (`0.6*1.286/15.427`), Megabyte 7.8%, other league 22.2%, self-play 40%. Binary `/opt/dlami/nvme/ippo_bins/indococo-train-rip-9d4b2a6`. `RIPPLE_DEVICE=cuda` is exported. `RIPPLE_WEIGHT` is not set.

Started from ST21 18053.6M. Selected checkpoint `exp_ST22/checkpoints/1794327975` at 18564.8M. Launched with BESTF=st20r_final; `exp_ST22/opp_BEST.toml` was re-pointed to st21_final at 2026-11-10 9:00 AM ET. Finals and a later `PROMOTE.json` re-score used ST21 baselines. Panel vs ST21: h2h 50.6%, FR4 76.0 (ST21 75.4), pool400 92.58 (92.75), bp5 68.75 (68.17), Galactus 35.8 (35.6), Megabyte 84.8 (report-only). promote=false because h2h 50.6% < 52%; the other gates would pass. No bpk was exported.

Box check of `9d4b2a6`: 88 lib tests passed. A pools=2 smoke from the ST20r checkpoint with the setter at weight 0.5 gave share 0.386 (expected 0.333), average episode length 346, flip-reset events fired, and no panics.

## ST23 results (Nov 10, 2026, 11:30 PM ET): PROMOTE, was best until ST25

ST23 = ST21 + OPPCH 0.70 + 1 PPO epoch, ST21 setter mix, no `air_dribble_wall_challenge`, binary `indococo-train-rip-9d4b2a6` (`experiments/st_ST23.env`, `experiments/train_st23.toml`). User-approved restart 4:07 PM ET Nov 10, after an earlier 2-epoch ST23 that inherited ST22's wall-challenge setter was stopped (no finals). Start: ST21 keep-best `1794296692` at 18053.6M, trained to 19053.8M, measured against ST21. Realized shares at OPPCH 0.70 / total 15.427: Galactus 29.2%, Ripple 5.8% (`0.7*1.286/15.427`), Megabyte 9.1%, other league 25.9%, self-play 30%. `RIPPLE_DEVICE=cuda` is exported. `RIPPLE_WEIGHT` is not set.

The OPPCH bump and the 1-epoch switch are two simultaneous training changes, and the wall-challenge setter from the ST22 lineage was also dropped, so the gain cannot be credited to one change alone.

Auto gate passed (`promote=true`). User confirmed the promote 2026-11-10 11:30 PM ET. Shipped `checkpoints_to_test/st23_19016M.bpk`. ST21 (`st21_18054M.bpk`) is the previous best: FR4 75.4, pool 92.75, bp5 68.17, Galactus 35.6, Megabyte 81.6, gen-panel mean 0.8034.

Finals keep-best checkpoint `exp_ST23/checkpoints/1794367057` at 19015.7M. Panel vs ST21: h2h 56.0% (280-220 / 500 g), FR4 79.6 (ST21 75.4), pool400 93.21 (92.75), bp5 68.67 (68.17), Galactus 35.4 (35.6), Megabyte 83.2 (81.6, report-only), gen-panel min 0.354 / mean 0.8087 (0.356 / 0.8034). Gates: h2h 56.0 ≥ 52, FR4 79.6 ≥ 74.4, pool 93.21 ≥ 91.75, bp5 68.67 ≥ 67.17, Galactus 35.4 ≥ 31.6 (and above the 0.27 floor). All pass. Botpack5 per-bot: Ripple 67.25, Kira 68.5, Dice 65.25, Chronos 75.25, Galactus 36.25, Seer 99.5. Pool400 per-bot: 1v1.pt 86.5, 430M 85.0, Nexto 91.8, Necto 98.8, Element 99.0, Immortal 98.2.

## ST24 results: ST20r_final @ 2.0 for bp5 / Dice recovery, not promoted (2026-11-11)

ST24 = restarted ST23 (ST21 recipe + OPPCH 0.70 + 1 PPO epoch, ST21 setters, no `air_dribble_wall_challenge`, binary `9d4b2a6`) with one change: add `ST20r_final` (`exp_ST20r/checkpoints/1794276990`) as a fixed league opponent at weight 2.0 (`experiments/st_ST24.env`, `experiments/train_st24.toml`).

Why: ST21's auto-promote miss was bp5 68.17 vs ST20r 69.74; ST22 was 68.75; ST23 recovered to 68.67, still short of ST20r. The earlier drop was almost entirely Dice (ST20r 67.67, ST21 57.25, ST22 60.25, ST23 65.25). Dice/Kira/Chronos/Seer are Python botpack bots and are not a valid `[[opponents.external]]` kind in this binary (only `galactus`, `megabyte`, `ripple`). ST20r is the last policy that held the Dice matchup, and fixed checkpoints are the existing league knob.

Realized shares at OPPCH 0.70 / total weight 17.427: Galactus 25.8%, Ripple 5.2%, Megabyte 8.0%, ST20r 8.0%, other league 23.0%, self-play 30%. Started 2026-11-10 11:18 PM ET from ST23's keep-best at 19015.7M toward 20015.7M. Because ST23 already auto-promoted, the launcher started ST24 with BESTF=st23_final; mid evals, finals, and the promote gate measure vs ST23. Mid evals are every 100M (`CHUNK=100000000` in `st_ST24.env`, and that is now the `st_launch.sh` default). After ST24, ST_QUEUE is empty and needs a designed next run (do not rely on ST24r).

**ST24 result (finals 2026-11-11 5:36 AM ET): not promoted.** Selected checkpoint `exp_ST24/checkpoints/1794384802` at 19727.3M (training ended at 20015.9M). Panel vs ST23: h2h 53.6% (268-232 / 500 g), FR4 77.0 (ST23 79.6; gate needs ≥ 78.6, so it misses by 1.6, 2.6 below ST23), pool400 93.0 (93.21), bp5 67.0 (68.67; gate needs ≥ 67.67, fails), Galactus 37.0 (35.4), Megabyte 83.2 (83.2, report-only), gen-panel min 0.37 / mean 0.801 (0.354 / 0.8087). Botpack5 per-bot: Ripple 64.5, Kira 67.25, Dice 57.75 (ST23 65.25), Chronos 76.75, Galactus 35.75, Seer 100. Pool400 per-bot: 1v1.pt 83.75, 430M 84.75, Nexto 93.0, Necto 99.0, Element 99.0, Immortal 98.5. Demos per 200 kickoff games (cand/opp): vs ST23 71/72, vs FR4 10/113. Mid evals (10 chunks of 100M) vs FR4 averaged 76.2, the same as ST23's 76.1. Verdict: the ST20r opponent did not do its job. Dice fell 7.5 points instead of recovering, and FR4 missed the gate. ST25 had already been designed on top of ST24 and kept ST20r, so ST26 removes it (below).

## ST25 (training after ST24): demo_threat retuned to the Galactus demo failure mode (2026-11-11)

ST25 = ST24's config (ST23 recipe + `ST20r_final` @ 2.0, OPPCH 0.70, 1 PPO epoch, binary `9d4b2a6`) with one change in the setter mix (`experiments/st_ST25.env`, `experiments/train_st25.toml`): `demo_threat` goes from 0.05 of starts at 800-1500 uu to 0.15 at 1800-3000 uu. The extra 0.10 comes out of normal play (kickoff/random/replay scaled ×0.875: kickoff 0.315, random 0.105+0.105, replay 0.175). aerial_defense stays at 0.15.

Why (diag_gal, 200 g ST23 vs Galactus, `~/ippo_runs/diag_gal/`): 59% of conceded goals (73/124) come within 3.5 s of us being demoed (ST16: 29%). Aerial goals fell from 55 to 24 after the ST19 aerial_defense setter. 93/200 games had a demo on us; we won 9.7% of those vs ~63% of the rest. One second before the demo, Galactus is ~2.5k uu away (p25-p75 2.1k-2.9k) at ~2050 uu/s, and we are on the ground, goal-side, ~0.5k uu from our goal line, with ~93 boost. The ST19 drill (5%, 800-1500 uu) had not moved this.

Started 2026-11-11 5:37 AM ET from ST24's selected 19727.3M toward 20727.3M, with BESTF=st23_final (ST24 not promoted). Mid evals every 100M. Because it still carries ST20r, its result is read together with ST26.

**ST25 result (finals 2026-11-11 11:53 AM ET): MANUAL PROMOTE, new best ST25 20727.5M.** Selected checkpoint `exp_ST25/checkpoints/1794413355` at 20727.5M (the last chunk; training ended there). Panel vs ST23: h2h 56.2% (281-219 / 500 g), FR4 78.4 (ST23 79.6; gate needs ≥ 78.6, misses by 0.2), pool400 93.33 (93.21), bp5 69.21 (68.67), Galactus 40.8 (35.4; 204-296 / 500 g, best so far), Megabyte 84.0 (83.2, report-only), gen-panel min 0.408 / mean 0.8132 (0.354 / 0.8087). Botpack5 per-bot: Ripple 68.25, Kira 66.5, Dice 61.75 (ST23 65.25), Chronos 78.75, Galactus 40.25, Seer 99.75. Pool400 per-bot: 1v1.pt 85.75, 430M 86.75, Nexto 92.5, Necto 99.25, Element 99.0, Immortal 96.74. Demos per 200 kickoff games (cand/opp): vs ST23 85/70, vs FR4 13/99. Mid evals (10 chunks of 100M) vs FR4 averaged 77.4 (ST24 76.2, ST23 76.1). FR4 was the only gate miss; user approved the manual promote 2026-11-11 12:16 PM ET. `st25_final/PROMOTE.json` backed up to `PROMOTE.json.bak_auto_false`, then promote=true + manual_override. Shipped `checkpoints_to_test/st25_20728M.bpk` (sha256 `db3f77b4cdbbec57c7f227e32fd5210c450fda250b042dfabe704d0989923ed8`). ST23 (`st23_19016M.bpk`) is the previous best.

**ST25 Galactus diagnostic (2026-11-11 12:18 PM ET, `~/ippo_runs/diag_gal/st25_summary.txt`).** Same method as ST23 (`diag.py`, seeds 0-99 × both sides = 200 games vs Galactus, `st25_final/final_policy.safetensors`). ST25 vs ST23: decisive wr 38.5% (77-123) vs 38.0% (76-124); goals conceded within 3.5 s of a demo on us 76/123 = 62% vs 73/124 = 59%; win rate in games where we were demoed 12.6% (12/95) vs 9.7% (9/93), and 61.9% (65/105) vs 62.6% (67/107) in the rest; aerial goals against (z>300) 15 vs 24; we were demoed 115 vs 113 times and demoed Galactus 16 vs 7 times; kickoffs won 148 vs 142. So the retuned demo_threat drill did not cut the demo-goal share. The 500-game Galactus gain (35.4 -> 40.8) lines up with fewer aerial goals against and a little better play after a demo, and on this 200-game protocol the two are level (38.5 vs 38.0, se ~3.4).

**FR4 diagnostic (same protocol, `diag_gal/diag_fr4.py` vs `exp_FR4/logs/final_policy.safetensors`, `st25_fr4_summary.txt` / `st23_fr4_summary.txt`).** ST25 77.0% (154-46) vs ST23 74.5% (149-51), so on this protocol ST25 is not worse vs FR4. The 1.2-point finals gap (78.4 vs 79.6, se ~1.8 at 500 g) is inside the noise, and the FR4 mid mean went up (77.4 vs 76.1). How FR4 beats ST25: we lose 44% of kickoffs to FR4 (88/200; only 15% vs Galactus) and win 70.5% after a lost kickoff vs 83.3% after a won one (`kick_split.py`); 12 of 46 losses are goals within 15 s of a lost kickoff. Goals conceded: aerial 14 (30%), ground out of position 14 (30%), after a demo 10 (22%), median shot height at FR4's last touch 405 uu. FR4 rarely demos us (32 per 200 g), so the demo drill does not touch this matchup.

## ST26 (trained after ST25, results below): ST25 without the ST20r_final opponent (2026-11-11)

ST26 = ST25 with one change: `ST20r_final` (weight 2.0) is removed from `EXTRA_OPPS` (`experiments/st_ST26.env`, `experiments/train_st26.toml`; the toml is ST25's with comments updated and no non-comment change). Setters stay ST25's (demo_threat 0.15 @ 1800-3000 uu, aerial_defense 0.15, normal play ×0.875). OPPCH 0.70, 1 epoch, TPI 300k, MB 100k, LR 5e-5, ENT 0.016, CHUNK 100M, binary `9d4b2a6`, Galactus 6.429, Megabyte 2.0, Ripple 1.286 (toml) all unchanged.

Why: ST24 showed the ST20r opponent did not recover bp5 or Dice (Dice 57.75 vs ST23 65.25) and FR4 missed the gate. Mid evals vs FR4 were flat, so it bought nothing measurable. Removing it puts the league back to ST23's exactly (total weight 15.427). Realized shares at OPPCH 0.70: Galactus 29.2%, Ripple 5.8%, Megabyte 9.1%, other league 26.0%, self-play 30%. ST26 then tests the demo_threat retune on the ST23 league.

Start checkpoint and BEST follow the launcher: ST25's selected final, +1000M; BESTF is st25_final if ST25 promotes, else the newest promote=true final (st23_final). **Actual:** ST25 did not auto-promote, so ST26 started 2026-11-11 11:54 AM ET from `exp_ST25/checkpoints/1794413355` (20727.5M -> 21727.5M) with BESTF=st23_final. After the user-approved ST25 promote, `exp_ST26/opp_BEST.toml` was re-pointed to st25_final at 12:17 PM ET (backup `opp_BEST.toml.bak_st23`), before the first mid eval. All ST26 mids, final selection and finals h2h therefore measure vs ST25, which is ST26's own start checkpoint. The running launcher keeps BESTF=st23_final in memory, so st_promote.py baselines and demos_h2h will be vs ST23; re-score `st26_final/PROMOTE.json` vs st25_final after finals. Queued as `ST26 ST26` in `~/ippo_runs/ST_QUEUE` on 2026-11-11 6:12 AM ET (backup `ST_QUEUE.bak_pre_st26_20261111_0612`), so the chain will not fall back to ST25r. Validation in `/opt/dlami/nvme/st26_validate`: the launcher-rendered `train_st.toml` parses, has no `@` placeholders and no ST20r, and its setter weights sum to 1.0. Its only non-comment diff from the ST25 render is the ST20r block (plus warmup/hold steps, which depend on the start). `indococo-train-rip-9d4b2a6 rates` ran 40k steps from st23_final over the mix with no panics, and all 5 setter kinds fired.

## ST27 (training after ST26): FR4_final league weight 0.816 -> 2.0 (2026-11-11)

ST27 = ST26 (ST25 setters, no ST20r, ST23 league, OPPCH 0.70, 1 epoch, binary `9d4b2a6`, CHUNK 100M) with one change in `experiments/train_st27.toml`: the fixed `FR4_final` opponent goes from weight 0.816 to 2.0. `experiments/st_ST27.env` is ST26's env with `TRAIN_TMPL=train_st27.toml` (EXTRA_OPPS ST13-16/HUNT @ 0.816, GAL_WEIGHT 6.429, MEGA_WEIGHT 2.0 unchanged).

Why: FR4 is the weakest gate metric (ST25 missed it by 0.2; ST24 by 1.6). ST24, which diluted the league with ST20r@2.0, is the one run that clearly lost FR4 (77.0). The FR4 diagnostic above shows FR4 wins through things no setter reproduces: its kickoff (we lose 44% of them, vs 15% vs Galactus) and its aerial / out-of-position goals (61% of goals conceded). The only way to practise against FR4's kickoff and aerial play is to play FR4 more. Today it is 3.7% of iterations. Galactus league weight has never moved the Galactus score (setters did), so trading 2 points of Galactus share for FR4 is the low-risk direction.

Realized shares at OPPCH 0.70 / total weight 16.611 (was 15.427): FR4 8.43% (3.7%), Galactus 27.09% (29.2%), Megabyte 8.43% (9.1%), Ripple 5.42% (5.8%), ST13-16/HUNT 3.44% each, past versions 3.44%, self-play 30%.

Read against ST26 (its parent), not ST25. Success = FR4 final ≥ ST25's 78.4 + 1 with Galactus not below 40.8 − 4 and h2h ≥ 52 vs BEST. If FR4 does not move, league weight is not the FR4 lever either, and the next FR4 idea is a kickoff-specific change.

Start checkpoint and BEST follow the launcher: ST26's selected final, +1000M; BESTF = the newest promote=true final (st25_final unless ST26 promotes; note the running launcher scores ST26's PROMOTE.json against st23_final baselines, so an ST26 auto-promote would make st26_final BESTF). Queued as `ST27 ST27` in `~/ippo_runs/ST_QUEUE` on 2026-11-11 12:23 PM ET (backup `ST_QUEUE.bak_pre_st27_20261111_1723`, queue was empty). Validation in `/opt/dlami/nvme/st27_validate`: the launcher-rendered `train_st.toml` parses, has no `@` placeholders and no ST20r, setter weights sum to 1.0, all fixed-opponent checkpoints exist, and the only non-comment diff from the ST26 template is `weight = 2.0` on FR4_final. `indococo-train-rip-9d4b2a6 rates` ran 40k steps (192 episodes) from st25's checkpoint `exp_ST25/checkpoints/1794413355` at nice 19 with no panics, and all 5 setter kinds fired.

## ST26 results: ST25 without ST20r_final, not promoted (2026-11-11)

Finals done 2026-11-11 6:19 PM ET. Selected checkpoint `exp_ST26/checkpoints/1794434780` at 21639.5M (st_select_final: re-eval h2h 50.6% / Galactus 35.6%, score 0.446). `st26_final/opp_BEST.toml` points at st25_final (re-pointed before the first mid), so the finals h2h is vs ST25. The launcher's in-memory BESTF was st23_final, so the auto `PROMOTE.json` used ST23 baselines; the re-score vs st25_final is `st26_final/PROMOTE_vs_st25.json` (promote=false either way). demos_h2h ran vs ST23's checkpoint (stale BESTF) and is report-only.

| Metric | ST26 | ST25 (BEST) | ST24 | ST23 |
|---|---|---|---|---|
| h2h vs BEST (500 g) | 49.0% (245-255, vs ST25) | — | 53.6% (vs ST23) | 56.0% (vs ST21) |
| FR4 (500 g) | 72.2 | 78.4 | 77.0 | 79.6 |
| pool400 | 93.21 | 93.33 | 93.0 | 93.21 |
| bp5 | 68.33 | 69.21 | 67.0 | 68.67 |
| bp5 Dice | 68.25 | 61.75 | 57.75 | 65.25 |
| bp5 Ripple / Kira / Chronos / Seer | 66.5 / 64.5 / 74.75 / 99.5 | 68.25 / 66.5 / 78.75 / 99.75 | 64.5 / 67.25 / 76.75 / 100 | 67.25 / 68.5 / 75.25 / 99.5 |
| Galactus (500 g) | 34.6 | 40.8 | 37.0 | 35.4 |
| bp5 Galactus (400 g) | 36.5 | 40.25 | 35.75 | 36.25 |
| Megabyte (500 g, report-only) | 82.6 | 84.0 | 83.2 | 83.2 |
| gen min / mean | 0.346 / 0.8061 | 0.408 / 0.8132 | 0.370 / 0.801 | 0.354 / 0.8087 |

Gate vs ST25: h2h 49.0 < 52, FR4 −6.2 (tolerance 1.0), pool −0.12, bp5 −0.88, Galactus −6.2 (tolerance 4). No ST26 mid beat ST25 (h2h_BEST_200 0.41–0.515 over 10 chunks).

Reading the ST20r question with standard errors (about 2.2 pts at 500 g, 2.4 at 400 g; a difference of two runs has SE about 3.1–3.4): Dice is 65.25 / 68.25 in the two runs without ST20r (ST23, ST26) and 57.75 / 61.75 with it (ST24, ST25), a gap of about 7 pts, roughly 2 SE. Galactus (500 g) goes the other way: 35.4 / 34.6 without vs 37.0 / 40.8 with, about 4 pts, roughly 1.3–2 SE, and ST25 also had the demo-drill change. FR4 has no pattern (79.6 / 72.2 without, 77.0 / 78.4 with). The runs are chained, so each comparison also carries the drift of its start checkpoint. Best reading: ST20r probably costs Dice and may help Galactus; neither effect is large enough to build ST28 on.

## ST27 baseline check (2026-11-11 7:15 PM ET)

The running launcher (PID 3518576, exec'd as RUN=ST27) has BESTF=/home/ubuntu/ippo_runs/st25_final in its environment, `exp_ST27/opp_BEST.toml` points at `st25_final/final_policy.safetensors`, and `exp_ST27/START` is `exp_ST26/checkpoints/1794434780 21639500000 ST27` (ST26's selected final). Nothing needed re-pointing, and ST27's finals and PROMOTE.json will be scored against ST25 directly. ST27 first mid (21749.9M): 0.51 vs ST25, FR4 0.745, Galactus 0.385, Megabyte 0.865.

## ST28 (queued after ST27): penalty for getting demoed 50 -> 150 (2026-11-11)

ST28 = ST27 (ST26 + `FR4_final` @ 2.0; ST25 setters, no ST20r, OPPCH 0.70, 1 epoch, TPI 300k, MB 100k, LR 5e-5, ENT 0.016, CHUNK 100M, binary `9d4b2a6`, Galactus 6.429, Megabyte 2.0, Ripple 1.286) with one change: `train_st28.toml` sets `reward_config = @RUN@/cfg/experiments/st28.toml`, and `experiments/st28.toml` is `extends = "st.toml"` plus `[demo] victim_punishment = 3.0` (default 1.0). At `weights.demo = 50` a demo on us now costs 150 instead of 50. The attacker's reward (+50), the `air_dribble_bump` zero-sum demo terms, flip_reset 70 and every other weight are unchanged. `st_ST28.env` is ST27's env with `TRAIN_TMPL=train_st28.toml`. League shares are ST27's (FR4 8.4%, Galactus 27.1%, Megabyte 8.4%, Ripple 5.4%, self-play 30%).

Why: Galactus is the gen-panel minimum in every run since ST5 and the opponent the user cares about most. In the ST25 diagnostic (200 g) 62% of Galactus goals (76/123) come within 3.5 s of a demo on us, and we win 12.6% of games in which we get demoed vs 61.9% otherwise. ST25 added exposure (demo_threat 0.15 @ 1800-3000 uu) and the share did not move (ST23 59%), so the bot sees the situation but is not learning to avoid it. Today the only immediate cost of being demoed is the 50 demo term plus about 52 from `air_dribble_bump`; the goal that follows (1200, about 0.66 goals per Galactus demo) arrives 1-3 s later and is shared with everything else that happened. Tripling the victim term makes the avoid-the-demo signal immediate and about 1/8 of a goal. It applies in every matchup, including self-play, so it is not Galactus-specific.

Alternatives considered and not chosen:
- Dice as the target. Dice is a Python bot with no Rust port, so it can't be a league opponent or a drill. Its only lever in the data is ST20r, which seems to trade Dice for Galactus (above), and Dice (61.75–68.25) is not the gen-panel minimum.
- Re-adding ST20r, maybe at 1.0. Its evidence is about 2 SE in each direction and confounded with the chain; it would also be a second change on top of ST27's FR4 weight.
- More Galactus league weight or a larger league fraction (OPPCH 0.70 -> 0.80). Raising Galactus weight (ST18 onward) has never moved the Galactus score, and the league fraction was already raised in ST17/ST23.
- A bigger batch per iteration with 1 epoch (TPI 300k -> 600k). Collection is the bottleneck (about 1.46 s collect vs 1.7 s update), so this halves updates per sample for little wall-clock gain, and it targets no failure mode.
- Opponent perturbations (noise on league actions). Not in the trainer config; it would need a code change through a cloud agent.
- Entropy 0.016 -> 0.02. Generic exploration, no evidence the policy is under-exploring; ST7 already moved entropy.

Read ST28 against ST27 (its parent). Success = Galactus final at least ST27's + 4 (about 2 SE at 500 g), with FR4/pool/bp5 inside the gate, and, on a diag_gal rerun, the post-demo share of Galactus goals clearly below 59-62%. Watch `Events/Demos per min`, `Reward/demo` and `Player/Ball Touch Ratio` in metrics.jsonl: if touches or possession fall while FR4 or pool drop more than 1, the penalty made the bot passive. Then revert to 1.0, or try 2.0.

Start checkpoint and BEST follow the launcher: ST27's selected final, +1000M; BESTF is st27_final if ST27 promotes, else the newest promote=true final (st25_final). Queued as `ST28 ST28` in `~/ippo_runs/ST_QUEUE` on 2026-11-11 7:17 PM ET (backup `ST_QUEUE.bak_pre_st28_20261112_0017`, queue was empty). The files were copied atomically into both `~/ippo_runs/code_fr9/indococo_ppo_bot/experiments/` (the launcher's `C`, copied into `exp_ST28/cfg` at start) and this tree. Validation in `/opt/dlami/nvme/st28_validate` (render script and checker in `/opt/dlami/nvme/st28_stage/`): the launcher-rendered `train_st.toml` parses (tomllib), has no `@` placeholders and no ST20r, setter weights sum to 1.0, all six fixed-opponent checkpoints exist, and its only non-comment diffs from the ST27 render are `reward_config` and the start-dependent warmup/hold steps. The `extends` chain of `st28.toml`, merged the same way as `rewards/config.rs`, differs from `st.toml` only in `demo.victim_punishment` (None -> 3.0), and `victim_punishment` is a `DemoParams` field, so serde will not drop it. `indococo-train-rip-9d4b2a6 rates` ran 40k steps (181 episodes) at nice 19 from ST27's `exp_ST27/checkpoints/1794441321` with no panics, and all 5 setter kinds fired. `rates` reads only the setters, so the trainer's first `RewardConfig::from_file` at ST28 start is the first Rust load of `st28.toml`; it panics loudly if anything is wrong.

## ST27 results: FR4_final @ 2.0, not promoted (2026-11-12)

Finals 2026-11-12 12:40 AM ET. Selected checkpoint `exp_ST27/checkpoints/1794441321` at 21749.9M (the first 100M chunk; training ended at 22639.7M). Panel vs ST25 (BEST): h2h 48.8% (244-256 / 500 g), FR4 73.0 (ST25 78.4), pool400 92.17 (93.33), bp5 69.37 (69.21), Galactus 38.8 (194-306; 40.8), Megabyte 85.2 (426-74 / 500 g, report-only; ST25 84.0), gen-panel min 0.388 / mean 0.809 (0.408 / 0.8132). bp5 per-bot: Ripple 69.25, Kira 71.5, Dice 63.75, Chronos 74.75, Galactus 37.25, Seer 99.75. Pool400 per-bot: 1v1.pt 82.5, 430M 83.25, Nexto 92.0, Necto 97.5, Element 99.0, Immortal 98.75. Demos per 200 kickoff games (cand/opp): vs ST25 68/80, vs FR4 10/104. Mid evals vs FR4 averaged 76.7 (ST26 77.3, ST25 77.4). Verdict: FR4 weight 2.0 did not recover FR4; the FR4 gap at finals is a property of the ST26/ST27 branch, not of FR4's league share.

ST28 restart: because ST27 did not promote, ST28 was restarted 2026-11-12 1:15 AM ET from ST25's `exp_ST25/checkpoints/1794413355` (20727.5M -> 21727.5M) with `START_CK` set by hand, BESTF=st25_final. The run that had started from ST27's final is kept as `exp_ST28_fromST27_aborted` (no finals).

## ST29 (queued after ST28): ST25's league back, with the ST28 demo penalty (2026-11-12)

ST29 = ST25's recipe exactly (`ST20r_final` @ 2.0 in EXTRA_OPPS, `FR4_final` 0.816, ST25 setters with demo_threat 0.15 @ 1800-3000 uu and aerial_defense 0.15, OPPCH 0.70, 1 PPO epoch, TPI 300k, MB 100k, LR 5e-5, ENT 0.016, CHUNK 100M, binary `9d4b2a6`, Galactus 6.429, Megabyte 2.0, Ripple 1.286 in the toml, flip_reset 70, policy bf16 off) with one change: `train_st29.toml` sets `reward_config = @RUN@/cfg/experiments/st28.toml` (`demo.victim_punishment` 1.0 -> 3.0, the same reward as ST28). Realized shares at OPPCH 0.70 / total 17.427: Galactus 25.8%, ST20r 8.0%, Megabyte 8.0%, Ripple 5.2%, FR4 and each of ST13-16/HUNT 3.3%, self-play 30%.

Why this change:
- ST25 is the best lineage. Both runs on the league without ST20r finished below it: ST26 h2h 49.0 / FR4 72.2 / Galactus 34.6, ST27 h2h 48.8 / FR4 73.0 / Galactus 38.8 (ST25 FR4 78.4, Galactus 40.8). ST27 showed that more FR4 in the league does not bring FR4 back. So ST29 goes back to ST25's league exactly instead of stacking more changes on the ST26/27 league.
- Galactus is still the gen-panel minimum, and the demo is still how it scores: 62% of its goals follow a demo on us within 3.5 s (diag_gal ST25, 76/123), and we win 12.6% of games in which we get demoed. The ST25 drill added exposure without lowering that share; the reward for avoiding the demo is the untested lever (ST28 rationale).
- Pairing with ST28: both start from the ST25 checkpoint (unless ST28 promotes) with the same reward, so ST29 vs ST28 isolates the league (ST20r back, FR4 2.0 -> 0.816) and ST29 vs ST25 isolates the penalty. A plain ST25 continuation would be an `r` repeat and teach us nothing new.

Caveats: the ST20r effect is about 2 SE and not monotone (adding it in ST24 lowered FR4 to 77.0; removing it in ST26 lowered FR4 to 72.2). ST25's finals were also the best of a multi-candidate selection, so some of its margin is selection luck. If ST28's mids or finals show the penalty made the bot passive (touch ratio or possession down, FR4/pool down more than 1), switch ST29 back to `st.toml` before it starts (one line in `train_st29.toml`), which makes it a pure ST25 league control.

Alternatives considered and not chosen: higher HUNT_final weight (more demo pressure in normal play; Galactus is already 25.8% of iterations and exposure has not moved the post-demo share), higher Galactus weight or OPPCH (never moved the Galactus final since ST18), entropy or batch changes (generic, no failure mode), and an orthogonal setter change (would leave the demo lever untested on the better league).

Start point: `st_ST29.env` applies the start-point rule itself. On a fresh start (no checkpoints in `exp_<RUN>`) and when `$BESTF/FINAL_CKPT` is a checkpoint other than the launcher's `START_CK`, it sets `START_CK` to BEST's selected checkpoint, clears `START` so the launcher recomputes START/END, and logs the switch to `exp_ST29/logs/train.log`. If ST28 promotes, BESTF=st28_final and its FINAL_CKPT is the checkpoint the launcher already passes, so nothing changes. Otherwise BESTF is the newest promote=true final (st25_final today), so ST29 starts at `exp_ST25/checkpoints/1794413355` (20727.5M -> 21727.5M). Resumes are unaffected. Tested by sourcing the env under `bash -u` for not promoted, promoted and resume cases.

Read ST29 against ST25 (BEST) and against ST28. Success = Galactus final at least 44.8 (ST25 + 4, about 2 SE at 500 g) with FR4/pool/bp5 inside the gate, and a diag_gal rerun with a post-demo share clearly below 62%.

Queued as `ST29 ST29` in `~/ippo_runs/ST_QUEUE` on 2026-11-12 1:20 AM ET (backup `ST_QUEUE.bak_pre_st29_20261112_0120ET`, the queue was empty). Copied atomically into `~/ippo_runs/code_fr9/indococo_ppo_bot/experiments/` and this tree. Validation in `/opt/dlami/nvme/st29_validate` (render script and checker in `/opt/dlami/nvme/st29_stage/`): the launcher-style render parses (tomllib), has no `@` placeholders, setter weights sum to 1.0, all seven fixed-opponent checkpoints exist (ST20r_final 2.0, FR4_final 0.816), epochs 1, policy_bf16 false, OPPCH 0.70, the merged reward differs from `st.toml` only in `demo.victim_punishment` (None -> 3.0) with flip_reset 70, `st.toml`/`st28.toml` are byte-identical to the copies the running ST28 loaded, and the only non-comment diffs from ST25's rendered `exp_ST25/train_st.toml` are `reward_config` plus run paths and start-dependent iterations/warmup/hold. The Rust load of `st28.toml` is already proven by ST28's start.

## ST28 results: ST27 league + demo penalty x3 (from ST25), not promoted (2026-11-12)

Finals done 2026-11-12 7:32 AM ET. Selected checkpoint `exp_ST28/checkpoints/1794472117` at 21138.5M (st_select_final: re-eval h2h 52.4% / Galactus 40.6%, score 0.4768). BESTF was st25_final for the whole run, so `PROMOTE.json` is scored against ST25 directly.

| Metric | ST28 | ST25 (BEST) | ST27 |
|---|---|---|---|
| h2h vs ST25 (500 g) | 51.4% (257-243) | — | 48.8% |
| FR4 (500 g) | 75.4 (377-123) | 78.4 | 73.0 |
| pool400 | 93.29 | 93.33 | 92.17 |
| bp5 | 72.04 | 69.21 | 69.37 |
| bp5 Ripple / Kira / Dice / Chronos / Galactus / Seer | 76.0 / 72.5 / 62.5 / 81.25 / 40.0 / 100 | 68.25 / 66.5 / 61.75 / 78.75 / 40.25 / 99.75 | 69.25 / 71.5 / 63.75 / 74.75 / 37.25 / 99.75 |
| Galactus (500 g) | 40.4 (202-298) | 40.8 | 38.8 |
| Megabyte (500 g, report-only) | 83.2 (416-84) | 84.0 | 85.2 |
| gen min / mean | 0.404 / 0.827 | 0.408 / 0.8132 | 0.388 / 0.809 |

Pool400 per-bot: 1v1.pt 84.5, 430M 88.25, Nexto 92.0, Necto 98.0, Element 99.5, Immortal 97.5. Demos per 200 kickoff games (cand/opp): vs ST25 76/64, vs FR4 10/88. Mids (10 x 200 g): vs ST25 0.415-0.54, FR4 0.74-0.805, Galactus 0.31-0.42, Megabyte 0.825-0.88. Gate vs ST25: h2h 51.4 < 52 and FR4 -3.0 (tolerance 1.0) fail; pool -0.04, bp5 +2.83, Galactus -0.4 pass. The penalty raised bp5 (Ripple +7.75, Kira +6, Chronos +2.5) and the panel mean, and did not move Galactus.

## ST28 / ST25 diagnostics (diag_gal, diag_fr4; 2026-11-12)

`~/ippo_runs/diag_gal/{st28_summary.txt, st28_fr4_summary.txt}` (200 g each, seeds 0-99 both sides, the same protocol and seeds as the ST25 files), CPU at nice 19, about 4 min total.

Galactus, ST28 vs ST25:
- Record 70-130 (35.0%) vs 77-123 (38.5%).
- Conceded within 3.5 s of a demo on us: 88/130 (68%) vs 76/123 (62%). Demos on us 127 vs 115 per 200 g, and we demo Galactus 20 vs 16 times. Win rate in games with a demo on us: 11.3% (106 games) vs 12.6% (95). In the other ST28 games it is about 62%.
- Aerial goals conceded: 21 (16%) vs 15 (12%). Kickoffs are not the issue vs Galactus: won 144 / lost 25 vs 148 / 30.
- One second before the demo (`demo_ctx.py`, the demos in each game's last 15 s): we are grounded 97% / 95%, goal-side 95% / 95%, a median 569 / 620 uu from our own goal line, with 91 / 93 boost. Galactus is 2516 / 2445 uu away, closing at 2069 / 2048 uu/s. 89% / 92% of these demos turn into a goal within 3.5 s.
- So the penalty did not teach the keeper to avoid the demo. It got demoed more, and the post-demo share rose.

FR4, ST28 vs ST25:
- Record 163-37 (81.5%) vs 154-46 (77.0%). The 500 g finals say the opposite (75.4 vs 78.4), so the FR4 gap is within noise at these sizes.
- Kickoffs lost: 68/200 (34%) vs 88/200 (44%). Win rate after a lost kickoff 0.75 vs 0.705, after a won kickoff 0.862 vs 0.833. Conceded within 15 s of a lost kickoff: 6 vs 12.
- Aerial goals conceded: 10 (27% of 37) vs 14 (30% of 46). Post-demo goals conceded: 14 vs 10.
- Upper bound for a perfect FR4 kickoff fix: about 0.44 x (0.833 - 0.705), roughly 5.6 pts vs FR4 alone. ST28 already loses fewer of them.

## ST30 (queued after ST29): real Galactus pre-demo states mixed with the demo_threat drill (revised after cross-exam) (2026-11-12)

**Revised 2026-11-12 ~12:15 PM ET after the three-way cross-exam (below), before ST30 started.** The total demo mass stays 0.15, but it is now split into 0.05 of ST25's synthetic `demo_threat` drill (the exact ST25 entry, `distance = [1800.0, 3000.0]`) and 0.10 `replay` over a broader bank, `/home/ubuntu/ippo_runs/st30_snap/gal_demo_v2.f32`. Everything else is ST25's: kickoff 0.315, random 0.105+0.105, fr7 replay 0.175 and aerial_defense 0.15, summing to 1.0. Both templates changed the same way (`train_st30.toml`, `train_st30p.toml`). The original 0.15-replay text below is kept as history.

`gal_demo_v2.f32` has 2073 snapshots: the original 1382 (0.75/1.0/1.5 s before the demo, ST25+ST28) plus 691 early-window states (1/3 of the bank) taken 2.0/2.5/3.0 s before Galactus demoed ST25. They come from `capture_gal_demos_early.py`, which is `capture_gal_demos.py` with LAGS (240, 300, 360) and a 600-entry ring. It ran on st25_final vs Galactus with new seeds 3000-3399 (800 games), disjoint from the earlier capture seeds and the diag seeds 0-99. The filter is the same: our car within 3000 uu of our own goal line, which kept 793 of 1407 raw records. Those were subsampled round-robin over events to 691. Records by lag: 90: 461, 120: 460, 180: 461, 240: 315, 300: 266, 360: 110. The bank covers 792 distinct demo events (472 original + 320 early). Early states: 84.7% conceded within 3.5 s of the demo (the original states: 85.7%), 81% grounded (90%), median 1253 uu from our goal line (596), median boost 90 (93). Validation: all floats finite, rotations orthonormal (error 4.8e-7, det 1), ball and cars in the field, our car on our own half in every record. Metadata is in `st30_snap/gal_demo_v2.json`, sha256 5d47c338...; scripts are in `/opt/dlami/nvme/st30v2_stage/`. The original `gal_demo.f32` is unchanged. Car position/velocity noise beyond the replay setter's existing noise would need a code change (only the ball is noised by the setter's options), so it was not done. Mirroring already exists.

Validation of the revision (`/opt/dlami/nvme/st30v2_validate`):
- `render_v2.sh` renders both branches the way st_launch.sh does: non-promote gives `train_st30.toml`, promote gives `train_st30p.toml`.
- `check_v2.py` checks the setter list is exactly [kickoff .315, random .105, random .105, replay .175, aerial_defense .15, demo_threat .05 @ 1800-3000, replay .10 v2] with sum 1.0, and that the league, the reward diff and flip_reset 70 are unchanged.
- The non-comment diffs from `exp_ST25/train_st.toml` and `exp_ST29/train_st.toml` are only demo_threat 0.15 -> 0.05, the added replay 0.10 entry, run paths and the start-dependent iterations/warmup/hold.
- `envtest_v2.sh`: the start-point and template logic is unchanged.
- `rates` smoke (9d4b2a6, INDOCOCO_OBS_EXT=1, from ST25, self-play, nice 19): no panics on either rendered mix or on the v2 bank alone. Episode shares at 240k steps: kickoff .305, random .194, replay .305 (expected .275), aerial_defense .152, demo_threat .044 (expected .05). The v2 bank alone gives 69 demo events per 40k car steps, vs 56 for v1 and 29 for `demo_threat` alone.

### Cross-exam (Nov 12)

Per the user's rule, three agents reviewed ST30 before launch: Discord (read-only), outside research and code. The verdict was CHANGE, keeping one main idea: real pre-demo states.
- **Discord.** Replay or state-setter starts from real game states are standard practice, but some people (e.g. Rolv) saw only marginal gains from them. Demo-victim penalties were reported to fail or to derp bots. Mirroring is recommended. Nobody has validated what size a small state bank can be before the bot memorizes it.
- **Research.** Salimans & Chen (2018), Backplay and Prioritized Level Replay all say to mix replay starts with normal starts, not replace them, and to avoid a narrow bank the policy can memorize. Opti keeps its general setters alongside demo replays. Zero-sum demo rewards are fine in principle, but our ST28 victim penalty failed. The research review recommended keeping some synthetic drill, mirroring and jittering the states, and adding states from 2-3 s before the demo.
- **Code.** The config is clean: one change, the replay file decodes correctly (57 floats per record), the general fr7 replay is intact, and ST30 starts from ST25 unless ST29 promotes. Gaps it found: the bank had only 472 distinct demo events; the learner is the victim against Galactus in only about 1.9% of starts (Galactus about 25.8% of iterations x the 0.15 entry x half not mirrored); and `st_promote.py` uses a Galactus tolerance of 0.08, not the agreed 0.04. That last one is not changed here (it also scores ST29's finals), so the Galactus gate is checked by hand.
- **Decision.** 0.05 synthetic `demo_threat` + 0.10 replay over `gal_demo_v2.f32`. The v2 bank adds the 2.0-3.0 s early-window states, raising distinct events from 472 to 792.

ST30 = BEST's recipe with one change: the `demo_threat` setter (0.15 of starts, @ 1800-3000 uu) is replaced by a `replay` setter at the same 0.15 over `/home/ubuntu/ippo_runs/st30_snap/gal_demo.f32`. That file holds 1382 real 1v1 states recorded 0.75 / 1.0 / 1.5 s before Galactus demoed our bot near our goal. Everything else is unchanged: kickoff 0.315, random 0.105+0.105, fr7 replay 0.175, aerial_defense 0.15, the ST25 league (ST20r_final 2.0, FR4_final 0.816, ST13-16/HUNT 0.816, Galactus 6.429, Megabyte 2.0, Ripple 1.286, OPPCH 0.70), 1 PPO epoch, policy bf16 off, flip_reset 70, CHUNK 100M, binary `9d4b2a6`.

Base follows the start point, so ST30 is always one change from the recipe of the checkpoint it starts from:
- If ST29 does not promote (the default), BESTF is st25_final. ST30 starts from `exp_ST25/checkpoints/1794413355` with `train_st30.toml` = ST25 (`reward_config = st.toml`).
- If ST29 promotes, BESTF is st29_final. ST30 starts from ST29's selected final with `train_st30p.toml` = ST29 (`reward_config = st28.toml`, victim_punishment 3.0).

`st_ST30.env` holds the ST29 start-point rule and also picks the template. It writes the choice to `exp_ST30/TRAIN_TMPL` on the fresh start and reuses it on resumes. ST28 gave no evidence that the penalty helps Galactus (it raised bp5 and the panel mean, and lowered h2h and FR4), so it stays out of ST30 unless ST29 earns it by promoting.

Why this change:
- Galactus is the gen-panel minimum (0.408 BEST, 0.404 ST28) and the opponent that matters most. Demos are how it scores: 62-68% of its goals come within 3.5 s of a demo on us. We win about 12% of games in which it demos us and about 62% of the rest.
- The measured situation is specific. We are a grounded keeper about 600 uu from our own goal line with high boost, and Galactus closes from about 2.5k uu at about 2050 uu/s.
- `demo_threat` (setters.rs) never reproduces it. It puts the target 1000-4000 uu from midfield (at least 1120 uu from its goal line), puts a static ball anywhere on the field, aims the attacker from the midfield side, and has no parameter for any of that.
- ST25's retune of that drill did not lower the post-demo share (59% -> 62%), and ST28's reward lever did not either (62% -> 68%). A targeted setter for a measured failure mode is what has worked before (ST19 aerial_defense: aerial goals against 55 -> 24). Replaying the exact states gets the true geometry (ball, both cars, velocities, boost, jump state) with no code change or new binary.

How the states were made (`/opt/dlami/nvme/st30_stage/`):
- `capture_gal_demos.py` plays the diag.py protocol against the Python Galactus: 400 seeds (1000-1399, 800 games) with st25_final and 200 seeds (2000-2199, 400 games) with st28_final, disjoint from the diag seeds 0-99. Every step it keeps the full state in the binary snapshot layout (`SNAPSHOT_LEN` 57, rotation columns forward/right/up = rlgym `rotation_mtx[:, 0..3]`, blue car first). When Galactus demos us (deduped >400 ticks), it saves the states 90 / 120 / 180 ticks earlier in which neither car is demoed.
- This yields 1887 records (1248 + 639). For ST25, the post-demo goal rate depends on our distance to our own goal line: under 1500 uu 802 records, 89.9% conceded within 3.5 s; 1500-3000 uu 84 records, 53.6%; 3000-6000 uu 61 records, 3.3%; over 6000 uu 301 records, 1.0%.
- `build_snap.py` keeps the records under 3000 uu: 886 + 496 = 1382. Of these, 85.7% were followed by a goal within 3.5 s, 90% have us grounded, the median is 596 uu from our goal line, and our median boost is 93. Metadata is in `st30_snap/gal_demo.json`. The f32 file (315 KB) is on the box only.
- The replay setter mirrors half the starts with the cars swapped and adds 30 uu / 50 uu/s noise, so the learner is the keeper in about half of them and the attacker in the rest.

Limitations: in training, the attacking car is driven by whichever opponent was sampled (Galactus is 25.8% of iterations, self-play 30%), not always by Galactus, so the approach momentum is real but the follow-through varies. The 0.15 replay entry shares the `replay` metric label with the 0.175 normal-play replay. The midfield synthetic demo drill goes away. The evidence says it was not what helped ST25: that gain came with fewer aerial goals, while the demo share stayed flat.

Alternatives considered and not chosen:
- An FR4 kickoff drill. The only kickoff setter is the generic one, already 31.5% of starts. An FR4-specific kickoff needs code, the upper bound is about 5.6 pts vs FR4 alone, and ST28 already loses fewer FR4 kickoffs (34% vs 44%).
- More aerial_defense. FR4 aerial goals are 10-14 per 200 g, and the setter exists at 0.15.
- The demo penalty, tested by ST28 and ST29.
- A code change to demo_threat to place the target in the net. That needs a new binary, and replay gets the measured geometry without one.

Read ST30 against ST25 (or ST29 if it promoted). Success: Galactus final at least 44.8 (ST25 + 4, about 2 SE at 500 g) with FR4/pool/bp5 inside the gate. On a diag_gal rerun, the post-demo share of Galactus goals should be clearly below 62% and demos on us clearly below 115 per 200 g. Watch FR4 and pool for regressions, and touches/possession for passivity.

Validation (`/opt/dlami/nvme/st30_validate`, scripts in `/opt/dlami/nvme/st30_stage/`):
- `render.sh` renders both templates the way st_launch.sh does, sourcing `st_ST30.env` under `bash -u` with a fake R_.
- `check.py`: both renders parse (tomllib), have no `@` placeholders, setter weights sum to 1.0 with no demo_threat and two replay entries (0.175 fr7, 0.15 gal_demo), all seven fixed-opponent checkpoints exist (ST20r 2.0, FR4 0.816), the external weights are as above, epochs 1, policy_bf16 false and OPPCH 0.70.
- Merged reward vs `st.toml`: no diff for `train_st30.toml`; for `train_st30p.toml`, only `demo.victim_punishment` (None -> 3.0); flip_reset 70 in both. `st.toml`/`st28.toml` are byte-identical to the copies ST25/ST29 loaded.
- The only non-comment diffs from `exp_ST25/train_st.toml` and `exp_ST29/train_st.toml` are the setter swap, run paths and the start-dependent iterations/warmup/hold.
- Snapshot file: 1382 x 57 finite floats, rotation matrices orthonormal (error 5e-7, det 1), positions on the field, boost 0-100.
- `envtest.sh` covers fresh/not-promoted (START_CK -> ST25 checkpoint, START cleared, `train_st30.toml`), resume (unchanged, template kept even if BESTF changes) and fresh/promoted (`train_st30p.toml`, START_CK unchanged).
- `indococo-train-rip-9d4b2a6 rates` (40k steps, 8 threads, nice 19, from `exp_ST25/checkpoints/1794413355`, self-play) ran with no panics on the full ST30 mix (208 episodes, all setter kinds fired). The drill alone gave 56 demo events (31 demos + 25 demoed) per 40k car steps, vs 29 for `demo_threat` @ 1800-3000 alone.

Deployed atomically into `~/ippo_runs/code_fr9/indococo_ppo_bot/experiments/` (the launcher's `C`, copied into `exp_ST30/cfg` at start) and this tree. The snapshot was copied atomically to `~/ippo_runs/st30_snap/`. Queued as `ST30 ST30` in `~/ippo_runs/ST_QUEUE` on 2026-11-12 8:23 AM ET (backup `ST_QUEUE.bak_pre_st30_20261112_0823ET`, the queue was empty).

ST29 health check (2026-11-12 8:10 AM ET): ST29 started 7:33:59 AM ET from `exp_ST25/checkpoints/1794413355` (start-point rule logged in `exp_ST29/logs/train.log`) under launcher PID 244933. The 0% GPU readings around 8:07 AM were the first 100M chunk boundary, not a stall. The trainer saved `exp_ST29/checkpoints/1794488837` at 8:07 AM and exited normally, and the launcher was running the CPU mid evals. First mid (20837.9M, 200 g): vs ST25 0.425, FR4 0.735, Galactus 0.355, Megabyte 0.84. Training resumed after the evals.

## ST29 results: ST25 league + demo penalty x3 (from ST25), not promoted (2026-11-12)

Finals done 2026-11-12 1:48 PM ET. ST29 = ST25's recipe with one change, `demo.victim_punishment` 1.0 -> 3.0 (`st28.toml`, the ST28 reward), started from ST25's `exp_ST25/checkpoints/1794413355` (20727.5M -> 21727.7M). Selected checkpoint `exp_ST29/checkpoints/1794493010` at 21038.3M (st_select_final re-eval of the top 3 by h2h_200: h2h 49.0% / Galactus 40.0%, score 0.4540; the 21238.7M chunk scored 0.4528). BESTF was st25_final for the whole run, so `PROMOTE.json` is scored against ST25 directly.

| Metric | ST29 | ST25 (BEST) | ST28 |
|---|---|---|---|
| h2h vs ST25 (500 g) | 48.4% (242-258) | — | 51.4% |
| FR4 (500 g) | 77.0 (385-115) | 78.4 | 75.4 |
| pool400 | 93.46 | 93.33 | 93.29 |
| bp5 | 69.42 | 69.21 | 72.04 |
| bp5 Ripple / Kira / Dice / Chronos / Galactus / Seer | 68.75 / 68.0 / 60.75 / 78.25 / 40.75 / 100 | 68.25 / 66.5 / 61.75 / 78.75 / 40.25 / 99.75 | 76.0 / 72.5 / 62.5 / 81.25 / 40.0 / 100 |
| Galactus (500 g) | 39.4 (197-303) | 40.8 | 40.4 |
| Megabyte (500 g, report-only) | 84.2 (421-79) | 84.0 | 83.2 |
| gen min / mean | 0.394 / 0.8133 | 0.408 / 0.8132 | 0.404 / 0.827 |

Pool400 per-bot: 1v1.pt 83.0, 430M 87.5, Nexto 95.25, Necto 98.0, Element 98.75, Immortal 98.25. Demos per 200 kickoff games (cand/opp): vs ST25 56/70, vs FR4 17/104. Mids (10 x 200 g, 20837.9M-21727.7M): vs ST25 0.38-0.52, FR4 0.71-0.81, Galactus 0.355-0.46, Megabyte 0.785-0.88. Gate vs ST25: h2h 48.4 < 52 and FR4 -1.4 (tolerance 1.0) fail; pool +0.13, bp5 +0.21 and Galactus -1.4 (within the agreed 4) pass. Not promoted. BEST stays ST25.

Diagnostics (`~/ippo_runs/diag_gal/{st29_summary.txt, st29_fr4_summary.txt}`, 200 g each, seeds 0-99 both sides, same protocol as ST25/ST28, CPU at nice 19):
- Galactus: 70-130 (35.0%; ST25 38.5%, ST28 35.0%). Conceded within 3.5 s of a demo on us: 74/130 (57%; ST25 62%, ST28 68%). Demos on us 121 per 200 g (ST25 115, ST28 127), we demo Galactus 9 (16, 20). Win rate in games with a demo on us 14.7% (95 games). Aerial goals conceded 28 (22%; ST25 15, ST28 21), out of position (ball-side) 16 (12%). Kickoffs won 152 / lost 20.
- FR4: 159-41 (79.5%; ST25 77.0%, ST28 81.5%). Conceded: aerial 13 (32%), out of position 9 (22%), own touch last 6 (15%), post-demo 6 (15%), goal-side near-ball whiff 4, goal-side far 3. Kickoffs lost 72/200 (36%; ST25 44%, ST28 34%).

Verdict: the demo victim penalty failed twice. On ST27's league (ST28) it raised the post-demo share; on ST25's league (ST29) it lowered the share a little (62% -> 57%, about 1 SE at 123-130 goals) without fewer demos on us (121 vs 115), and Galactus moved -1.4 at 500 g. Neither run got through the gate. The penalty is dropped from the recipe. ST30 (real Galactus pre-demo replay states, reward `st.toml`) is the next demo lever.

## ST31 (queued after ST30): replay over real pre-concede states from six opponents (2026-11-12)

ST31 is the start point's own recipe with one change. 0.075 of the 0.175 fr7 normal-play `replay` moves to a `replay` setter over `~/ippo_runs/st31_snap/preconcede_v2.f32`, so fr7 keeps 0.10 and the total real-play replay mass stays 0.175. The weight is a start weight, not step-weighted. Everything else is unchanged:
- kickoff .315, random .105 + .105, aerial_defense .15
- demo_threat .15 at 1800-3000 uu (ST25 base), or ST30's .05 demo_threat + .10 gal_demo_v2 replay (ST30 base)
- reward `st.toml` (normal goal/concede rewards, flip_reset 70)
- league (FR4 0.816, ST13-16/HUNT 0.816, ST20r 2.0 via EXTRA_OPPS, Galactus 6.429, Megabyte 2.0, Ripple 1.286), OPPCH 0.70
- 1 epoch, policy_bf16 off, TPI 300k, MB 100k, LR 5e-5, ENT 0.016, gamma 0.998, CHUNK 100M, binary `9d4b2a6`

Rendered non-comment diff vs ST25's `exp_ST25/train_st.toml`, besides run paths and start-dependent iterations/warmup/hold:
```
 [[state_setters]]
 kind = "replay"
-weight = 0.175
+weight = 0.10
 path = "/home/ubuntu/ippo_runs/fr7_snap/train.f32"
+[[state_setters]]
+kind = "replay"
+weight = 0.075
+path = "/home/ubuntu/ippo_runs/st31_snap/preconcede_v2.f32"
```
The ST30-promoted template (`train_st31p.toml`) has the same diff against `exp_ST30/train_st.toml`.

Why:
- Targeted setters are the only lever that has moved Galactus. League share bumps (ST27), the demo penalty (ST28, ST29) and dropping ST20r (ST26) did not.
- After demos, ordinary defense is the biggest failure against every style. On diag, aerial and out-of-position goals were 32% / 22% of FR4's goals against ST29, and 22% / 12% of Galactus's.
- In the capture games, ST25 conceded these goals (non-demo, non-kickoff) at about 0.15-0.30 per game against every opponent:

  | Opponent | Non-demo goals against per game |
  |---|---|
  | FR4 | 0.19 |
  | Galactus | 0.25 |
  | Dice | 0.30 |
  | Kira | 0.27 |
  | Ripple | 0.19 |
  | Chronos | 0.15 |

- Goals within 3.5 s of a demo on us are excluded (that is ST30's lever), so ST31 does not depend on how ST30 turns out.

Bank v2 (`tools/st31/build_bank_v2.py`, meta `preconcede_v2.json`, sha256 892714d7…1207). Capture: ST25 vs FR4, Galactus, Dice, Kira, Ripple and Chronos, both sides per seed, with the diag protocol (`tools/st31/capture_preconcede*.py`).
- **v1 windows:** 1.5 / 2.5 / 3.5 s before the goal, seeds 5000-8549.
- **v2 windows:** 1.5 / 2.25 / 3.0 / 3.75 / 4.5 s, seeds 10000-13549.
- **Seed separation:** disjoint from diag 0-99, ST30's 1000-3399 and the finals seeds.
- **Captured:** 9669 records from 2568 goals.

Unsaveable filter (ball-only ballistics, no bounces or walls): a record is dropped if the ball is within 300 uu of our goal line, or if it is projected to cross the line inside the mouth (|x| < 893, z < 643) within 1.0 s while our car is not goal-side or is more than 2300 uu/s × t + 150 uu from the crossing point. This dropped 255 records:
- 226 with the ball near the line
- 25 projected in with our car not goal-side
- 4 projected in with our car out of reach

Dropped per window:

| Window | Dropped |
|---|---|
| 1.5 s | 126 / 2522 |
| 2.25 s | 35 / 1201 |
| 2.5 s | 23 / 1214 |
| 3.0 s | 23 / 1178 |
| 3.5 s | 20 / 1202 |
| 3.75 s | 12 / 1169 |
| 4.5 s | 16 / 1183 |

Opponent mix: each opponent's base share is its non-demo goals against per game, which does not depend on how many games we captured against it. Shares have a soft floor of 10%, Galactus is set to 25%, and the rest are rescaled to 75%. The bank is resampled to the 9414 kept records, round-robin over goals; an opponent with too few records is duplicated.

| Opponent | Share | Records (duplicates) | Distinct goals |
|---|---|---|---|
| FR4 | 13.1% | 1233 (0) | 606 |
| Galactus | 25.0% | 2354 (183) | 591 |
| Dice | 20.3% | 1911 (186) | 463 |
| Kira | 18.25% | 1718 (90) | 422 |
| Ripple | 12.8% | 1207 (289) | 276 |
| Chronos | 10.5% | 992 (295) | 184 |

The final bank has 9415 snapshots (8372 unique) from 2542 distinct goals. Per window:

| Window | Snapshots |
|---|---|
| 1.5 s | 2407 |
| 2.25 s | 1134 |
| 2.5 s | 1266 |
| 3.0 s | 1132 |
| 3.5 s | 1221 |
| 3.75 s | 1134 |
| 4.5 s | 1121 |

At record time:
- 44% of the goals were aerial
- our car was goal-side 45% and grounded 49%
- median 4162 uu from our goal line, median boost 29

Validation passed:
- values finite, rotations orthonormal, ball and cars in the field, boost 0-100
- every record joins to a lost, non-demo, non-kickoff game in its capture's `games.json`

Not done:
- Boost randomization: the `Replay` setter only has `path`, `pos_noise` and `vel_noise` (`deny_unknown_fields`), so it would need Rust.
- Car jitter: needs code.
- The setter keeps its default ball noise (pos 30, vel 50) and 50% mirror.

Start point: `st_ST31.env` mirrors `st_ST30.env`. On a fresh start it uses BEST's `FINAL_CKPT`:
- If ST30 promotes (BESTF=st30_final), ST31 starts from ST30's selected checkpoint with `train_st31p.toml`.
- Otherwise it starts from `exp_ST25/checkpoints/1794413355` (20727.5M) with `train_st31.toml`.

The template choice is written to `exp_ST31/TRAIN_TMPL` and reused on resumes.

Validation (`/opt/dlami/nvme/st31_validate`, scripts in `tools/st31/`):
- Both branches render. `check.py` passes: setter sums 1.0, the bank exists, seven fixed opponents exist, `st.toml` is byte-identical to ST25's/ST30's, flip_reset is 70, epochs 1, bf16 off, OPPCH 0.70.
- `envtest.sh` passes all four cases: fresh not promoted gives ck25 + st31; resume keeps everything; resume with a changed BESTF keeps the template; fresh promoted gives ck30 + st31p.
- `rates` (INDOCOCO_OBS_EXT=1, from ST25, self-play, nice 19) shows no panics.

Measured dose of the new setter: it was relabelled `reset_replay` (identical code, separate label) in a measurement-only copy, 240k steps:

| Branch | Share of episodes (weight 0.075) | Share of training steps |
|---|---|---|
| ST25 base | 6.7% | 3.9% |
| ST30 base | 6.8% | 4.7% |

The bank alone runs 143.6 car-steps per episode (279 episodes / 40k steps).

Success bar (500-game finals vs BEST):
- Required: pass the gate (h2h ≥ 52; FR4, pool and bp5 within 1; Galactus within 4, checked by hand because `st_promote.py` allows 8), and Galactus does not drop.
- Plus one of: gen-panel mean ≥ 0.823, FR4 ≥ 80.4, or the bp5 Dice/Kira/Ripple mean +3.
- A diag rerun should show non-demo goals conceded per 200 g down at least 20%: vs FR4 36 → 29 or fewer, vs Galactus 47 → 38 or fewer.

Queued 2026-11-12 4:10 PM ET as `ST31 ST31` in `~/ippo_runs/ST_QUEUE`. The queue was empty before; backup `ST_QUEUE.bak_pre_st31_20261112_1610ET`.

### Cross-exam (Nov 12)
- **Code: GO.** No bugs. 0.3% of starts end instantly. The dose is about 3% of steps (measured above at 3.9-4.7% with the v2 weights). Side handling is verified: the mirror swaps cars, so either side defends. One doc nit, now fixed: the env header listed only seeds 5000-6549.
- **Research: CHANGE.**
  - Mix, don't replace, and keep general replay at 0.10 or more.
  - No step-weighting.
  - Filter hopeless starts, per Florensa et al. (reverse curriculum), PLR (prioritized level replay) and AuxSS (auxiliary start states).
  - Add earlier windows.
  - Mildly upsample Galactus; don't balance uniformly.
- **Discord: GO WITH CHANGES.**
  - Rolv (May 2023): "not interested in giving bots states where they are guaranteed to concede"; give states from before the shot.
  - Nexto spent about 4% of starts on goalie drills.
  - Dilution means setters matter less than expected.
  - Keep the normal concede rewards.
- **Applied:** fr7 0.10 + bank 0.075, the unsaveable filter, windows out to 4.5 s, mix by concede rate with a 10% floor and Galactus 25%, rewards unchanged. The v1 draft (fr7 0.075 + v1 bank 0.10) is kept in `/opt/dlami/nvme/st31_stage/v1_draft/`.

## ST32 Cross-exam: recoverable `demo_threat`, and the Galactus gate at 4 points (2026-11-13)

ST30 (`gal_demo_v2.f32` pre-demo replay + synthetic `demo_threat`) did not move Galactus: 36.2 vs ST25's 40.8, and the post-demo concede share stayed 62% (76/123). The three reviews agree on why, and on what not to change.

### The three reviews

- **Discord (read-only).** Rolv, on replay setters: states where the bot is already going to concede are not a useful start; give the situation from before the outcome, when there is still a play. That is the ST30 bank. 76/76 post-demo concedes land within 3 s (median 0.67 s), so those snapshots are a decided demo, not a decision. SoldierDoge, on shadow defense and gamma: the keeper has to be in a state it can actually shadow and recover from. Stretching gamma, or paying a victim penalty on top of a broken spawn, does not create that state. ST28 and ST29 already failed the victim penalty on both leagues, and ST25's gamma (0.998) stays. Aech, on setters and entropy: the missing piece is the setter. Entropy was already moved (ST7, and ST25 holds ENT 0.016); another entropy bump does not teach a dodge the drill never shows.
- **Outside research.** Unsupervised environment design scores a start by learnability `p(1-p)`: a start the policy always fails (`p≈0`) or always solves teaches nothing. ST30's pre-demo bank is the `p≈0` case (the demo is already the goal). A recoverable threat, where dodging or clearing succeeds and freezing concedes, sits where `p(1-p)` is large. Mix it into the normal starts. Do not replace them, and do not go back to a victim penalty.
- **Code / ST30 `diag_gal`.** The 62% share is the same number ST25 already had (76/123). Real Galactus victims are a median 547 uu from their goal line (p25 222 uu), about 96% grounded and goal-side, and Galactus closes at a median 2066 uu/s (p25 1962). The pre-ST32 `DemoThreat::apply` did not build that state. Target `y` was hardcoded `1000..4000`, so the keeper was never closer than 1120 uu to the goal line. The attacker was placed on `normalize(target_pos)`, the single ray from midfield. The ball was static (`z=100`, `ball_dist` 1000–3000), so getting demoed in the drill did not put a shot on net 0.67 s later. `attacker_speed` was then `.max(2200.0)`, above the speed Galactus actually arrives at.

What the reviews rule out: another pre-demo replay bank, a third victim-penalty run, a gamma change, an entropy change, and any cut into the normal-play / kickoff majority. What they leave: ST25's reward, PPO and league, with `demo_threat` rebuilt so the threat is recoverable.

### Design

`train_st32.toml` is `train_st25.toml` with one setter change. `demo_threat` stays at weight 0.15. Kickoff 0.315, random 0.105+0.105, replay 0.175 and aerial_defense 0.15 are unchanged, so normal play is still the majority. Reward `st.toml` (flip_reset 70), OPPCH 0.70, 1 epoch, TPI 300k, MB 100k, LR 5e-5, ENT 0.016, gamma 0.998, the ST25 league (ST20r 2.0, FR4 0.816, Galactus 6.429, Megabyte 2.0, Ripple 1.286).

The new drill (`src/setters.rs`, optional fields, `#[serde(default)]`, so every existing `train_st*.toml` still parses and the legacy path is the old function):

| Field | ST32 value | What it fixes |
|---|---|---|
| `target_goal_dist` | `[250.0, 900.0]` | Keeper on its own goal line (lateral `x` in ±900, grounded, facing the ball, boost 50–100). Real median is 547 uu. |
| `dist_range` | `[1800.0, 3200.0]` | Alias of `distance`. Approach is a ±55° cone around defender-to-midfield, clamped inside the field, instead of the midfield ray. At 1950–2150 uu/s that is about 0.9–1.6 s to react. |
| `attacker_speed_range` | `[1950.0, 2150.0]` | No `.max(2200.0)`. An explicit `attacker_speed` whose top is at or below 2200 is also used as written. |
| `ball_threat` | `true` (default `false`) | Ball 1800–3200 uu from the defended goal, horizontal speed clamped to 900–1450 uu/s from a 1.05–1.95 s window (a 3200 uu ball still arrives in ~2.2 s, not 3.5 s), small positive `z`. Aimed into the mouth. The keeper is goal-side of the ball, so a dodge or jump can clear it, and a demo leaves a shot that scores. |

`st_ST32.env` follows `st_ST31.env` for the start point. Fresh start reads `$BESTF/FINAL_CKPT`. `BESTF=st31_final` selects `train_st32p.toml` (ST31's template, including the 0.075 `preconcede_v2` replay, plus this drill). Otherwise `train_st32.toml` (ST25). The choice is stored in `exp_ST32/TRAIN_TMPL` and reused on resume.

`st_promote.py` now gates Galactus at `gc >= gb - 0.04` (docstring and the check). The absolute floor stays 0.27. ST30 and ST31 called the 4-point rule by hand because the script allowed 8; from ST32 the script is the rule.

Binary, so a rebuild cannot replace the one ST31 is running: `B0=/opt/dlami/nvme/ippo_bins/indococo-train-st32`. `st_launch.sh` copies `B0` into `exp_$RUN/indococo-train` at start. `BIN` is read before the env file is sourced; the env file sets `B0` itself.

```sh
cd /home/ubuntu/indonesian_coconut/indococo_ppo_bot
cargo build --release --features torch,ripple --bin indococo-train
install -m 755 target/release/indococo-train /opt/dlami/nvme/ippo_bins/indococo-train-st32
```

Read ST32 against ST25, or against ST31 if that run promotes. Success: the automatic gate (h2h ≥ 52, FR4 / pool / bp5 within tolerance, Galactus within 4 points and at least the 0.27 floor), and on a `diag_gal` rerun the post-demo share of Galactus goals below the 62% (76/123) that ST25 and ST30 both posted. The reaction window is the thing to watch: if the bot never dodges, the ball speed or the cone is still too tight; if it always dodges and Galactus does not move, the drill is too easy and the live demo is still something else.

## ST31 results: pre-concede replay, not promoted (2026-11-13)

ST31 (ST25's recipe; 0.075 of the 0.175 fr7 replay moved to `replay` over `preconcede_v2.f32`, from ST25) finished 2026-11-13 3:29 AM ET. Selected checkpoint 21338.9M (`exp_ST31/checkpoints/1794548118`). It fails the gate on h2h (48.8 < 52), FR4 (-5.0) and Galactus (-1.2), so it was not promoted. ST30 (pre-demo replay) is in the table for reference. It was not promoted on Nov 12 (Galactus -4.6, a hand override of the 0.08 script tolerance).

| Metric | ST31 | ST30 | ST25 (BEST) |
|---|---|---|---|
| h2h vs ST25 (500 g) | 48.8% | 56.0% | — |
| FR4 | 73.4 | 77.4 | 78.4 |
| pool400 | 93.29 | 93.08 | 93.33 |
| bp5 | 69.37 | 70.25 | 69.21 |
| bp5 Dice / Kira / Ripple / Chronos | 58.75 / 72.0 / 68.0 / 80.75 | 62.5 / 70.0 / 69.0 / 84.0 | 61.75 / 66.5 / 68.25 / 78.75 |
| Galactus (500 g) | 39.6 | 36.2 | 40.8 |
| Megabyte | 86.8 | 82.2 | 84.0 |
| gen min / mean | 0.396 / 0.8155 | 0.362 / 0.8166 | 0.408 / 0.8132 |
| demos in h2h vs ST25 (against / by us, 200 g) | 51 / 65 | 52 / 63 | — |
| demos vs FR4 (against / by us, 200 g) | 16 / 100 | 25 / 110 | 13 / 99 |

`diag_gal` on the selected final (200 g, seeds 0-99 both sides, `~/ippo_runs/diag_gal/st31_*`):

| vs Galactus (200 g) | ST31 | ST30 | ST25 |
|---|---|---|---|
| decisive wr | 0.370 | 0.385 | 0.385 |
| goals conceded | 126 | 123 | 123 |
| conceded within 3.5 s of a demo on us | 87 (69%) | 76 (62%) | 76 (62%) |
| non-demo, non-kickoff conceded | 38 | 47 | 47 |
| aerial (z > 300) conceded | 17 | 20 | 15 |
| out of position (ball-side) conceded | 16 | 18 | 21 |
| demos on us / by us | 136 / 13 | 112 / 15 | 115 / 16 |
| games with a demo on us: count, wr | 104, 0.087 | 93, 0.086 | 95, 0.126 |
| wr by first-goal time 0-6 / 6-15 / 15-30 / 30-60 s | .86 / .50 / .28 / .31 | 1.0 / .65 / .25 / .19 | 1.0 / .43 / .32 / .38 |

| vs FR4 (200 g, `diag_fr4.py`) | ST31 | ST25 |
|---|---|---|
| decisive wr | 0.720 | 0.770 |
| goals conceded | 56 | 46 |
| aerial conceded | 25 (45%) | 14 (30%) |
| out of position conceded | 8 | 14 |
| post-demo conceded | 11 | 10 |

The "late-game collapse" is the demo problem. Games are first goal wins, so a long game is one where Galactus has had more time to land a demo (`diag_gal/st33_late.py`):

| first-goal time | ST25 wr (no demo on us / demo on us) | ST30 | ST31 |
|---|---|---|---|
| 0-15 s | 0.64 / 0.12 | 0.78 / 0.21 | 0.71 / 0.11 |
| 15-30 s | 0.58 / 0.08 | 0.52 / 0.04 | 0.72 / 0.04 |
| 30+ s | 0.69 / 0.21 | 0.40 / 0.12 | 0.50 / 0.17 |

Without a demo on us we win 50-72% at every length. With one we win 4-21%. Our boost at Galactus's last touch before a goal is high (ST31 mean 60), so a late-game or low-boost setter has no target.

Reading: the pre-concede bank did what it was aimed at against Galactus: non-demo concedes fell 47 to 38 (-19%, just short of the -20% bar). But it gave the demos back, and more: post-demo concedes rose 76 to 87 and demos on us 115 to 136. Against FR4 it was worse, with aerial concedes up from 14 to 25 and FR4 down 5 points. With ST26-ST31, every Galactus lever that did not change what happens in the demo window has left the post-demo share at 57-69%.

## ST32 results: recoverable `demo_threat`, not promoted (user declined) (2026-11-13)

ST32 (ST25 recipe with the recoverable `demo_threat` drill: `target_goal_dist`, `attacker_speed_range`, `ball_threat`; binary `indococo-train-st32`, from ST25) finished 2026-11-13 9:47 AM ET. Selected (keep-best) checkpoint 21238.7M (`exp_ST32/checkpoints/1794568806`). It passed the automatic gate (h2h 52.6 >= 52; FR4, pool and bp5 within tolerance; Galactus 39.0 within 4 of 40.8), but **the user declined promotion at 10:12 AM ET, so BEST stays ST25** (`st25_final`, `exp_ST25/checkpoints/1794413355`). As with ST30, `st32_final/PROMOTE.json` was set to `promote=false` with `auto_promote: true` and an `override` note; the script's output is kept as `st32_final/PROMOTE.auto.json`. That keeps the launcher's newest-`promote=true` fallback on st25_final.

| Metric | ST32 | ST31 | ST25 (BEST) |
|---|---|---|---|
| h2h vs ST25 (500 g) | 52.6% | 48.8% | — |
| FR4 | 78.8 | 73.4 | 78.4 |
| pool400 | 93.54 | 93.29 | 93.33 |
| bp5 | 70.29 | 69.37 | 69.21 |
| bp5 Dice / Kira / Ripple / Chronos | 66.25 / 74.5 / 66.0 / 74.5 | 58.75 / 72.0 / 68.0 / 80.75 | 61.75 / 66.5 / 68.25 / 78.75 |
| Galactus (500 g) | 39.0 | 39.6 | 40.8 |
| Megabyte (report-only) | 82.8 | 86.8 | 84.0 |
| gen min / mean | 0.390 / 0.8179 | 0.396 / 0.8155 | 0.408 / 0.8132 |
| demos in h2h vs ST25 (against / by us, 200 g) | 50 / 62 | 51 / 65 | — |
| demos vs FR4 (against / by us, 200 g) | 8 / 123 | 16 / 100 | 13 / 99 |

Mid evals (200 g) were noisy: h2h vs ST25 0.44-0.52 and Galactus 0.34-0.45, with no trend across the 1000M. Galactus is still the weakest gen-panel slot. `diag_gal` has not been run on ST32.

Because ST32 auto-promoted, the launcher started ST33 at 9:49 AM ET from ST32's checkpoint with `train_st33p.toml` and BEST=st32_final. After the user declined, that run (about 24 minutes, one checkpoint) was stopped by PID and kept as `~/ippo_runs/exp_ST33_fromST32_aborted`. ST33 was restarted from ST25 (below).

## ST33 (training from ST25 since 2026-11-13 10:13 AM ET): Galactus-conditioned threat starts (2026-11-13)

**Status 2026-11-13 10:13 AM ET:** ST32 was not promoted (user declined), so ST33 runs on the ST25 branch: start `exp_ST25/checkpoints/1794413355` (20727.5M -> 21727.5M), `train_st33.toml` (`exp_ST33/TRAIN_TMPL`), binary `indococo-train-st33` (sha256 b54f8499...), BEST=st25_final, CHUNK 100M. The first Galactus iteration logged `Setters/@galactus demo_threat share` 0.24 (expected 0.26) and opp-conditioned share 0.996. Finals run against st25_final; afterwards the chain pops `~/ippo_runs/ST_QUEUE` (empty now, so it would repeat as `ST33r`).

ST33 is the start point's recipe with one change: the threat drill is tied to the opponent. While a rollout plays Galactus (league name `galactus`, ~25.8% of iterations at OPPCH 0.70 and weight 6.429 of 17.427), the 0.15 `demo_threat` entry is swapped for the recoverable ST32 drill at 0.30. In that drill the learner is always the keeper and Galactus is the attacker (`learner_keeper`), and the ball is driven at our net (`ball_threat`). That gives 0.30/1.15 = 26% of starts in Galactus iterations, about 6.7% of all starts. Self-play and every other opponent use the base mix byte for byte. The weight is the `opp_weights = { galactus = 0.30 }` value in the template. Lock it after ST32's finals.

Why the coupling needs code: opponents are picked once per rollout in `rlgymppo` (`Learner::pick_self_play`), while setters run per episode inside each env (`SetterMix::apply`), and nothing passes one to the other. Before ST33, a `demo_threat` start in a Galactus iteration also put Galactus in goal half the time (`target_idx` was random).

### Implementation (binary `/opt/dlami/nvme/ippo_bins/indococo-train-st33`, sha256 b54f8499…a0ecd0)

- `vendor/rlgymppo/src/lib.rs`: `set_opponent_pick_hook(fn(Option<&str>, usize))`. `pick_self_play` calls the hook once per rollout with the opponent's name (`"past"`, a fixed opponent's name, or an external name) and the team it drives, or `None` for self-play. The pick happens right before that rollout's collection starts, after the previous collection has joined (both the overlapped and plain paths), so the value is stable for the whole rollout.
- `src/setters.rs`:
  - The process-wide `CURRENT_OPPONENT`, written by `set_current_opponent` and read through `with_current_opponent`.
  - `WeightedSetter.opp_weights` (optional map, name → weight; it overrides `weight` while that opponent plays). Entries with base weight 0 but a positive override are kept.
  - `SetterMix` builds one cumulative table per named opponent.
  - `DemoThreat.learner_keeper` (optional): the keeper is the car not on `old_team` when an opponent plays, and random in self-play. It forces the recoverable path.
  - Old configs parse unchanged.
- `src/env.rs` adds two metrics: `Setters/opp-conditioned share` and `Setters/@galactus demo_threat share`.
- `src/bin/train.rs` registers the hook. The `bc_cli.rs` and `tools/ripple_idle_test.rs` literals were updated.
- Tests: `cargo test --release --features torch,ripple`. Lib 98/98 passed, including the new `st33_opponent_conditioned_mix_and_learner_keeper`, which checks:
  - the toml parses;
  - the base mix never draws the conditioned entry, and the Galactus mix never draws the base drill;
  - FR4 and self-play are not conditioned;
  - with Galactus on either team, the learner is the keeper in 100/100 starts;
  - in self-play the keeper is random again.
  
  The bin tests also passed (6/6).
- Smoke (`/opt/dlami/nvme/st33_smoke`, ST25 ckpt, OPPCH 1.0, Galactus only, 4 × 20k steps, nice 19): the hook fired every iteration ("Training against external opponent galactus (team 0/1)"). `Setters/@galactus demo_threat share` was 0.25 / 0.255 / 0.256 / 0.242 (expected 0.261), with no panics. The first rollout's conditioned share is 0.71 because the envs reset once before the first pick.
- Episodes that straddle rollouts keep the start they were given. The drill ends in 1-3 s and a rollout is ~39 s of game time per env, so about 95% of conditioned starts are played against Galactus.

### Staged files (launcher tree `~/ippo_runs/code_fr9/indococo_ppo_bot/experiments/` and the repo)

- `st_ST33.env`: ST32's env with `B0=…/indococo-train-st33` and the same start-point rule.
  - `BESTF=st32_final` gives `train_st33p.toml`.
  - Otherwise `train_st33.toml`.
  - The choice is stored in `exp_ST33/TRAIN_TMPL`.
- `train_st33.toml`: ST25 mix. The legacy `demo_threat` 0.15 gets `opp_weights = { galactus = 0.0 }`, plus a recoverable `learner_keeper` entry at `weight = 0.0` with `opp_weights = { galactus = 0.30 }`.
- `train_st33p.toml`: ST32 mix with the same pair. The 0.15 recoverable entry (random keeper) is off against Galactus, and the learner-keeper copy is 0.30 there.
- Both: reward `st.toml` (flip_reset 70), 1 epoch, policy bf16 off, ENT 0.016, gamma 0.998, lambda 0.95, OPPCH 0.70, CHUNK 100M, ST25 league.

### Cross-exam (Nov 13)

- **Code: GO for (A).**
  - The ST31 diag above shows the demo window is still the lever (69% post-demo, demos on us up 18%), and the late-game drop is the same demo effect.
  - Candidates reviewed:
    - **(A)** opponent-conditioned setters. Feasible: about 230 lines across rlgymppo, setters, env and train, plus a new binary. Built and tested.
    - **(B)** Galactus share or late-game opponent sampling. Config only, but ST17/ST18/ST27 league-share bumps never moved Galactus. There is no in-episode opponent switch, and "late game" is not a state the obs can see.
    - **(C)** Entropy 0.016 to 0.02+ or a schedule. Config only, but ST7 already moved it, and it is generic, with no failure mode.
    - **(D)** Aggression bias / shadow reward. There is no `aggression_bias` in the reward. `goal` is a symmetric ±1 × 1200, and a concede discount would weaken defense where we already lose. `face_ball` weight 1.0 and `shadow_space` (`opponent_possession_space`) 18 are both small. The zero-summed terms are goal_dist, energy, face_ball, speed_to_ball, vel_ball_to_goal and touch. Un-zero-summing them is config-only but shifts the critic for every opponent. Keep it for ST34 or later.
    - **(E)** Late-game / low-boost setters: no target (see the table above).
  - Gamma 0.998 is a ~23 s half-life at 15 Hz (ln2 / 0.002 = 347 steps), already above Seer's 10-20 s, so the research runner-up (raise gamma) does not apply. Lambda 0.95.
- **Research: (A).** MAESTRO (joint environment × co-player curricula) beats PLR or PFSP alone. Couple the start distribution to the opponent instead of raising the opponent's share. Keep ST32's recoverable geometry, emit it only against Galactus (and any other clearly demo-heavy pool member), leave everyone else on the normal setters, and change no reward, entropy or gamma.
- **Discord (read-only):**
  - Zealan: demo avoidance falls apart once the ball is moving, so threat starts must keep a threatening ball (`ball_threat = true`).
  - Nashh: big demo penalties did not create avoidance. Train against a demo-spamming opponent instead (matches ST28/ST29).
  - Rou_Ad: self-play demo skill did not transfer to Galactus (3v3 context), which argues for the real attacker.
  - Quadblueshadow: dodging demos can pull you out of position, so judge by saves and goals conceded, not survival.
  - Rangler / THEBIGTHREE: PFSP weighted by current win rate, and keep historical exploiters (unchanged league).
  - JeffA233: 1v1 looked constrained without a higher entropy coefficient (anecdotal; not taken, see C).
  - Lower face-ball shaping helped shadow defense (ours is 1.0, zero-summed; noted for later).
- **Applied:** (A) with the Galactus weight in the toml (0.30), learner as keeper, ball threat on. No league, reward, entropy or gamma change.

Success bar (read against the start point; gate as ST32):
- `diag_gal` post-demo concedes below 62% (76/123) and demos on us below 115 per 200 g.
- Goals conceded vs Galactus down, not just the post-demo share (Quadblueshadow).
- FR4 and the gen-panel within the gate.

Risks:
- Galactus may not attack a set state the way it does in play. Watch `Events/Demoed per min` and the `@galactus` share.
- 0.30 cuts normal play in Galactus iterations by 13%.
- `learner_keeper` would make the learner the keeper against every league opponent if put on an entry without `opp_weights`. Only the conditioned entry has it.

## ST33 results: Galactus-conditioned threat starts, not promoted (user declined) (2026-11-13)

ST33 (ST25 recipe with the threat drill tied to Galactus: while a rollout plays Galactus, the 0.15 `demo_threat` entry is swapped for the recoverable ST32 drill at 0.30 with `learner_keeper` and `ball_threat`; binary `indococo-train-st33`, from ST25) finished 2026-11-13 4:32 PM ET. Selected (keep-best of the top 3) checkpoint 21727.7M (`exp_ST33/checkpoints/1794602937`); the selector's 500-game re-eval was h2h 0.538 / Galactus 0.386. The automatic gate marked `promote=false` because FR4 fell from 78.4 to 73.0 (the other gates all passed: h2h 53.2 >= 52, pool and bp5 within 1.0, Galactus 38.8 within 4 of 40.8). FR4 is being dropped from the evals and the gate. Without it, ST33 would have passed automatically. **The user declined promotion at 5:10 PM ET, so BEST stays ST25** (`st25_final`, `exp_ST25/checkpoints/1794413355`). `st33_final/PROMOTE.json` is already `promote=false`, so the launcher's newest-`promote=true` fallback stays on st25_final.

| Metric | ST33 | ST32 | ST25 (BEST) |
|---|---|---|---|
| h2h vs ST25 (500 g) | 53.2% | 52.6% | — |
| FR4 (dropped from the gate) | 73.0 | 78.8 | 78.4 |
| pool400 | 93.79 | 93.54 | 93.33 |
| bp5 | 69.67 | 70.29 | 69.21 |
| bp5 Dice / Kira / Ripple / Chronos | 63.2 / 72.5 / 66.0 / 77.2 | 66.25 / 74.5 / 66.0 / 74.5 | 61.75 / 66.5 / 68.25 / 78.75 |
| Galactus (500 g) | 38.8 | 39.0 | 40.8 |
| Megabyte (report-only) | 84.4 | 82.8 | 84.0 |
| gen min / mean | 0.388 / 0.8167 | 0.390 / 0.8179 | 0.408 / 0.8132 |
| demos in h2h vs ST25 (against / by us, 200 g) | 59 / 55 | 50 / 62 | — |
| demos vs FR4 (against / by us, 200 g) | 14 / 91 | 8 / 123 | 13 / 99 |

Mid evals (200 g) were noisy: h2h vs ST25 0.455-0.545 and Galactus 0.35-0.47, with no trend across the 1000M. A transient Galactus spike to 45.5% at 21338.9M and 47% at 21439.1M did not hold (the next two mids were 35.2% and 36%). The last mid, on the selected 21727.7M checkpoint, also read 45.5% vs Galactus (200 g) and 52.5% h2h; the selector's 500-game re-eval of that same checkpoint was 38.6%, and finals were 38.8%. The 200-game mid Galactus readings were sampling noise, not a real jump, and keep-best did not have the 21.34-21.44B spike in its top 3 (those chunks were mid-pack on h2h). Galactus is still the weakest gen-panel slot (gen min 0.388 vs ST25 0.408) even though the gen-panel mean rose slightly (0.8167 vs 0.8132).

`diag_gal` on the selected final (200 g, seeds 0-99 both sides, `~/ippo_runs/diag_gal/st33_*`; no FR4 diag, which is being dropped):

| vs Galactus (200 g) | ST33 | ST32 | ST25 |
|---|---|---|---|
| decisive wr | 0.395 | 0.370 | 0.385 |
| goals conceded | 121 | 126 | 123 |
| conceded within 3.5 s of a demo on us | 77 (64%) | 74 (59%) | 76 (62%) |
| aerial (z > 300) conceded | 24 | 25 | 15 |
| out of position (ball-side) conceded | 9 | 16 | 21 |
| demos on us / by us | 117 / 16 | 125 / 9 | 115 / 16 |
| games with a demo on us: count, wr | 98, 0.163 | 93, 0.097 | 95, 0.126 |
| wr by first-goal time 0-6 / 6-15 / 15-30 / 30-60 s | 1.00 / .48 / .27 / .40 | 1.00 / .53 / .25 / .23 | 1.00 / .43 / .32 / .38 |

The success bar was post-demo concedes below 76/123 (62%) and demos on us below 115 per 200 g, plus fewer goals conceded vs Galactus. ST33 missed all three: 77/121 (64%) post-demo, 117 demos on us, 121 goals conceded (ST25 123). Aerial goals against rose 15 -> 24, the same slip ST32 showed (25). Win rate in games with a demo on us did improve (16.3% vs ST25 12.6% and ST32 9.7%), and ball-side out-of-position concedes fell 21 -> 9. That did not cut the demo-goal count.

Demo context (`demo_ctx.py`, 1 s before each demo on us): ST33 is the same parked-facing-the-ball posture, and if anything closer to the goal line. 81 events; Galactus median 2729 uu away (ST25 2445, ST32 2618) at 2053 uu/s; we are on the ground 99% of the time, goal-side 98%, median 386 uu off our goal line (ST25 620, ST32 572) with median 94 boost; 95% lead to a goal within 3.5 s. The Galactus-conditioned keeper drill did not move the failure mode and appears to have sat us even closer to the net.

Kickoffs vs Galactus are already a strength, not the hole. ST33 won 155/200 kickoffs (77.5%; lost 21, neutral 24), vs ST25 148/200 (74.0%; lost 30, neutral 22) and ST32 156/200 (78.0%; lost 24, neutral 20). Kickoff-window goals (first goal <=6 s) were 10 scored (13% of our 79) and 0 of 121 conceded (0-6 s wr 1.00, n=10). ST25: 7 scored (9%), 0 conceded (n=7, wr 1.00); ST32: 6 scored (8%), 0 conceded (n=6, wr 1.00). The post-demo share (64%) is the failure mode, not kickoffs.

Lesson: coupling the recoverable drill to Galactus and forcing `learner_keeper` did not cut post-demo goals (the share went 62% -> 64%). It slightly raised h2h, pool and bp5, and slightly lowered Galactus (40.8 -> 38.8) and the gen-panel minimum. Mid 200-game Galactus spikes should not be read as real jumps; the same 21727.7M checkpoint was 45.5% in a 200-game mid and 38.8% over 500 finals games. With ST25-ST33, every Galactus lever that only changes starts (retuned `demo_threat`, recoverable geometry, pre-demo / pre-concede replay, and now a Galactus-conditioned keeper drill) has left the post-demo share at 59-69% and the bot parked on the ground near our goal with ~93 boost as Galactus closes from ~2.5k uu. A per-step incentive change (ST34's `face_ball` cut, already running) is the first lever that targets that posture directly.

ST34 started 2026-11-13 4:33 PM ET from `exp_ST25/checkpoints/1794413355` at 20727.5M with `train_st34.toml`, binary `indococo-train-rip-9d4b2a6` (sha256 440391…), BEST=`st25_final`, and `opp_BEST` -> `st25_final/final_policy.safetensors`, because ST33 did not auto-promote. After the user declined at 5:10 PM ET, ST34 was left running from ST25 as launched. First mid at 20837.9M: vs BEST 0.445, vs FR4 0.76, vs Galactus 0.405, vs Megabyte 0.83 (200 g, one chunk, not a result).

## ST34 (queued after ST33): `face_ball` 1.0 -> 0.1 and off the zero-sum path (2026-11-13)

**Status 2026-11-13 10:34 AM ET:** queued (`~/ippo_runs/ST_QUEUE` = `ST34 ST34`, previous queue kept as `ST_QUEUE.bak_pre_st34_20261113_153402`). It starts after ST33's finals (~5-6 PM ET). BEST is ST25.

ST34 is the start point's recipe with ONE change, the reward: `experiments/st34.toml` = `st.toml` with `[weights] face_ball = 0.1` (was 1.0) and `[zero_sum] face_ball = 0.0` (was 1.0). Everything else is `st.toml` unchanged (flip_reset 70, goal ±1×1200, demo victim 1.0, shadow_space 18, and goal_dist, energy, speed_to_ball, vel_ball_to_goal and touch stay zero-summed). League, setters, PPO (1 epoch, policy bf16 off, ENT 0.016, gamma 0.998, lambda 0.95), OPPCH 0.70 and CHUNK 100M are unchanged.

Config only, no new binary: `RewardConfig::build` wraps a term in `ZeroSum` only when its `[zero_sum]` value is > 0, and the child table merges key by key over the `extends` chain. Commit 9d4b2a6 (ST25's binary) has the same logic and the same `face_ball.rs`. `speed_to_ball` is already floored at 0 in `speed_toward_ball.rs`, so it needs no change.

### Staged files (launcher tree `~/ippo_runs/code_fr9/indococo_ppo_bot/experiments/` and the repo, commit 98f199d)

- `st34.toml`: the reward change above. A merge of the `extends` chain shows only `weights.face_ball` and `zero_sum.face_ball` differ from `st.toml`.
- `train_st34.toml`: `train_st25.toml` with `reward_config` -> `st34.toml`. Used when ST33 does not promote, on ST25's own binary `indococo-train-rip-9d4b2a6` (sha256 440391…), from `exp_ST25/checkpoints/1794413355`.
- `train_st34p.toml`: `train_st33.toml` (the template ST33 runs) with `reward_config` -> `st34.toml`. Used when ST33 promotes (`BESTF=st33_final`), on `indococo-train-st33` (`opp_weights`, `learner_keeper`).
- `st_ST34.env`: ST33's env and start-point rule. The template is chosen once on the fresh start and stored in `exp_ST34/TRAIN_TMPL`, and `B0` follows the template. A dry run in /tmp gave st25_final -> 1794413355 / `train_st34.toml` / 9d4b2a6, a fake st33_final -> `train_st34p.toml` / st33 binary, and a resume kept the stored template.

### Cross-exam (Nov 13)

- **Code: GO for (a).**
  - Reward magnitudes, last 200 ST32 iterations: `face_ball` pays |1.09|/step, 9.0% of all |reward| and 11.3% of the non-goal |reward|, nonzero on 100% of steps. `shadow_space` (`opponent_possession_space`, the only goal-side shadow term) pays 0.0044/step, about 250× less, nonzero on 7.7% of steps. After the change `face_ball` should be at most ~0.1/step (<1% of the non-goal |reward|; an estimate, raw unzero-summed values were not measured).
  - `diag_gal` on ST32 (keep-best 1794568806, 200 g): the recoverable drill did not cut post-demo goals. Post-demo concedes 74 (ST25 76, ST31 87); the share fell to 59% (ST25 62%, ST31 69%) only because aerial concedes rose to 25 (ST25 15, ST31 17). Demos on us 125 (ST25 115, ST31 136), we demoed Galactus 9 (16, 13). Win rate 37.0% (38.5%, 37.0%), and 9.7% in games with a demo on us (12.6%, 8.7%). vs FR4 (200 g): 78.5% (ST25 77.0%, ST31 72.0%).
  - Demo context (`demo_ctx.py`), the same for ST25, ST31 and ST32: 95-97% of the demos hit us on the ground and goal-side, ~0.5-0.6k uu off our own goal line with 93 boost, while Galactus comes from 2.4-2.6k uu at ~2050 uu/s with the ball near it; 92-96% lead to a goal within 3.5 s. That is the parked-facing-the-ball posture a per-step nose-to-ball reward pays for.
  - (b) A demo-spamming opponent: `HUNT_final` (demo-hunter fine-tune, demo 250) is already in the league at 0.816 (~3.3% of iterations), and Galactus (25.8%) demos us ~0.6 times per game. ST29 already rejected a higher HUNT weight. A scripted heatseeker/bumper needs new Rust and a new binary. Low marginal value.
  - (c) PFSP: past versions are one group (0.816, ~3.3% of iterations) drawn uniformly from the run's own sliding window, so PFSP inside it does almost nothing. League-wide PFSP needs per-opponent outcome tracking in rlgymppo (`pick_opponent`) and a new binary, and would push more weight onto Galactus, which league-share bumps have not moved since ST18.
  - (d) Raising `shadow_space` overlaps (a) and only fires while the opponent is within 380 uu of a low ball; a Galactus carry-at-net setter would muddle ST33. Kept as follow-ups.
- **Research: (a).** Zealan's guide: FaceBall at 1.0 only early in training, then 0.1, and don't zero-sum movement priors. Necto has no face_ball. Kaiyo keeps it on self rewards (not zero-summed). Seer's is 0.000625 (vs goal ~1.25). Leave the opponent mix and setters alone, add no new alignment term, and don't change gamma or aggression. Ranking: face_ball > later defensive alignment > PFSP > exploiter.
- **Discord (read-only):**
  - kyhoni (Clanker, Jun 2025): removed face_ball and speed and got rocking, which turned out to be the boost weights, fixed by lowering them. Watch energy/boost interactions.
  - SoldierDoge (Galactus author, Jun 2026): half-zero-sums to preserve shadow defense.
  - JPK314 / Kaiyotech (Opti, Aug 2024): found the shadow reward too strong and rolled it back, so don't add a big shadow term.
  - Carrot (RLBot, 2021): face_ball is good early but bad at a high level.
  - Duri / Jumper775 (Vora, Nov 2026): train against demo bots; positioning matters.
  - PigMasta / tedzards509: PFSP on 20% of envs.
- **Reconciled:** all three reviews support (a). It is one config-only change, independent of ST33's outcome (ST34p carries it on ST33's template). No league, setter, entropy, gamma or shadow change.

Success bar (read against the start point; gate as ST32/ST33):
- `diag_gal` demos on us and post-demo concedes below the start point's (ST25: 115 and 76 per 200 g), and goals conceded vs Galactus down, not just the share.
- Galactus within 4, FR4 within 1, pool and bp5 within 1.0, h2h ≥ 52%.

Watch items:
- FR4 and aerial goals against (ball tracking and aerial aim lose a dense prior).
- Kickoff and pursuit wobble (`Events/Has Flip Ratio`, kickoff outcome in `diag_gal`).
- Energy/boost behaviour, especially rocking (kyhoni): `RewardAbs/energy`, `boost_keep`, `boost_change`, `Player/Speed`.
- Un-zero-summed `face_ball` adds a small positive per-step bias (~0.07 vs a 1200 goal); the critic warm-up covers the re-fit.

## Eval change: FR4 dropped from evals and the promote gate (2026-11-13)

User, Nov 13: "stop evaling against FR4 i dont care about that." FR4_final stays a **training** opponent (fixed league entry, weight 0.816, in every `train_st*.toml` and copied by `st_launch.sh`); only the evals changed.

- `experiments/st_launch.sh`: mid evals are 200 g vs BEST + Galactus (+ Megabyte when `MEGA_WEIGHT` is set); no `h2h_FR4_200` in `mid.jsonl`. Finals drop the 500 g FR4 h2h and the FR4 demos-against run. The rollback guard now keys on BEST: 2 chunks in a row < 40% vs BEST roll back to the best-h2h chunk (it used to be < 45% vs FR4).
- `experiments/st_promote.py`: gate = h2h ≥ 52%, pool400 ≥ BEST − 1.0, bp5 ≥ BEST − 1.0, Galactus ≥ BEST − 0.04 (and the 0.27 floor). `vs_fr4` is still printed when an `h2h_FR4.jsonl` exists, report-only.
- `experiments/st_select_final.py`: no FR4 ≥ 48% filter on candidate chunks.
- `tools/viz`: no FR4 column/panel; the leaderboard shows Ripple v1.1 (its bp5 matchup) instead. Position traces are ST25 vs Galactus and vs Ripple v1.1.

When it takes effect: `st_promote.py` and `st_select_final.py` are read fresh at finals time, so the new gate and selection apply from **ST34's finals**. The launcher was replaced atomically (new inode); the bash already running ST34 keeps reading the old file, so ST34's own mids, guard and finals still run the (now ignored) FR4 evals. ST35 onward runs no FR4 evals.

Under the new gate ST33's finals (h2h 53.2, pool 93.79 vs 93.33, bp5 69.67 vs 69.21, Galactus 38.8 vs 40.8) would pass; the old gate failed it on FR4 only (73.0 vs 78.4). `st33_final/PROMOTE.json` was not rewritten and nothing was promoted.

## ST35 (queued after ST34): PFSP opponent sampling with a Galactus clamp (2026-11-13)

**Status 2026-11-13 5:47 PM ET:** queued (`~/ippo_runs/ST_QUEUE` = `ST35 ST35`, previous queue was empty, backed up as `ST_QUEUE.bak_pre_st35_20261113_174751`). It starts after ST34's finals (~2-3 AM ET Nov 14). BEST is ST25.

ST35 is the start point's recipe with ONE change, the opponent pick. ST25's static league (30% self-play, past versions 3.3%, Galactus 25.8%, Megabyte 8.0%, ST20r 8.0%, Ripple 5.2%, FR4/HUNT/ST13-ST16 3.3% each) becomes prioritized fictitious self-play (PFSP):

- 30% pure self-play, 20% past versions (uniform), 50% adaptive league. Until the first past version exists (the first 250M boundary, ~23M steps in from 20727.5M), the 20% goes to self-play.
- League: `galactus`, `megabyte`, `ripple` (existing loaders), `ST25_final` (fixed, `exp_ST25/checkpoints/1794413355`, new), with `HUNT_final` and `FR4_final` pinned at the 3% league floor (1.5% of all rollouts each). ST13-ST16 and ST20r_final are dropped. FR4 stays as a training opponent because the user dropped only its evals ("stop evaling against FR4"), not training.
- Each member's training win rate `x` comes from finished training episodes (the first goal), credited to the rollout's opponent. Episodes run across rollouts (~590 steps per game per 300k-step rollout vs ~290-step episodes), so a goal counts if the episode began in this rollout or the opponent drove it for at least 75 steps (5 s). `x` is a Beta(1,1) posterior over exponentially decayed counts (~40-game window), shared by every env.
- League mass is proportional to `f_hard(x) = 1 - x`, or `4·x(1 - x)` when `x < 0.25`. The variance form is scaled by 4 so `f` is continuous at 0.25; unscaled it would jump 4x there. Each member gets at least 3% of league mass. **Galactus is pinned at [25%, 26%] of ALL rollouts** (near ST25's 25.8%; user decision, Nov 13 5:49 PM ET), so PFSP adapts only the rest of the league. Shares are the exact projection `clip(λ·f, lo, hi)` with sum 1, moved 25% of the way toward the target at every pick. That is a convex blend, so the floors and the clamp keep holding.
- Logged at every pick: a `PFSP pick=N self=… past=… | <opp> x=… share=… g+N(wr)` line in train.log and one JSON line in `exp_ST35/logs/pfsp.jsonl` (per opponent: x, share of all rollouts, league share, cumulative games/wins, new games/wins since the last pick).

Everything else matches ST25: reward `st.toml` (flip_reset 70), setters (ST25 mix: no `opp_weights`, no `learner_keeper`), PPO 1 epoch, policy bf16 off, ENT 0.016, gamma 0.998, lambda 0.95, LR 5e-5 cosine, TPI 300k, CHUNK 100M, OPPCH 0.70 (= 1 - self_share).

### Implementation (binary `/opt/dlami/nvme/ippo_bins/indococo-train-st35-pfsp-eb14965`, sha256 8e4aae9c…6368c262e)

Commits 21ebefb (sampler) and eb14965 (rollout attribution fix after the first smoke run). Built from the ST33 lineage with `--features torch,ripple`.
- `src/pfsp.rs` (new) contains `PfspConfig` (`[pfsp]`: self_share, past_share, ema_games, floor, smooth, low_x, clamp, pinned, log), `f_hard`, `target_shares` (bisection on λ), `WinStats`, `EpisodeTracker`, and `pick_mix` (recompute, smooth, log).
- `vendor/rlgymppo`:
  - `OpponentMix` and `set_opponent_mix_hook`: called once per rollout before the pick with the fixed-then-external names and the usable past-version count. `Some` replaces the static weights for that pick.
  - `SelfPlayConfig::{opponent_names, usable_versions, pick_opponent_mix}`.
  - Without a hook, or with `[pfsp]` absent or `enabled = false`, the old `pick_opponent` path runs unchanged.
- `src/setters.rs`: `rollout_seq()`, a counter bumped by the existing ST33 pick hook.
- `src/env.rs`: a per-env `EpisodeTracker` that reports the counted first goal to `pfsp::record_goal`.
- `src/bin/train.rs`: `[pfsp]` in `TrainConfig`. It is validated against the loaded league at startup (unknown names and infeasible bounds panic), then the hook is registered.
- Tests (`cargo test --release --features torch,ripple`): lib 108/108 (98 old + 10 PFSP) and trainer 8/8 (6 old + 2 PFSP). The PFSP tests cover:
  - `f_hard`: continuity at 0.25 and its ordering;
  - the Beta prior and the ~40-game EMA window;
  - floors, pins and the Galactus clamp over an 8×8×8 grid of win rates;
  - the clamp binding at both 20% and 26%;
  - proportionality to `1 - x`;
  - the prior start mix;
  - smoothing that keeps the constraints and converges;
  - validation of infeasible or unknown entries;
  - toml parsing;
  - the episode tracker (fresh, short and long inherited episodes, a second switch);
  - the hook through `pick_opponent_mix`: 30/20/50, no-versions, old versions off, and PFSP disabled.

### Smoke runs (`/opt/dlami/nvme/st35_smoke{.run1,}`, nice 19, 4 threads / 32 games / 20k-step rollouts, league bots and Ripple on CPU, ~1.5 GB GPU)

- Both runs loaded `exp_ST25/checkpoints/1794413355` (cumulative 20727.5M) and printed `PFSP on: self 0.30, past 0.20, league 0.50 over [FR4_final, ST25_final, HUNT_final, ripple, galactus, megabyte] …`. Both ended with rc 0 and saved a checkpoint.
- Run 1 (16 rollouts, binary 21ebefb) showed the attribution bug. The first Galactus rollout logged 0 goals, and an episode begun under Galactus, continued under self-play and finished under Galactus again could be credited. Fixed in eb14965.
- Run 2 (30 rollouts, eb14965):
  - 14 of 30 rollouts were against the league (47%, expected 50% with no past versions yet).
  - Every league rollout's goals were credited at the next pick: Megabyte 78/59, Galactus 38/51/28/36, Ripple 34/38/44/41.
  - x moved (Galactus 0.50 → 0.57 → 0.53 → 0.52 → 0.43), and the shares stayed within the floors and the clamp. Galactus stayed at its then-20% floor because its training-start win rate was close to the others'. That run used the first clamp, [20%, 26%]; see the clamp change below.

### Staged files (launcher tree `~/ippo_runs/code_fr9/indococo_ppo_bot/experiments/` and the repo)

- `train_st35.toml`: `train_st25.toml` with the league above and `[pfsp]`. The static weights equal the PFSP prior mix at OPPCH 0.70: past 0.20, Galactus 0.20, Megabyte/Ripple/ST25_final 0.09, FR4/HUNT 0.015. They apply only if `[pfsp]` is disabled. Used when ST34 does not promote, from `exp_ST25/checkpoints/1794413355`.
- `train_st35p.toml`: the same with `reward_config` -> `st34.toml` (ST34's recipe). Used ONLY if ST34 promotes, from ST34's final.
- `st_ST35.env`: ST34's start-point rule. The template is `train_st35p.toml` iff BESTF=st34_final, else `train_st35.toml`, chosen once and stored in `exp_ST35/TRAIN_TMPL`. Both templates use the PFSP binary. The env sets GAL_WEIGHT 0.20 and MEGA_WEIGHT 0.09 (so Megabyte mids stay on), plus EXTRA_OPPS ST25_final 0.09 and HUNT_final 0.015. A dry run in /tmp gave st25_final -> 1794413355 / `train_st35.toml`, and a fake st34_final -> `train_st35p.toml` keeping ST34's checkpoint.

### Cross-exam (Nov 13)

- **Discord (read-only):** supports PFSP, i.e. sampling the opponents you lose to more often. Two warnings: shadow-defense rewards get too strong quickly, and demo penalties do not teach demo avoidance (as ST28/ST29 found). One Galactus note: Bonk reportedly beat it by winning kickoffs and controlling midfield.
- **Research:** the top pick is capped PFSP: more rollouts against the opponents we lose to, with a cap so Galactus cannot take over the mix (it suggested 15%). No reward change alongside it.
- **Code:**
  - PFSP needs code. rlgymppo picks one opponent per rollout from static weights, and nothing fed results back. It is feasible on the ST33 hook (`notify_opponent_pick`), which already tells the env the rollout's opponent and team.
  - Kickoffs are already a strength vs Galactus, so Bonk's kickoff route is not our lever. `diag_gal` (200 g): ST25 kickoffs won 148 / lost 30 / neutral 22, with 7 kickoff goals scored and 0 conceded. ST33 had 155 / 21 / 24, with 10 scored (wr 1.00 in 0-6 s goals) and 0 conceded.
  - Where Galactus beats us is still the demo window. ST25 conceded 123 goals, and 76 of them (62%) came within 3.5 s of a demo on us. Galactus demoed us 115 times and we demoed it 16 times. We won 12.6% of the 95 games with a demo on us. The 15-30 s first-goal bucket was worst (wr .32).
  - ST33's numbers are similar: 121 conceded, 77 (64%) after a demo, 117 / 16 demos.
- **Reconciled:**
  - PFSP, as Discord and research both favour, with one change. A 15% Galactus cap would CUT Galactus from ST25's 25.8%, and Galactus is the user's most important opponent. So instead of a cap, Galactus is clamped to all rollouts: first [20%, 26%], then raised to [25%, 26%] before the start (user: hold it near ST25), which in effect pins it at ST25's share. PFSP then mainly re-weights the rest of the league and makes room for past selves (3.3% -> 20%).
  - No reward, setter, entropy or gamma change. Shadow and demo terms stay as in `st.toml`, per the Discord warnings.

Success bar (read against ST25, gate as ST34):
- h2h vs ST25 ≥ 52%, pool400 and bp5 within 1.0 of ST25's (93.33 / 69.21).
- Galactus within 0.04 of 40.8, and ideally above it.
- Watch `diag_gal` post-demo concedes (ST25 76/123, 62%) and demos on us (ST25 115 per 200 g).

Risks and watch items:
- **Galactus clamp raised to [25%, 26%] before ST35 started** (user, Nov 13 5:49 PM ET: hold it near ST25's share). With the first clamp, [20%, 26%], Galactus would likely have sat at the 20% floor, because its training-start win rate is close to the others' (smoke: 0.43-0.57 vs Megabyte 0.49-0.57 and Ripple 0.47-0.62). That would have been about 22% fewer Galactus rollouts than ST25. Now Galactus is effectively fixed at 25-26%, and PFSP re-weights Megabyte, Ripple and ST25_final within the remaining ~21-22% of rollouts (FR4/HUNT stay at 1.5% each). The static fallback weights (GAL_WEIGHT 0.20 etc.) are unchanged and apply only if `[pfsp]` is disabled.
- Training-episode win rates are taken from setter starts (kickoff, random, replay, aerial_defense, demo_threat), not full games, so they are a relative difficulty signal, not the eval win rate.
- The new 20% past-version share is a big jump from 3.3%. Watch h2h vs ST25 for self-play collapse or forgetting.
- Sampling noise: one rollout gives the ~40-game window, so x moves fast. The 25% per-pick smoothing and the floors bound the swings. Watch the PFSP lines.

## ST34 results: `face_ball` 1.0 -> 0.1 and off the zero-sum path, not promoted (2026-11-13)

ST34 (ST25 recipe with `face_ball` 1.0 -> 0.1 and `[zero_sum] face_ball = 0.0`; binary `indococo-train-rip-9d4b2a6`, from ST25, `train_st34.toml`) finished 2026-11-13 10:47 PM ET. Selected (keep-best of the top 3) checkpoint 21038.3M (`exp_ST34/checkpoints/1794611698`); the selector's 500-game re-eval was h2h 0.482 / Galactus 0.400. It fails the gate on h2h (47.8 < 52), so it was not promoted. The other gates passed: pool 92.38 vs 93.33 (−0.95, within 1.0), bp5 69.75 vs 69.21, Galactus 39.8 vs 40.8 (within 0.04). **BEST stays ST25** (`st25_final`, `exp_ST25/checkpoints/1794413355`). `st34_final/PROMOTE.json` is `promote=false`, so the launcher's newest-`promote=true` fallback stays on st25_final. ST35 started 10:48 PM ET from the ST25 checkpoint with `train_st35.toml` and the PFSP binary, because ST34 did not auto-promote.

| Metric | ST34 | ST33 | ST25 (BEST) |
|---|---|---|---|
| h2h vs ST25 (500 g) | 47.8% (239-261) | 53.2% | — |
| pool400 | 92.38 | 93.79 | 93.33 |
| bp5 | 69.75 | 69.67 | 69.21 |
| bp5 Dice / Kira / Ripple / Chronos | 63.5 / 69.8 / 67.5 / 79.0 | 63.2 / 72.5 / 66.0 / 77.2 | 61.75 / 66.5 / 68.25 / 78.75 |
| Galactus (500 g) | 39.8 | 38.8 | 40.8 |
| Megabyte (report-only) | 84.4 | 84.4 | 84.0 |
| gen min / mean | 0.398 / 0.8115 | 0.388 / 0.8167 | 0.408 / 0.8132 |
| demos in h2h vs ST25 (against / by us, 200 g) | 68 / 60 | 59 / 55 | — |

Mid evals (200 g) were noisy and had no trend across the 1000M: h2h vs ST25 0.425-0.530 and Galactus 0.325-0.410. The last mid, on 21727.7M, was h2h 0.520 and Galactus 0.325; keep-best took the earlier 21038.3M chunk (mid h2h 0.530 / Galactus 0.395), whose 500-game re-eval and finals agreed (h2h 0.482 then 0.478, Galactus 0.400 then 0.398). Galactus is still the weakest gen-panel slot (gen min 0.398 vs ST25 0.408).

`diag_gal` on the selected final (200 g, seeds 0-99 both sides, `~/ippo_runs/diag_gal/st34_*`; no FR4 diag):

| vs Galactus (200 g) | ST34 | ST33 | ST25 |
|---|---|---|---|
| decisive wr | 0.350 | 0.395 | 0.385 |
| goals conceded | 130 | 121 | 123 |
| conceded within 3.5 s of a demo on us | 91 (70%) | 77 (64%) | 76 (62%) |
| aerial (z > 300) conceded | 16 | 24 | 15 |
| out of position (ball-side) conceded | 12 | 9 | 21 |
| demos on us / by us | 136 / 6 | 117 / 16 | 115 / 16 |
| games with a demo on us: count, wr | 109, 0.119 | 98, 0.163 | 95, 0.126 |
| wr by first-goal time 0-6 / 6-15 / 15-30 / 30-60 s | 1.00 / .49 / .22 / .30 | 1.00 / .48 / .27 / .40 | 1.00 / .43 / .32 / .38 |

The success bar was demos on us and post-demo concedes below ST25 (115 and 76 per 200 g), and goals conceded vs Galactus down. ST34 missed all three: 136 demos on us, 91/130 (70%) post-demo, 130 goals conceded (ST25 123). Aerial concedes stayed in line with ST25 (16 vs 15), unlike the ST32/ST33 slip (25 / 24). The 200-game diag wr (35.0%) is a bit below the 500-game finals (39.8%); that is the usual mid/diag sampling noise, and the concede mix is the result.

Demo context (`demo_ctx.py`, 1 s before each demo on us): the parked-facing-the-ball posture did not leave, and we sat closer to the goal line than ST25. 100 events; Galactus median 2492 uu away (ST25 2445, ST33 2729) at 2056 uu/s; we are on the ground 96%, goal-side 96%, median 401 uu off our goal line (ST25 620, ST33 386) with median 96 boost; 91% lead to a goal within 3.5 s.

Kickoffs vs Galactus are still a strength. ST34 won 159/200 kickoffs (79.5%; lost 19, neutral 22), vs ST25 148/200 (74.0%; lost 30, neutral 22) and ST33 155/200 (77.5%; lost 21, neutral 24). Kickoff-window goals (first goal <=6 s) were 4 scored (6% of our 70) and 0 of 130 conceded (0-6 s wr 1.00, n=4). The post-demo share (70%) is the failure mode, not kickoffs.

Lesson: cutting `face_ball` 1.0 -> 0.1 and taking it off the zero-sum path gave no gain. Head-to-head fell to 47.8, the Galactus demo hole got worse (post-demo 62% -> 70%, demos on us 115 -> 136, 200-game wr 38.5% -> 35.0%), and the bot is still parked on the ground near our goal with ~96 boost as Galactus closes from ~2.5k uu. Drop the `face_ball` reduction; do not carry `st34.toml` into ST36. A later defensive-alignment term has to move that posture, not pay us for sitting even closer to the net.

## ST36 (queued after ST35): PBRS `shadow_box` at Necto scale (2026-11-14)

**Status 2026-11-13 11:30 PM ET:** queued (`~/ippo_runs/ST_QUEUE` = `ST36 ST36`, previous queue was empty, backed up as `ST_QUEUE.bak_pre_st36_20261113_233000`). It starts after ST35's finals (~4-5 AM ET Nov 14). BEST is ST25.

ST36 is the start point's recipe with ONE change, the reward: `experiments/st36.toml` = `st.toml` plus `shadow_box` at weight 30 (full swing 0.025 of a 1200 goal, Necto scale). It is not zero-sum. `face_ball`, `shadow_space` (18) and `recover` (70) stay as in ST25; this file extends `st.toml`, not `st34.toml` (the face_ball cut was not promoted and made the Galactus demo hole worse). League, setters and PPO (1 epoch, policy bf16 off, ENT 0.016, gamma 0.998, lambda 0.95), OPPCH 0.70 and CHUNK 100M follow the start point's template.

`shadow_box` is potential-based (`r = gamma * phi(s') - phi(s)`, gamma 0.998 from toml, the same as PPO). `phi = lateral_box * longitudinal_band * shadow_line * speed` in `[0, 1]`, and is only evaluated when the attack gate is on: the ball is in our half, its velocity toward our net is above 300 uu/s, and the opponent is closer to it. Gate off pays 0 and freezes previous phi, so a clear never takes a 1→0 penalty. A gate-on transition starts from `phi_prev = phi(s)` and pays 0 on that first active step (no free jump). The longitudinal band peaks 800–2400 uu off our goal line (y = ±5120) and is smoothly low in 0–700 uu, the parked band where Galactus keeps demoing us (ST34 median 401 uu). `shadow_line` is closeness to the ball–own-goal-center segment (1 at 0 uu, 0 by 1200 uu). `lateral_box` is 1 inside the goal mouth and fades to 0 over 800 uu past the post. `speed = clip(|v|/800, 0.3, 1)`, so standing still is never the max. `Reward/shadow_box`, `RewardAbs/shadow_box` and `RewardNonzero/shadow_box` are logged by the existing CombinedReward hook.

### Implementation (binary `/opt/dlami/nvme/ippo_bins/indococo-train-st36-1cbe86c`, sha256 `05b8523fa723f6dfa2d316e63d37d3f24af497b262c3de8cecca0de8e0c5b0bb`)

New `src/rewards/shadow_box.rs`, a `shadow_box` weight (default 0) and a `[shadow_box]` params table on `RewardConfig`, and a `build()` arm that is only added when the weight is non-zero (E8B2 parity is unchanged). Built from the ST35 PFSP tree (`eb14965` / `722f142` + this) with `--features torch,ripple`. One binary serves both templates (`[pfsp]` is optional; without the section the old pick path runs).

Tests (`cargo test --release --features torch,ripple`): lib 118/118 (108 previous + 9 `shadow_box` + 1 config) and trainer 8/8. The new tests cover: a moving on-line car in the peak band has phi ≈ 1; the parked band (401 uu) is low vs the peak; standing still (speed factor 0.3) is less than moving; telescoping when gamma = 1 and the gate holds (episode sum = phi_end − phi_start, hovering pays 0); `r = gamma * phi(s') - phi(s)` at gamma 0.998; gate-off freeze and a clear with no penalty; a gate-on transition that pays 0 then a real PBRS delta (no free jump); midfield / own-possession / ball-leaving all off; orange symmetry; the raw term is not zero-sum wrapped. `st36.toml` loads with weight 30, face_ball 1.0, shadow_space 18, recover 70, gamma 0.998, and is absent from `[zero_sum]`; `st.toml` still has weight 0 and does not build the term.

### Smoke runs (`/opt/dlami/nvme/st36_smoke` and `st36_smoke_p`, nice 19, 4 threads / 32 games / 20k-step rollouts, 3 iterations, league bots and Ripple on CPU)

Both runs loaded `exp_ST25/checkpoints/1794413355` (cumulative 20727.5M), ended with rc 0, saved a checkpoint, and had no NaN or Inf in the metrics. `RewardAbs/shadow_box` was 0.017–0.032 per step vs `RewardAbs/goal` 0.97–2.58 (ratio 0.013–0.018). `RewardNonzero/shadow_box` was 2.6–3.4% of car-steps, so the term is not on all the time; the unit tests are what pin "nonzero only during attacks." A full swing of the potential is 30 against a 1200 goal.

- `st36_smoke` (`train_st36.toml`, PFSP off, ST25 mix): no PFSP log lines. Nonzero 2.8%, 2.8%, 3.4%; abs/goal 0.017, 0.018, 0.013.
- `st36_smoke_p` (`train_st36p.toml`, PFSP on): `PFSP on: self 0.30, past 0.20, league 0.50 over [FR4_final, ST25_final, HUNT_final, ripple, galactus, megabyte] … clamp {"galactus": [0.25, 0.26]}`. Galactus stayed at the 25% floor of all rollouts (no past versions yet, self 0.50). Nonzero 3.3%, 3.2%, 2.6%; abs/goal 0.017, 0.018, 0.017.

### Staged files (launcher tree `~/ippo_runs/code_fr9/indococo_ppo_bot/experiments/` and the repo)

- `st36.toml`: the reward change above.
- `train_st36.toml`: `train_st25.toml` with `reward_config` -> `st36.toml`. PFSP off. Used when ST35 does not promote, from `exp_ST25/checkpoints/1794413355`, ST25 league (GAL 6.429, MEGA 2.0, Ripple 1.286, ST13–ST16/HUNT 0.816, ST20r 2.0; Galactus ~25.8%).
- `train_st36p.toml`: `train_st35.toml` with `reward_config` -> `st36.toml`. PFSP on, Galactus clamp [0.25, 0.26]. Used ONLY if ST35 promotes (`BESTF=st35_final`), from ST35's final.
- `st_ST36.env`: ST35's start-point rule. The template is `train_st36p.toml` iff BESTF=st35_final, else `train_st36.toml`, chosen once and stored in `exp_ST36/TRAIN_TMPL`. League weights follow the template (ST25 mix vs ST35's PFSP prior). Both use the ST36 binary. A dry run in /tmp gave st25_final -> 1794413355 / `train_st36.toml`, and a fake st35_final -> `train_st36p.toml` keeping ST35's checkpoint.

### Cross-exam (Nov 13/14)

- **Discord (read-only):** JPK314 / Kaiyotech (Opti, Aug 2024) found a shadow reward got "far too strong" and rolled it back, so the term has to stay small (Necto scale, not zero-sum, do not raise `shadow_space`). Skully: don't retreat to net; a small defense reward is fine if the concede term is unchanged (ours is). jones_0004: shadowing versus bots gets you air-dribble-bumped. Galactus's dribble bumps are barely dodgable, so a term that parks us on the goal line (ST34's failure) is the wrong shape; the 0–700 uu band is intentionally low.
- **Research:** Ng, Harada & Russell 1999, potential-based shaping `F = gamma * phi(s') - phi(s)` is policy-invariant for the MDP's optimal policy. Devlin & Kudenko 2012 allow the potential to change with time or a gate if the same difference form is kept; turning the gate off must not inject a 1→0 hit (hence the freeze). Necto-scale dense terms stay around a few percent of a goal; Seer's later write-up is that large dense defense terms push a bot into passivity. This is the "later defensive alignment" that the ST34 research ranked behind the face_ball cut, now that the cut has been tried and declined.
- **Code:** `shadow_space` (`OpponentPossessionSpace`, weight 18, already not zero-sum) is dense and farmable: it only fires while the opponent is within 380 uu of a low ball, and it pays a per-tick band, not a potential. `recover` (70) is a sprint-back term for when we are already overextended. Neither is this term; ST36 adds `shadow_box` beside them. Existing potential code (`ResetAlign`, `GoalProb`) uses gamma = 1 and is not configurable from toml. ST34 `diag_gal` (200 g): post-demo concedes 91/130 (70%), demos on us 136, 200-game wr 0.350, parked at median 401 uu off the goal line with 96 boost as Galactus closes from ~2.5k uu. That parked band is what `longitudinal_band` downweights, and `speed` keeps a stationary hold from being the maximum.

Success bar (read against ST25, gate as ST34 / ST35, no FR4):
- h2h vs ST25 ≥ 52%, pool400 and bp5 within 1.0 of ST25's (93.33 / 69.21).
- Galactus within 0.04 of 40.8, and ideally above it.
- Watch: time in the 400–600 uu band (should fall vs ST25/ST34), `diag_gal` post-demo concede % (ST25 76/123 = 62%, ST34 91/130 = 70%), goal-side %, wr vs Galactus / pool / BEST, and `RewardAbs/shadow_box` vs `RewardAbs/goal` and `RewardAbs/shadow_space`.

Risks and watch items:
- A gate-off transition that forgot to freeze would punish a clear. The tests cover that; still watch signed `Reward/shadow_box` just after a ball leaves our half in a mid rollout if anything looks off.
- Overlap with `shadow_space` (18) and `recover` (70) when the opponent has a low ball in our half.
- Kaiyo's "far too strong" warning: if the bot starts sitting in the 800–2400 band and giving up the ball, the weight is the first thing to cut.
- jones_0004's bump warning: aerial bumps against us vs Galactus and the public bots.
- If ST35 promotes, ST36p carries PFSP plus this term (the start point's recipe plus one change). If it does not, PFSP stays off so this is still a single lever.

## ST36 results: PBRS `shadow_box` w30 from ST35, not promoted (2026-11-14)

ST36 = PBRS `shadow_box` weight 30 (gamma 0.998, not zero-sum) from the ST35 checkpoint with PFSP (`train_st36p.toml`, Galactus clamp [0.25, 0.26], binary `indococo-train-st36-1cbe86c`). It started from `exp_ST35/checkpoints/1794632008` (20938.1M) because ST35's auto gate was `promote=true`. Finals finished 2026-11-14 11:06 AM ET. Selected checkpoint `exp_ST36/checkpoints/1794658145` at 21349.1M.

Finals (gate vs ST35, which was then BESTF): h2h **50.0%** vs ST35 (250-250 over 500 g; gate miss, needs ≥52), pool **92.88** (ST35 93.0), bp5 **69.99** (ST35 69.54), Galactus **41.4%** (ST35 37.6%, ST25 40.8%), Megabyte **84.2%** (report-only; ST25 84.0%), gen min/mean **0.414 / 0.8149**. **Not promoted; BEST stays ST25** (`st25_final`). Shipped as `checkpoints_to_test/st36_21349M.bpk` (sha256 `7306467f…b18347`). ST36r auto-repeat started 11:07 AM ET from this checkpoint.

## ST35 results: PFSP with Galactus clamp, not promoted (user declined) (2026-11-14)

ST35 (PFSP 30/20/50, Galactus clamp [25%, 26%]; binary `indococo-train-st35-pfsp-eb14965`, from ST25, `train_st35.toml`) finished 2026-11-14 4:57 AM ET. Selected checkpoint 20938.1M (`exp_ST35/checkpoints/1794632008`). It passed the automatic gate (h2h 52.0 >= 52, 260-240 / 500 g; pool 93.0 vs 93.33 within 1.0; bp5 69.54 vs 69.21; Galactus 37.6 within 4 of 40.8; Megabyte 80.8 report-only vs ST25 84.0), but **the user declined promotion on 2026-11-14, so BEST stays ST25** (`st25_final`, `exp_ST25/checkpoints/1794413355`). `st35_final/PROMOTE.json` was set to `promote=false` with `auto_promote: true` and `manual_override: "declined by user 2026-11-14; BEST stays ST25"`; the auto-gate output is kept as `st35_final/PROMOTE.json.auto`. That keeps the launcher's newest-`promote=true` fallback on st25_final.

## TM1 (staged, not started): 2v2 / 3v3 team training, one shared policy (2026-11-14)

**Status 2026-11-14 1:30 PM ET:** code, binary, configs and launcher are staged; smoke runs pass. **Not started.** The team chain is separate from the 1v1 chain: its own launcher (`experiments/team_launch.sh`), its own queue (`~/ippo_runs/TEAM_QUEUE`) and its own reference (`~/ippo_runs/team_best/FINAL_CKPT`). It never reads or writes `ST_QUEUE`, BEST/BESTF or any `PROMOTE.json`, and its finals only write a recommendation (`<run>_final/TEAM_PROMOTE.json`). `team_best` is changed by hand.

TM1 trains one policy for 1v1, 2v2 and 3v3. It warm-starts from the ST36 final (`exp_ST36/checkpoints/1794658145`, 21349.1M, not promoted; the fallback is ST25 `exp_ST25/checkpoints/1794413355`), widened to the 235-wide team-ext observation. The goal is team play: rotation instead of double-committing, passes, double taps, and later flip resets.

### Implementation (binary `/opt/dlami/nvme/ippo_bins/indococo-train-tm1-fada713`, sha256 `46cb69b06a005810ad6bd290926fb85a26c1199070105d8ab19f0a4e2824d785`, commit `fada713`)

- **Team-ext obs (`INDOCOCO_OBS_TEAM=1`, 235 floats, any team size):**
  - [0,72) is the 1v1 head (ball, pads, flags, own car).
  - [72,86) is FR8 ext.
  - [86,90) holds own extras: closest-to-ball flag, distance rank / 2, kickoff taker, mates / 2.
  - [90,235) holds 5 fixed slots of 29 (ally0, ally1, opp0, opp1, opp2). Each slot is 20 car features, present, demoed, rel pos / 4096 and rel vel / 2300 in our car frame, and distance rank / 2. Empty slots are zero with present = 0, so one width serves every mode.
  - Allies and opponents are sorted by distance to the ball. During training only, `[team] obs_shuffle` shuffles equal-rank ties per episode.
  - The 1v1 106-wide path is bit-identical: `build_head` was split out and the tests are unchanged.
  - `team_col_of_1v1` maps the 106 columns onto 235: the head maps to itself, the 1v1 opponent block goes to opp slot 0, and ext goes to [72,86).
- **Warm start:** `indococo-train widen-team <1v1_ckpt> <dst>` widens both actor and critic, with new columns at zero, and copies stats. It checks 1v1/2v2/3v3 rows against the 1v1 obs of (own car, first opponent). On the ST36 final the max |Δlogit| is 1.5e-5 to 6.9e-5 and the max |Δvalue| is under 6e-7 in every mode. `load_net_any` applies the same remap to 106-wide league opponents when it loads them.
- **Team spirit:** `[team] spirit` is a piecewise τ schedule over steps since `spirit_origin`: 0.3 at the start, 0.6 at +1B, 0.9 at +2B. Each non-individual term is blended as `(1−τ)·r_i + τ·mean_team(r)` after zero-sum.
  - The blend preserves the team mean, so the order relative to zero-sum does not matter.
  - The blend is skipped when no team has more than one car, so 1v1 stays exact.
  - The step comes from `rlgymppo::cumulative_steps()`, a new atomic published by the vendor trainer.
  - Metrics: `Team/tau` and `RewardAbs/team_spirit_shift`.
- **New team terms** (`src/rewards/team_rewards.rs`, all of them experiment terms built only at a non-zero weight; `src/team.rs` has the `TouchTracker`):
  - `pass`: a teammate-to-teammate touch with at least 800 uu of ball travel within 4 s. It pays only after the receiving team keeps the ball 1 s or scores within 4 s. It is scaled by travel/2000 (cap 2), ×1.5 when aerial, and capped at 3 per possession. A giveaway costs −0.25 to the passer.
  - `double_tap`: a backboard double. It pays 1 to the scorer and 0.5 to the first toucher on a team double.
  - `air_double_touch`: a second air touch of the same car with the ball above 400 uu, capped at 2 per sequence.
  - `concede_dist` (Necto): −(1−exp(−d/2300)) once per goal for each conceding car, where d is its distance to the ball.
  - `double_commit`: −1 when 2+ teammates are within 600 uu of the ball and both are closing at ≥ 300 uu/s.
  - `teammate_proximity` (off).
- **Gates** (`TeamGate`; zero-summed terms are gated inside the zero-sum):
  - `closest_gate` pays `speed_to_ball`, `face_ball` and `shadow_space` only to the team's closest car.
  - `last_back_gate` restricts `recover` to the last-back car.
  - `no_double_commit_gate` covers `flip_reset`.
  - `[shadow_box] team_last_back = true` shadows only with the last-back car.
  - Unknown or unweighted names in a `[team]` list panic.
- **Mode mix in one process:** `[team] mode_mix = {"1"=0.25, "2"=0.40, "3"=0.35}` is a share of experience. Arenas are split ∝ share / cars per team and assigned per game id by a golden-ratio draw (`env::set_mode_mix`, `create_env_for_game`). A mixed mix requires `INDOCOCO_OBS_TEAM=1`.
- **Setters:**
  - New `team_play` places 1–3 cars per team in kickoff-like and rotation spots.
  - New `aerial_pass` puts the ball in the air in front of a teammate after a cross.
  - New `backboard_double_tap` sends the ball at the backboard with a follow-up car.
  - The 1v1-only setters (replay, aerial_defense, demo_threat, air-dribble challenge) set cars 0/1 as before and place the extra cars in support spots 1200–3500 uu behind the ball (`team_setters::place_support_cars`). The 1v1 RNG draws are unchanged.
- **Opponents:** each rollout has one sampled opponent team, and teammates are always the current policy. Megabyte now drives every car of the other team.
- **Metrics** (`Team/*`, each also suffixed ` @2v2` / ` @3v3`): passes, aerial passes, giveaways, air double touches, double taps, teammate bumps and flip resets per game-minute, plus kickoff duplicate share, double commit ratio and last-man-back ratio. `h2h` prints the same block per side under `"team"`.
- **RLBot:** `rlbot.rs` detects a 235-wide policy and turns on team obs.

Tests (`cargo test --release --features torch,ripple`): lib 135/135 (118 previous + 17 new: 8 `team`, 3 `team_rewards`, 2 `combined` spirit, 2 `team_setters`, 2 config), trainer 8/8, `team_obs` 1/1 and `reward_parity` 33/33. The remaining integration tests (`obs_ext` and the others) also passed.
- The config tests check that `tm1.toml` adds the team terms on top of ST36 and that unknown team-list terms are rejected.
- `team_obs` checks the layout, padding and presence, the 1v1→team column map, the orange mirror, the kickoff taker, and shuffle.

### Smoke runs (`/opt/dlami/nvme/tm1_smoke`, nice 19, 4 threads / 32 games / 1 pool, `tm1.toml` + `train_tm1.toml`, league = Galactus 0.5 + Megabyte 0.25 + ST36 1v1 fixed 0.15 at chance 0.4)

All runs loaded the widened seed, exited rc 0, saved a checkpoint, and had no NaN or Inf. They also confirm the logs `Training against external opponent galactus/megabyte` and `fixed opponent ST36_1v1` (the 106→235 remap on load).

| run | mode | steps | `RewardAbs/pass` | `double_tap` | `air_double_touch` | `team_spirit_shift` | `concede_dist` | `double_commit` | passes / aerial passes per game-min | double taps per game-min | double commit ratio | kickoff dup share | last man back |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L2v2 | 2v2 | 6.1M (61 × 100k, ~5 min) | 0.112 | 0.026→0.005 | 0.050 | 0.255→0.242 | 0.22→0.19 | 0.10→0.12 | 2.7 / 0.85 | 0.21→0.04 | 0.068→0.072 | 0.63→0.68 | 0.82→0.84 |
| L3v3 | 3v3 | 6.1M (~6 min) | 0.118→0.108 | 0.022→0.013 | 0.030 | 0.245→0.229 | 0.27→0.22 | 0.11 | 4.2 / 1.5 | 0.24→0.13 | 0.104 | 0.68→0.78 | 0.86→0.87 |
| Lmix | 1/2/3 mix | 1.6M | 0.07→0.09 | 0→0.03 | 0.075 | 0.25→0.23 | 0.11→0.22 | 0.08→0.05 | @2v2 3.0 / 1.2, @3v3 5.8 / 3.4 | @2v2 0.17, @3v3 0.44 | @2v2 0.039, @3v3 0.059 | @2v2 0.2 | @2v2 0.82, @3v3 0.86 |

Values are first 20% → last 20% of iterations where they moved. `Team/tau` was 0.3000 → 0.3016 (it ramps 0.3 per 1B steps). Signed `Reward/pass` was +0.08 to +0.09, positive because completed passes outnumber giveaway penalties. In Lmix the 1v1 arenas emit no `Team/*` (as intended) and `TEAM mode_mix (experience share) [(1, 0.25), (2, 0.4), (3, 0.35)]` is printed.

- **Closest gate:** a 2v2 run with `closest_gate = []` (G0, the first 9 iterations of each) against L2v2:

  | term (RewardAbs) | gated | ungated |
  |---|---|---|
  | `speed_to_ball` | 0.197 | 0.248 |
  | `face_ball` | 0.622 | 0.835 |
  | `shadow_space` | 0.0018 | 0.0026 |

  A non-closest car keeps only the zero-sum opponent-mean part.
- **Launcher dry run** (`dryR`, `R` overridden, `STEPS=300000 CHUNK=100000 WARM_REL=0`, 8-game evals): widen-team, then 3 chunks with mid evals, then finals, then `TEAM_PROMOTE.json`, then the `TEAM_NO_FOLLOWUP` stop. Everything ran end to end in 3.5 min. `mid.jsonl` gets h2h 2v2/3v3 vs BEST-team, Galactus 2v2/3v3/1v1, Megabyte 2v2, and passes per minute and double commit per mode.
- **Baseline of the widened 1v1 policy** (Rust evals, 24 games, kickoffs):

  | opponent | 1v1 | 2v2 | 3v3 |
  |---|---|---|---|
  | Galactus | 22-2 | **0-24** | 1-23 |
  | Megabyte | 19-5 | **0-24** | |

  In 2v2, games end in about 17 s (11 s vs Megabyte): both of our cars drive the slow 1v1 kickoff path, a Galactus car wins the kickoff, and both of our cars chase. That is the double-commit / no-rotation failure TM1 is meant to fix. Read it as a baseline, not as an eval bug: the 1v1 games in the same code path are normal.

### Staged files (repo `experiments/`; the launcher reads `C=~/ippo_runs/code_tm/indococo_ppo_bot`)

- `tm1.toml`: `st36.toml` plus flip_reset 10 (1v1 keeps 70), pass 40, double_tap 400, air_double_touch 30, concede_dist 300, double_commit 2, teammate_proximity 0, `[shadow_box] team_last_back`, and the `[team]` spirit schedule, individual list and gates above.
- `tm1_fr.toml`: phase 2 (flip reset use 30, obtain 0.1, shot bonus 2, goal bonus 8). It is not used by TM1.
- `train_tm1.toml`:
  - PPO: γ 0.995, λ 0.95, 1 epoch, policy and critic bf16 off, ENT 0.016, LR 5e-5 cosine (hold 1.5B, decay 1B, min 0.4). TPI 300k, MB 100k, 384 games, 24 threads, 2 pools.
  - `[team] mode_mix` 0.25 / 0.40 / 0.35 with `obs_shuffle`.
  - Opponents at chance 0.40: past selves 1.0, plus Galactus 0.5, Megabyte 0.25 and the ST36 / ST25 1v1 finals at 0.15 each (appended by the launcher). Ripple is excluded because it is 1v1 only.
  - Setters: kickoff 0.05, random 0.10 + 0.10, team_play 0.25, replay 0.15, aerial_defense 0.08, demo_threat 0.05, aerial_pass 0.12, backboard_double_tap 0.07, air_near_ball 0.03.
- `tm_TM1.env`: STEPS 3B, CHUNK 100M, 20M critic-only warm-up, B0 = the binary above, START_CK as above.
- `team_launch.sh`:
  - Fresh start: widen-team into `exp_<RUN>/seed`, then the checkpoint at the start step. `team_best` = the widened seed if none is set.
  - Per chunk: 200 games of Rust h2h vs BEST-team in 2v2 and 3v3, Galactus 100 games each in 2v2 and 3v3 and 200 games in 1v1, and Megabyte 2v2 100 games.
  - Guard: 2 chunks in a row under 40% in 2v2 vs BEST-team roll back to the best chunk.
  - Finals: 500 games per mode vs BEST-team plus Galactus (candidate and BEST-team), 1v1 Galactus, and Megabyte 2v2.
  - Team gate (recommendation): mean h2h ≥ 0.52 with each mode ≥ 0.48, and Galactus per mode not more than 0.04 under BEST-team.
  - Follow-ups come from `TEAM_QUEUE`, or `<RUN>r`, with `START_IS_TEAM=1`. Stop with `touch ~/ippo_runs/TEAM_NO_FOLLOWUP`.

Launch (do not start without the owner's go; a new tmux, never `indococo` / `ippo_1v1`):

```sh
mkdir -p ~/ippo_runs/code_tm/indococo_ppo_bot && cp -r /opt/dlami/nvme/ic_ppo/indococo_ppo_bot/{experiments,config} ~/ippo_runs/code_tm/indococo_ppo_bot/
tmux new -d -s ippo_team 'cd ~/ippo_runs && RUN=TM1 VARIANT=TM1 bash ~/ippo_runs/code_tm/indococo_ppo_bot/experiments/team_launch.sh 2>&1 | tee -a ~/ippo_runs/team_driver.log'
```

### Cross-exam note — TM1 (2v2/3v3)

- **Discord research (read-only, the TM1 brief):**
  - Team spirit is ramped, not fixed: about 0.3 → 0.9, OpenAI Five style; Ripple / Matrix end at full spirit with zero-sum.
  - Ballchasing is the dominant 2v2/3v3 failure, so approach terms are paid only to the closest car instead of adding a spacing penalty. An archived spacing penalty at weight 12 made 3v3 avoid the ball, so `teammate_proximity` stays 0.
  - An ungated pass reward of 150 reduced passing. Passes are paid only after the team keeps or scores, and they are capped.
  - Necto's distance-scaled concede penalty is used for rotation.
  - The community extended obs is used: per-car relative position and velocity in our frame, presence and demo flags, distance ranks, closest-to-ball and kickoff-taker flags, padded fixed slots. An attention net (Necto style) is out of scope for TM1.
- **Why 1v1 stays in the mix (25% of experience):** one shared policy should keep 1v1 skill. 1v1 rewards are bit-identical (no spirit, no gates, since the gates pass every car when it is alone on its team), so the 1v1 Galactus number per chunk is the regression check.
- **Risks and watch items:**
  - Kickoff duplicate share. Smoke runs start at 0.6–0.8, so both cars go; it should fall.
  - Double commit ratio, and teammate bumps per game-min (13.6 in 3v3).
  - Giveaways vs passes: 7–8 giveaways vs 2.7–4.2 passes per game-min at the start.
  - `air_double_touch` farming through air dribbles (6 per game-min, capped at 2 per sequence; cut the weight first if it climbs).
  - The flip-reset rate collapsing because flip_reset is 10, not 70 (phase 2 is `tm1_fr.toml`).
  - The 1v1 Galactus number drifting down.
  - Throughput: 3v3 ran at ~15.7k sps vs 2v2 ~29k sps at 4 threads.
- **Success bar for TM1** (vs `team_best` = the widened ST36):
  - h2h ≥ 52% mean over 2v2 / 3v3.
  - Galactus 2v2 / 3v3 above the 0% baseline and climbing.
  - Kickoff duplicate and double commit falling, passes per game-min rising.
  - 1v1 Galactus no more than 0.05 below the seed's.

## TM2 (queued, not started): team mechanics on top of TM1 (2026-11-14)

**Status 2026-11-14 ~10:50 PM ET:** queued. `~/ippo_runs/TEAM_QUEUE` = `TM2 TM2`, so the team launcher starts TM2 by itself once TM1's finals finish (TM1 training ends ~2:10 AM ET, finals/handoff ~2:20–2:25 AM ET). Commit `620e718` adds the code. The binary is `/opt/dlami/nvme/ippo_bins/indococo-train-tm2-620e718` (sha256 `d966ab8feafe88bdde2deb38db7aebc0cc25e03410d185d65f97eb6e14dccd18`, features `torch,ripple`, built at nice 19).

### team_best becomes TM1's final (user-approved, automatic)

- `experiments/tm_TM2.env` runs a pre-TM2 hook each time the launcher sources it. The hook fires only when `$R/tm1_final/DONE` exists and TM1's final checkpoint (`TM1F`) is set and differs from the current `team_best/FINAL_CKPT`.
- When it fires, it appends the old value to `team_best/HISTORY`, then writes `team_best/FINAL_CKPT = TM1F` atomically (tmp + `mv -f`). So TM2's guard, its h2h mids and the TEAM_PROMOTE gate all compare against the TM1 final.
- `TM1F` comes from `tm1_final/FINAL_CKPT`. If that is missing, it falls back to the best chunk in `exp_TM1/mid.jsonl`.
- TM2 also warm-starts from `TM1F` (`START_CK`, `START_IS_TEAM=1`, so no re-widening), and TM1's final joins the league as an extra opponent (`TM1_final` 0.3).
- This is the only automatic write to `team_best`. TEAM_PROMOTE is still a recommendation only.

### What changed vs TM1 (`tm2.toml` extends `tm1_fr.toml`; `train_tm2.toml`; `tm_TM2.env`)

All of items a–f made it:

- **a) `flip_reset_use.goal_requires_use = true`.**
  - The shot and goal bonuses now pay only if the held reset was actually used: the use payout must be > 0. Before this, any goal scored while holding a reset paid, which leaked credit.
  - goal_bonus 13.3 × weight 30 ≈ 400.
  - Obtain is paid once per flight (`max_obtains_per_flight 1`, `flip_reset.obtain_decay 0`).
  - New test: `goal_requires_use_gates_shot_and_goal`.
- **b) `reset_shot` setter, share 0.05.** It reuses AirNearBall with `attack_y` [2000, 4300] and a goalward carry. When the new fields are unset, the RNG order is unchanged.
- **c) Double tap backboard helper.**
  - `[team.double_tap] backboard_helper 0.05` × weight 400 = 20.
  - It pays once per ground-free sequence, only for a hit on the opponent backboard at z > 600 after our touch.
  - Double-tap goal stays 400, assister share 0.5.
- **d) `air_double_touch` needs a different car** (`l.car != rec.car`), weight 20. **Metric change:** the Team "Air double touches" number no longer counts same-car air dribbles, so TM2 values are not comparable with TM1's.
- **e) New `musty` reward, weight 40.**
  - It is individual (no spirit blend), not zero-sum, and under the no-double-commit gate.
  - It arms on a backflip dodge start (ang_vel·right ≤ −3 rad/s; sign verified in RocketSim) while airborne. The car must have ≥ 0.25 s since its jump or a reset this flight, and the ball must be above the roof.
  - On a touch within 0.35 s it pays min(1, goalward Δv / 2500) if Δv ≥ 900, plus goal_bonus 3 if the team scores within 3 s.
  - A ground backflip pays 0; there is a test for this, because ground musty was farmed in V2.
  - Also adds a `musty_setup` setter at 0.03.
- **f) `airdribble` and `airdribble_seq` cut 30%**, from 50 to 35 each.
- **Team settings:**
  - Spirit is held at 0.9 (`[[0.0, 0.9]]`). This fixes the bug where a follow-up run restarted the TM1 ramp at tau 0.3, because `spirit_origin` is the run start.
  - `individual` and `no_double_commit_gate` now include flip_reset, flip_reset_use and musty.
- **Setters:** kickoff .05, random .08, random_ground .08, team_play .20, replay .12, aerial_defense .08, demo_threat .05, aerial_pass .12, backboard_double_tap .10, reset_shot .05, musty_setup .03, air_near_ball .02, air_reset .02. The mechanic share is 0.22.
- **Mix and length:**
  - mode_mix 1v1/2v2/3v3 = 0.35/0.40/0.25.
  - STEPS 3B, chunk 100M, LR 5e-5 (hold 1.5B, decay 1B, min 0.4×).
  - League: Galactus 0.8, Megabyte 0.25, ST25 1v1 0.25, TM1_final 0.3.
- **New eval:** every mid and the finals also run a 1v1 h2h vs ST25 (`h2h_1v1_st25` in mid.jsonl and TEAM_PROMOTE.json). This is the regression check against the 1v1 BEST.
- **Not in TM2:** ball-prediction obs. That is a TM3 candidate (see below).

### Tests and validation

- `cargo test` with CUDA hidden passed:
  - lib 143
  - trainer bin 9
  - integration: expert_sim 1, flip_reset_sim 4, obs_ext 1, reset_curriculum_sim 2, reward_parity 33, team_obs 1
- The new tests cover:
  - the musty reward (5, including the ground backflip)
  - goal_requires_use
  - the different-car air double touch
  - building tm2.toml
  - the reset_shot / musty_setup setters
  - parsing `train_tm2.toml`
- **Dry run** with the TM2 binary through `team_launch.sh` (`/opt/dlami/nvme/tm2_smoke`, nice 19, 4 threads / 16 games, minibatch 10k to stay small next to TM1 on the GPU):
  - It started from the TM1 best chunk with mode_mix 0.35/0.40/0.25 and finished a chunk.
  - The full mid eval ran, including 1v1 vs ST25.
  - musty, musty_setup, flip_reset_use, double_tap and air_double_touch all show up in the metrics.
  - An earlier dry run with the default 100k minibatch hit a CUDA OOM next to TM1 (TM1 was not affected). Don't dry-run at full size while a team run trains.
- **Safety net:** before the new binary existed, a config-only TM2 on `tm1-fada713` was installed and checked. To fall back, set `B0=/opt/dlami/nvme/ippo_bins/indococo-train-tm1-fada713` and drop the new keys (musty, `goal_requires_use`, `[team.double_tap]`, reset_shot / musty_setup).

### Cross-exam note — TM2

- **Discord (read-only):**
  - Galactus devs value a double tap at about 1/3 of a goal, which is why it stays 400 with assist 0.5.
  - Mechanical rewards are run at spirit about 0.5 elsewhere. We keep them `individual`, so they skip the blend, with spirit 0.9 for the rest.
  - Ground musty was farmed in V2, which is why musty is air / post-reset only.
  - Mode-mix experiments in the community were mixed, so the 1v1 share stays high (0.35).
- **Research:**
  - Opti pays a reset goal at about 0.5× a normal goal.
  - Flicks are best scored by ball exit velocity (goalward Δv), not by touching.
  - A 35/40/25-ish mode mix.
  - About 700 uu teammate spacing as the reference.
- **Code review:**
  - Spirit-reset bug: fixed by a constant 0.9.
  - flip_reset_use credit leak: fixed by goal_requires_use.
  - airdribble overweighted vs team play: cut 30%.
  - Same-car air double touch: fixed (item d).
- **Ball-prediction bench:** a 6 s RocketSim ball prediction per step costs about 5–6% throughput uncached, vs about 1% cached (recompute only on touch or bounce). It goes to TM3 with a cache.
- **Watch items for TM2:**
  - Musty and reset-shot rates (farming shows as high pay with no goals).
  - h2h vs team_best (= TM1 final) ≥ 52%.
  - 1v1 vs ST25 not collapsing.
  - Galactus 2v2/3v3 above 0.
  - Double commit and kickoff duplicates not rising.

## TM1 results: team training from ST36, team BEST = TM1 final (2026-11-15)

Final checkpoint `exp_TM1/checkpoints/1794725270` (24275M steps), exported as
`checkpoints_to_test/tm1_24275M`. Team gate (`tm1_final/TEAM_PROMOTE.json`,
recommendation only) said promote. The user approved it, and `team_best/FINAL_CKPT`
switched to the TM1 final when TM2 started (the previous value, `team_best/seed_TM1`,
is kept in `team_best/HISTORY`). Finals are in `~/ippo_runs/tm1_final/`. The binary
is `indococo-train-tm1-fada713` and all games are decisive (0 draws).

| Eval | TM1 final | Old team BEST (`seed_TM1`, widened 1v1) |
|---|---|---|
| h2h 2v2 vs old BEST (504 games) | **85.7%** (432-72) | - |
| h2h 3v3 vs old BEST (504 games) | **88.5%** (446-58) | - |
| Galactus 2v2 (256) | 5.9% (15-241) | 2.3% (6-250) |
| Galactus 3v3 (256) | 2.0% (5-251) | 0.4% (1-255) |
| Galactus 1v1 (504) | 60.9% (307-197) | - |
| Megabyte 2v2 (256) | 8.2% (21-235) | - |
| Megabyte 3v3 (256, run Nov 15) | 3.5% (9-247) | - |
| 1v1 vs ST25 (500, run Nov 15) | **46.8%** (234-266) | - |

Team stats from the h2h finals (TM1 final vs old BEST):

- 2v2: passes/min 1.27 vs 0.95, aerial passes/min 0.64 vs 0.26, last man back 0.91 vs 0.71, double commit 2.9% vs 7.3%.
- 3v3: passes/min 2.16 vs 1.39, aerial passes/min 0.94 vs 0.44, last man back 0.96 vs 0.76, double commit 5.1% vs 10.9%.
- Kickoff duplicate share: 17% vs 27% in 2v2, but 39% vs 21% in 3v3.

The air double touches in these numbers still count one car touching the ball twice
in a row. TM2 fixed this, so TM2's figures are not comparable.

1v1 vs ST25 (`~/ippo_runs/tm1final_vs_st25/`): rust `h2h` with `INDOCOCO_OBS_TEAM=1
INDOCOCO_OBS_EXT=1 INDOCOCO_TEAM_SIZE=1`, 500 games, 10 threads, nice 19. ST25
(106-wide) is loaded through `team_col_of_1v1` with zero new columns, so its 1v1
logits are unchanged. Flip resets were 5 for TM1 and 2 for ST25. Demos against
TM1 were 139 and against ST25 109. Mid-run (22421M), TM1 scored 43.8% (219-281).
TM1 is still below the 1v1 BEST, which is why TM2 raised the 1v1 share of the
mode mix to 35%. ST25 stays the 1v1 BEST and the RLBot 1v1 bot.

Megabyte 3v3 was missing from the finals (the TM1 launcher only ran 2v2). It was
added with `megabyte-h2h`, team size 3, 250 games, 8 threads, saved as
`tm1_final/mega_3v3.json`. Both external team bots still beat TM1 in team modes,
and Galactus most of all. Galactus stays the main target.

## TM2 results: team mechanics on top of TM1, team BEST = TM2 final (2026-11-15)

Final checkpoint `exp_TM2/checkpoints/1794776924` (27275M steps), exported as
`checkpoints_to_test/tm2_27275M`. Team gate (`tm2_final/TEAM_PROMOTE.json`,
recommendation only) said promote. The user approved it on 2026-11-15 5:18 PM ET,
and `team_best/FINAL_CKPT` was switched by hand to the TM2 final (the previous
value, `exp_TM1/checkpoints/1794725270`, is kept in `team_best/HISTORY`). Finals
are in `~/ippo_runs/tm2_final/`. The binary is `indococo-train-tm2-620e718` and
all games are decisive (0 draws).

| Eval | TM2 final | Old team BEST (TM1 final) |
|---|---|---|
| h2h 2v2 vs old BEST (504 games) | **61.1%** (308-196) | - |
| h2h 3v3 vs old BEST (504 games) | **60.9%** (307-197) | - |
| Galactus 2v2 (256) | 8.6% (22-234) | 5.5% (14-242) |
| Galactus 3v3 (256) | 3.1% (8-248) | 2.3% (6-250) |
| Galactus 1v1 (504) | 55.2% (278-226) | - |
| Megabyte 2v2 (256) | 10.5% (27-229) | - |
| 1v1 vs ST25 (504) | 51.2% (258-246) | - |

Team stats from the h2h finals (TM2 final vs TM1 final):

- 2v2: passes/min 1.26 vs 1.13, aerial passes/min 0.54 vs 0.53, last man back 0.91 vs 0.85, double commit 2.9% vs 4.0%, kickoff duplicate share 6.3% vs 12.9%, double taps 8 vs 2. Flip resets still about zero.
- 3v3: passes/min 1.92 vs 1.45, aerial passes/min 1.05 vs 0.77, last man back 0.95 vs 0.90, double commit 4.1% vs 5.2%, kickoff duplicate share 11.3% vs 30.4%, double taps 11 vs 6.

TM3 was already running when this switch happened. `team_launch.sh` reads
`team_best/FINAL_CKPT` once into `$BT` at the start of a run, so TM3's remaining
mids, the 2-chunk guard and TM3 finals still compare against the TM1 final. The
next follow-up (TM4) will pick up the TM2 final as BEST-team without a restart.
ST25 stays the 1v1 BEST.

## TM3 (queued after TM2): ball prediction + nearest big pad, obs-only change (2026-11-15)

TM3 is TM2 with a wider observation and nothing else. It starts from TM2's final,
and TM2's rewards, setters, mode mix (35/40/25) and PPO settings stay as they are
(`REWARD_TMPL=tm2.toml`, `TRAIN_TMPL=train_tm2.toml`). It runs for 3B steps.

- Queue: `~/ippo_runs/TEAM_QUEUE` = `TM3 TM3`.
- Binary: `/opt/dlami/nvme/ippo_bins/indococo-train-tm3-36c7497`, sha256 `118154d8a1dc27fbe22f7d610c1a60c1470311280a566a11a9218f9361382569`.
- Code: commit `36c7497`.

### Obs layout (`INDOCOCO_OBS_PRED=1`, needs `INDOCOCO_OBS_TEAM=1`): 235 → 270

- `[235, 265)`: 5 ball-prediction slices at +32/64/120/240/480 ticks (0.27/0.53/1/2/4 s).
  - Each slice is position (`POS_COEF`) and velocity (`LIN_VEL_COEF`), with no angular velocity.
  - Orange sees them mirrored like the live ball.
  - The rollout uses a ball-only RocketSim arena built with `Arena::new(Soccar)`, the training config (quantized, ball rotation on). It has no cars.
  - After the ball crosses a goal line, the crossing row repeats to the end of the horizon.
- `[265, 270)`: the nearest active big pad (of the 6).
  - Its position relative to our car in our car frame (/4096), its distance (/2300), and an active flag.
  - If no big pad is active, it uses the pad that respawns soonest, with flag 0.
- **Cache (`obs::PredCache`, one per env obs builder):**
  - It owns its ball-only arena, like Ripple's forecast arena, and keeps rows every 8 ticks out to +480.
  - It extends by 8 ticks per step when all of these hold: the live ball matches cached row 1 within 1 uu and 0.1 rad/s, the tick gap is exactly 8, there is no `CarHitBall` event, no new kickoff and no goal.
  - Otherwise it rebuilds all 480 ticks. That covers a touch, goal, kickoff, an episode reset (setters, teleports) and any mismatch.
  - Stateless callers (`build_full`) use the uncached rollout through a thread-local arena.
- **Other code:**
  - `load_net_any` has a new 235-wide branch: `widen_safetensors(235, 270)`, which adds zero rows at the end.
  - The 106-wide 1v1 remap now targets 270, still with zeros past column 235.
  - `rlbot.rs` detects width 270 and turns on team and prediction obs. This is code only; the RLBot pack was not rebuilt or touched. The bot would run the same rollout at runtime from its embedded meshes. Its `cargo check --features rlbot` passes.
- **Normalization:** there is none over the obs vector. stats.toml holds only return stats.

### Warm start, league, evals

- **Warm start:** `widen-pred` adds 35 zero first-layer rows to both actor and critic, and copies everything else. A source that is already 270-wide is copied as is.
  - The launcher runs it when `OBS_PRED=1` and `START_IS_TEAM=1`.
  - Adam starts fresh (only the bpks are copied), and the critic warm-up is 20M (`WARM_REL`).
  - `exp_TM3/policy_versions` starts empty, so every past self is 270-wide. Past-version loading in rlgymppo has no width adaptation.
- **League:** TM2's league plus the TM2 final.
  - Past selves 1.0, Galactus 0.8, Megabyte 0.25, all at chance 0.40.
  - Fixed opponents: ST25 0.25 (106-wide), TM1 final 0.3 and TM2 final 0.3 (235-wide). All three are widened on load.
- **Evals:**
  - The launcher exports `INDOCOCO_OBS_PRED=${OBS_PRED:-0}` for every variant, so a re-exec never inherits it.
  - Every TM3 mid, final and cross eval runs on the TM3 binary.
  - A 235-wide or 106-wide checkpoint can be loaded by the TM3 binary, but a TM3 checkpoint cannot be loaded by older binaries.
  - BEST-team stays `team_best/FINAL_CKPT`. It was the TM1 final when TM3 started; on 2026-11-15 5:21 PM ET it was changed by hand to the TM2 final. TM3's in-memory `$BT` is still the TM1 final (see TM2 results).
- **Rewards check:** TM2's metrics at queue time (about 24.48B steps) show no backboard-helper farming. The double-tap reward is flat at about 0.02, and double taps per game-minute track goals per minute. So `backboard_helper` stays 0.05 and there is no tm3.toml.

### Tests and validation (CUDA hidden, nice 19)

- **Suite:**
  - lib 143
  - trainer bin 10, including the new `widen_pred_zero_rows_keep_the_function`
  - integration: expert_sim 1, flip_reset_sim 4, obs_ext 1, `pred_obs` 1 (new), reset_curriculum_sim 2, reward_parity 33, team_obs 1
- **`pred_obs` covers:**
  - Width 270 in 1v1, 2v2 and 3v3, with the head identical to `build_team`.
  - The env obs equals a fresh builder or `PredCache` fed the same states.
  - Orange mirroring.
  - The uncached rollout equals a direct free-ball arena tick for tick.
  - The goal freeze.
  - With no active big pad: flag 0, using the pad that respawns soonest.
  - The cache both extends and rebuilds.
  - Cached (continuous) vs re-seeded rollouts agree closely in position. Velocity can differ by up to about 100 uu/s around wall or corner contacts.
- **`widen-pred` on TM2's checkpoint at 24385M (real env obs, 1v1/2v2/3v3):**
  - Actor and critic first layers are exact: source rows bit for bit, then exact zeros.
  - Max |logit diff| and |value diff| are 0.0.
- **Dry run through `team_launch.sh`** (`/opt/dlami/nvme/tm3_smoke/dryR`, RUN=TM3DRY2, 4 threads, 16 games, minibatch 10k):
  - `widen-pred` seed, then train with the obs reported as `obs_pred true, obs width 270`.
  - Fixed opponents ST25 (106), TM1 final and TM2 final (235) all load.
  - Two chunks with full mid evals: h2h vs the 235-wide BEST-team, Galactus 1v1/2v2/3v3, Megabyte 2v2 and 1v1 vs ST25.
  - Finals, including export, all ran.
  - A first dry run with the default 20M critic warm-up stays in warm-up past `iterations`, as designed. It was stopped by PID and rerun with `WARM_REL=0`.

### Measured cost (smoke, next to TM2, nice 19)

- **Prediction cost:** 21–23 µs per env step with the real policy (`PRED_STATS`). The cache rebuilds on 9.2–9.8% of steps, about the ball-touch rate.
  - One 480-tick rollout costs 160–320 µs. An 8-tick extension costs about 4–5 µs.
  - In the microbench with random actions, the live `env.step` was 43/70/98 µs per step in 1v1/2v2/3v3.
- **Small-config A/B:** 8 threads, 64 games, 100k-step iterations, 3 alternating pairs, medians of 15 iterations each.
  - Env step time went from 0.776 to 0.940 s (+21%).
  - Collection wall time went from 2.60 to 3.44 s.
  - Overall sps went from 28.2k to 23.2k (−18%). The first A/B pass was noisier, at about −35%.
- **Why the A/B overstates it:**
  - This config is env-bound, unlike production.
  - The smoke threads ran at nice 19 against TM2's 24 threads, which inflates any CPU cost.
  - "Collect/inference time" includes the delayed env phase, so it rises too.
- **Production estimate** (24 threads, 384 games):
  - TM2 spends about 1.0 s of a 4.5 s iteration stepping envs.
  - About 120k env steps per iteration × 21 µs over 24 threads is about 0.1 s of extra wall time.
  - That works out to a few percent of overall sps, possibly more if the contention seen in the smoke carries over.
  - **This is above the ~1% from the TM2 bench.** TM3's real cost will show as its `Throughput/overall` vs TM2's 70–80k.
  - If it is too high, the 480-tick slice is the lever: a 240-tick tail halves the rebuild cost.

### Cross-exam note — TM3

- **Code:**
  - The design is above, with new columns at the end so every older checkpoint maps on with zeros.
  - Risks:
    - Past selves load without width adaptation, so policy_versions must start empty.
    - Older binaries can't load TM3 checkpoints, so all cross evals use the TM3 binary.
    - The RLBot pack would need a rebuilt bot that runs the rollout at runtime.
  - Cost: estimated at about 1% before this run, now measured as above.
- **Research:**
  - Ripple uses RocketSim no-car ball slices (Ripple goes to 5 s; RLBot's ball prediction to 6 s).
  - There is no public ablation showing ball prediction helps.
  - Zero-initialized new input columns preserve the function exactly.
  - The longer horizon (+480 ticks instead of Galactus's +240) is meant to help reads on backboards and double taps.
- **Discord (read-only):**
  - Galactus V1.2 added ball prediction, and V1.4 trimmed the slices.
  - SoldierDoge considered 0.25/0.5/0.75/1/2/3 s and was unsure whether ball prediction helped.
  - SoldierDoge found relative boost locations helped somewhat. Kaiyotech removed pad distances as noise. So TM3 keeps a single nearest big pad rather than all pads.
  - On widening, people zero the new columns and reset Adam, which is what TM3 does.
- **Watch items for TM3:**
  - Throughput vs TM2.
  - h2h vs BEST-team ≥ 52%, and 1v1 vs ST25 not dropping.
  - Galactus 2v2/3v3.
  - Double taps, aerial passes and backboard reads (double taps per game-minute, Aerial Goals).
  - Rebuild share in `PRED_STATS`. It is printed at the end of each training chunk in `exp_TM3/logs/train.log`.

## TM4-pre: Nexto / Necto in Rust, team baselines, the Galactus harness gap (2026-11-15)

Not a run. Code, evals and a launcher copy for a TM4 with Nexto and Necto in the league. TM2 (tmux `ippo_team`) and the queued TM3 were not touched: same `TEAM_QUEUE`, binaries and `team_launch.sh`.

### Code (commit 664faf7, binary `/opt/dlami/nvme/ippo_bins/indococo-train-tm4pre-664faf7`)

- sha256 `dcda5b1f06399672808c44a747ed72c1f6489c4d7d88ecce2675f58f6acfcd0e`. Built from 664faf7 in a separate target dir (`/opt/dlami/nvme/tm4pre/target`) at nice 19.
- `src/nectofam.rs`: Nexto and Necto from their own TorchScript files (`~/eval_bots/{nexto,necto}`) on LibTorch.
  - **CPU only by default.** The released files keep CPU constants inside `forward`, and Nexto fails on CUDA ("mat1 is on cpu"). `NF_DEVICE=cuda` opts in. Both nets are small, so no GPU is used.
  - Obs builders are ports of `nexto_obs.py` / `necto_obs.py` in f64, including Necto's demo saw-tooth and pad timers and Nexto's rotation into the car frame. Pads use rlgym `BOOST_LOCATIONS` order.
  - Actions: Nexto's 90-row table; Necto's 5 heads (pitch = throttle, yaw/roll from steer and handbrake).
  - `NfBot` replays `bot.py` tick by tick. The obs is built 1 tick after each 8-tick boundary, and the controls apply **6 ticks later for Nexto and 7 for Necto** (`ticks >= 7` / `>= 8` in `bot.py`). There is no 1-tick delay.
  - The kickoff taker plays the scripted speedflip (Left goes), and Nexto samples at beta 0.5 during kickoffs.
  - The taker tolerance is 180 uu instead of `bot.py`'s 10. Jittered spawns differ by up to about 170 uu, and the real spawns are at least about 570 uu apart, so this picks the same taker as the real game.
- `nexto-h2h` / `necto-h2h <ckpt> <bot dir> [games] [threads] [dump.jsonl]`:
  - The team size comes from `INDOCOCO_TEAM_SIZE`. Any checkpoint width works with the usual `INDOCOCO_OBS_*` flags (106 / 235, or 270 with `INDOCOCO_OBS_PRED=1`, widened on load).
  - Games start from kickoffs, both sides, first goal wins; 300 s or 30 s without a touch is a draw.
  - The learner plays greedy.
  - `NF_STOCHASTIC=<p>` is the share of games in which the bot samples every decision. `NF_KICKOFF=0` turns the kickoff script off.
- **Kickoff spawn jitter.** Each car moves up to 60 uu and turns up to 4°, as in `tools/pool_eval`. It is on by default for `nexto-h2h` / `necto-h2h`. `H2H_JITTER=1` turns it on for `galactus-h2h` / `megabyte-h2h`, where it stays off by default so old numbers remain comparable.
- **League.** `[[opponents.external]] kind = "nexto" | "necto"`, `path = <bot dir>`, `weight`, and an optional `stochastic` (the share of episodes the bot samples).
  - Action delay is 6 / 7. Necto's timers are kept per game and car, keyed by the collector's game state.
  - There is no scripted kickoff in training: the collector asks once per 8-tick interval, so the nets play their own kickoffs.
  - **Per-mode weights are not possible without collector work.** One opponent is drawn per rollout for all arenas, and the arenas mix 1v1 / 2v2 / 3v3.
- `tools/nectofam/parity.py` replays a decision dump through the bots' own Python obs code and TorchScript. Each (game, car) is replayed in order from a fresh builder.

### Parity (Rust vs the bots' Python, 1000–3000 dumped decisions per row)

| bot | mode | max \|obs diff\| | max rel. logit diff (py obs / rust obs) | greedy argmax |
|---|---|---|---|---|
| Nexto | 1v1 | 6.5e-6 | 6.7e-5 / 5.4e-5 | 1463/1463 |
| Nexto | 2v2 | 3.5e-6 | 1.2e-4 / 3.7e-5 | 2126/2126 |
| Nexto | 3v3 | 2.6e-6 | 6.2e-5 / 3.6e-5 | 1428/1428 |
| Necto | 1v1 | 2.3e-7 | 1.3e-5 / 1.3e-5 | 1456/1456 |
| Necto | 2v2 | 2.4e-7 | 8.8e-6 / 8.8e-6 | 2726/2726 |
| Necto | 3v3 | 2.4e-7 | 8.6e-6 / 8.6e-6 | 2103/2103 |

- Logit diffs are relative to max(1, |logit|). The second number is TorchScript on the Rust obs vs the Rust logits, so it is the LibTorch vs PyTorch floor. Nexto 2v2's 1.2e-4 comes from f32 vs f64 obs rounding.
- Sampled decisions (Nexto kickoffs, `NF_STOCHASTIC` games) are left out of the argmax count.
- Tests: lib 146, trainer bin 10, and integration (expert_sim 1, flip_reset_sim 4, obs_ext 1, pred_obs 1, reset_curriculum_sim 2, reward_parity 33, team_obs 1) all pass with CUDA hidden.
- League smoke (`/opt/dlami/nvme/tm4pre/league_smoke`, TM2 checkpoint, chance 1.0, 4 threads / 32 games / 20k-step iterations): both kinds load and train ("Training against external opponent nexto / necto") with no panics.

### Baselines (nice 19, CPU bots, 4 threads, jittered kickoffs, greedy both sides; decisive win rate, ±3.5 pts at 200 games)

TM1 final is `exp_TM1/checkpoints/1794725270`. "TM2 now" is `exp_TM2/checkpoints/1794762140` (26389.4M). Both are 235-wide; the 1v1 rows run them at team size 1.

| policy | Nexto 1v1 | Nexto 2v2 | Nexto 3v3 | Necto 1v1 | Necto 2v2 | Necto 3v3 |
|---|---|---|---|---|---|---|
| TM1 final | 83.5 (167-33) | **30.0** (60-140) | **16.5** (33-167) | 99.0 | 69.5 (139-61) | 62.5 (125-75) |
| TM2 now | 82.5 (165-35) | **37.5** (75-125) | **16.5** (33-167) | 92.5 | 80.5 (161-39) | 72.5 (145-55) |
| ST25 (1v1) | 90.5 (181-19) | – | – | 96.5 | – | – |

- TM2 with `INDOCOCO_OBS_PRED=1` (widened to 270 on load) vs Nexto 2v2 scored 44-56 over 100 games, the same function within noise.
- ST25 vs Nexto 1v1 without jitter: 89.5%.
- The 1v1 numbers match the Python pool (ST25: Nexto 92.5, Necto 99.25).
- **Nexto is the team bot we lose to: about 1 in 6 games in 3v3, 1 in 3 in 2v2, and TM2 did not move 3v3.** Necto is weaker than us in sim in every mode.
- The user's real-game report has TM2 losing badly to Necto in 2v2/3v3 as well. The sim says otherwise, so real-game Necto (RLBot timing, its real kickoff phase, our bot's own latency there) needs a check before weighting the league on it.

### Galactus harness gap (TM1 60.9% in team galactus-h2h at size 1, ST25 40.8% in the Python pool, yet ST25 beat TM1 53-47)

400 games each, Rust `galactus-h2h`, greedy:

| run | result |
|---|---|
| ST25, plain 1v1 env (TM3 binary) | 66.0% |
| ST25, team-ext env at size 1 | 67.5% |
| ST25, team env with spawn jitter (tm4pre) | 65.5% |
| ST25 on the Nov 4 binary (`code_fr9/bin/indococo-train-gal`) | 65.5% |
| ST25 on `indococo-train-gal4` | 70.25% |
| ST2 final (TM3 binary; Nov 4: 16.25% Rust, 20.8% Python) | 14.25% |
| TM1 at size 1, no jitter / jitter | 63.5% / 58.5% |

- **The two numbers come from different harnesses.** On the Rust harness ST25 scores 66% and TM1 61–63.5%, so ST25 is ahead there too, consistent with the 53-47 h2h. The contradiction only appears when TM1's Rust number is set against ST25's Python number (40.8; the botpack5 Galactus 40.25 agrees with Python).
- **What it is not:**
  - The team env (66.0 vs 67.5).
  - A change in the Rust port: ST2 still scores 14–16%, and ST25 scores 65.5% on the Nov 4 binary.
  - Deterministic replays: the Python pool jitters spawns because two greedy bots would otherwise replay 10 games, but jitter leaves ST25 at 65.5%.
- **Most likely:** policies trained against the Rust Galactus port, which has been about 20–26% of the 1v1 league since ST4, exploit behaviour specific to the port. The two harnesses agreed for ST2, before that training (16 vs 21). They now differ by about 25 points for ST25.
- **Consequence:** Rust Galactus win rates overstate strength against the real bot for every ST/TM policy. Use them only to compare policies within one harness.
- Next check (not run): ST25 and TM1 through the Python Galactus with jitter off, and a Rust-vs-Python Galactus action diff on a dumped ST25 game (`galactus-h2h ... dump`), to find what is being exploited.

### Launcher copy and how to switch (not installed)

`experiments/team_launch_tm4pre.sh` is `team_launch.sh` plus:

- `NEXTO_WEIGHT` / `NECTO_WEIGHT` (and `NEXTO_STOCH` / `NECTO_STOCH`) league entries.
- Nexto and Necto 2v2 / 3v3 at every mid (`NF_MID_GAMES`, default 150) and at finals (`NF_FIN_GAMES`, default 500), for both the candidate and BEST-team.
- These evals run on `EVAL_BIN`, by default the run's own binary, so B0 has to be tm4pre or later.
- Galactus / Megabyte with `GAL_JITTER=1` (0 restores the old protocol).
- **Candidate score** = 0.5 × mean(h2h 2v2, h2h 3v3 vs BEST-team) + 0.5 × the mean of the external team rates present (Nexto, Necto, Galactus in 2v2 / 3v3).
- The gate also requires that external mean to be no more than 0.04 below BEST-team's. TEAM_PROMOTE stays a recommendation.

`experiments/tm_TM4draft.env` is a draft of the proposed league: TM3 final start, OBS_PRED=1, past selves 1.0, Nexto 0.8 (20% of its episodes sampled), Necto 0.4, Galactus 0.6, Megabyte 0.25, ST25 0.15, TM2 final 0.3, OPPCH 0.50, 9B steps, B0 = tm4pre. It is not queued.

To switch, between runs only and never under a running trainer: the chain re-execs only its own file, so atomically replace `~/ippo_runs/code_tm/indococo_ppo_bot/experiments/team_launch.sh` with `team_launch_tm4pre.sh` (copy to a temp file, `bash -n`, then `mv -f`; the running bash keeps the old file open on fd 255), copy the variant env in the same way, and queue `RUN VARIANT` in `TEAM_QUEUE`. Do not start a second chain in a separate tmux. Done for TM4: see "TM4 — Cross-exam note".

## TM4 — Cross-exam note: Nexto / Necto league, 3v3-heavy, 6.5B steps (queued after TM3, 2026-11-16)

Queued as `TM4 TM4` in `~/ippo_runs/TEAM_QUEUE`. The chain's `team_launch.sh` (code_tm) was atomically replaced by `team_launch_tm4pre.sh` while TM3 trained (old copy kept as `team_launch.sh.bak_tm3`). The running TM3 bash keeps reading the old file through fd 255 and only picks up the new launcher when it re-execs for the follow-up after TM3's finals. TM3's mid evals and finals therefore still run on the old launcher. Config: `experiments/tm_TM4.env` and `experiments/train_tm4.toml`.

**Discord (read-only):**
- Training on Nexto overfits to it. SoldierDoge and THEBIGTHREE used Nexto at 5–20% early, then removed it. cat warned that using Nexto as the metric overfits too.
- Team spirit: 0.6 shipped (Necto), and 0.7–0.8 was suggested.
- League play at about 20–40% with win-rate-based opponent selection (Aion thread, 2026-11-15).

**Research (web):**
- Necto used no external bots, and its matchups mixed slots.
- Opti used Nexto at 0.10.
- AlphaStar used PFSP (prioritized fictitious self-play).
- Overweight 3v3.
- Giveaway fixes: directional-touch and closest-to-ball-only rewards.

**Code (EC2 review):**
- The chain only re-execs its own file (`code_tm/.../team_launch.sh`), so the switch has to be an atomic replacement of that file (temp file then `mv -f`). A separate tmux is not needed.
- The follow-up passes `START_CK=$bestck`, which overrides the env's START_CK, so `tm_TM4.env` checks for an override file, `$R_/TM4_START_CK`. That file is not created yet; a separate eval decides whether TM4 starts from TM3's best chunk or something else.
- Nexto / Necto in the league cost about 30% sps (draft weights: about 51k sps).
- There is no crash fallback: if the tm4pre binary or a league bot fails, the chain stops with FATAL.

**Decisions (TM4):**
- Start: TM3's final candidate (or `TM4_START_CK`), 270-wide (OBS_PRED=1, START_IS_TEAM=1). B0 = `indococo-train-tm4pre-664faf7`.
- OPPCH 0.50. Each opponent's share = 0.50 × w / total weight. Weights: past selves 1.0, Nexto 0.30 (NEXTO_STOCH 0.2), Necto 0.13, Galactus 0.21, Megabyte 0.10, ST25 1v1 0.06, TM2 final 0.30. The total is 2.10.
  - Shares of iterations once a past version exists: past 23.8%, Nexto 7.1%, Necto 3.1%, Galactus 5.0%, Megabyte 2.4% plus ST25 1.4% (3.8% together), TM2 final 7.1%, pure self-play 50%.
  - Before the first saved past version (the first 250M steps), the total is 1.10: Nexto 13.6%, Necto 5.9%, Galactus 9.5%, Megabyte 4.5%, ST25 2.7%, TM2 final 13.6%.
  - The draft (total 3.5) gave Nexto 11.4%, Necto 5.7% and Galactus 8.6%.
- Mode mix 1v1 0.15 / 2v2 0.35 / 3v3 0.50, because 3v3 vs Nexto (16.5%) is the biggest gap. The mix lives in the train template, not the env, so `train_tm4.toml` = `train_tm2.toml` with only `mode_mix` changed. TM3's files are untouched.
- Unchanged: rewards (`tm2.toml`, team_spirit 0.9), setters, 1 PPO epoch, no bf16, LR 5e-5, ENT 0.016, gamma 0.995, CHUNK 100M, critic warm-up 10M.
- STEPS 6.5B on top of the start, about 45 h. HOLDREL 5.5B and DECAY 1B, so the LR decay ends at the run end (min 0.4). It can be extended if Nexto / Necto win rates are still climbing.
- Evals and finals: the tm4pre launcher adds Nexto / Necto 2v2 / 3v3 at every mid and at finals. The candidate score is 0.5 × h2h + 0.5 × the external mean. team_best is never changed automatically.

**Deferred to TM5 (needs collector code):**
- PFSP win-rate weighting for the team league.
- Mixed-slot matchups (1–2 Nexto cars mixed with ours).
- Per-mode opponent weights.
- A directional-touch giveaway reward.
- Closest-only and spacing terms.

## Training speed: overlapped collection, league bots on a side stream (2026-11-10)

Not a new ST variant. ST22 and ST23 tomls do not set these keys, so a rebuild of those configs keeps the sequential loop. Obs stays 106, the flip-reset reward stays 70, the setter mix including `air_dribble_wall_challenge` is unchanged, and the PPO loss is unchanged. Policy bf16 stays off. ST22's existing `critic_bf16 = true` is unchanged; this work does not turn bf16 on. An earlier bf16 policy trial raised KL and is not revisited here.

Profile this was written against (EC2 g6.8xlarge, 16C/32T EPYC, one L4), measured before this change: a 300k-step iteration spends about 3.07s in the PPO update and about 1.4s collecting. RocketSim inside collection is about 0.15s. Overall about 66k steps/s. The update alone is about 98k steps/s. Timings with the flags on are not in this tree. The bench below is what produces them.

Two toml keys, both default off:

- `async_collect = true`. While the learner runs the PPO update on rollout N, the collectors gather rollout N+1 with `model.valid()` from before that update (a deep copy; Adam's writes do not land in the in-flight forward). One-iteration policy lag. The importance ratio is `log p_current(a) - log p_behaviour(a)`, and `log p_behaviour` is the log-prob stored in the rollout at collection time (`Memory::log_probs`, consumed as `old_log_probs` in `Ppo::learn`). The update does not recompute it from the lagged net. The opponent for N+1 is picked from the version list before `version_mgr.on_iteration`, and the chosen policy is cloned first, so a snapshot this update inserts is visible only to the rollout after N+1. Versions are still written every 250M steps. Checkpoints and `save_versions` run after that collection has been joined, and they save the post-update weights. The first rollout of a run is collected on the learner thread with overlap 0. There is no prefetch past the last requested iteration. `transfer_learn` ignores the flag and stays sequential. Skill-tracker evals stay off in the ST configs (`skill_tracker = false`, `async_eval: false`); when the tracker is on, its `on_iteration` runs after the join, on the post-update snapshot, same as the sequential loop.

- `league_bots_device = "cuda" | "cpu" | "default"`. Galactus and Megabyte only. Ripple still follows `RIPPLE_DEVICE`. The omitted / `"default"` path is the historical one, and it is already on CUDA: Galactus on the learner device, Megabyte hardcoded to `tch::Device::Cuda(0)`, each decision one batched forward of that pool's cars (`ExternalPolicy::infer` from `external_decision`). It is not a CPU path. `"cuda"` keeps those devices, turns TF32 off for the league forward only, and launches it on a per-thread side stream so it can overlap the policy kernels already queued on the collector stream. The collector threads (one per pool) install their own stream when `async_collect` is on, so their policy kernels are not on the learner thread's default stream. `"cpu"` places both nets on CPU and does not use the side stream. TF32 is process-wide. A league or Ripple forward that clears it can change an update kernel launched in that window. That window exists only while collection and the update run together. The sequential path restores TF32 before `Ppo::learn`, as Ripple's guard already did.

Parity: `galactus::tests::cpu_matches_cuda_logits_and_actions` and `megabyte::tests::cpu_matches_cuda_logits_and_actions` (feature `torch`). Each runs 4096 synthetic states through a tiny net of the same op order as the real one (the 1024-wide weight files are not in the repo). CPU vs CPU must be under 1e-6. When `tch::Cuda::is_available()`, CPU vs the side-stream CUDA forward must be under 1e-4 max abs logit. An action mismatch is allowed only when the CPU top-two margin is under 2e-4. With no CUDA the GPU half is skipped and the test still passes.

Risk of enabling `async_collect` on the live run: the data trained on iteration N+1 was collected with weights one update older than the sequential schedule. The clip still applies, but the ratio at the start of that update is already off-policy by a full PPO epoch pair (ST uses 2 epochs). Early KL and clip fraction can rise. The league opponent lags by the same one iteration, which only changes the iteration that crosses a 250M version boundary. Do not turn the flag on for ST22 until the bench below has been read. `"cuda"` can also move a slice of the update onto TF32-off math, as above.

Bench (no timings recorded here). Idle the trainer first. The command does not replace the live binary and does not write `exp_ST22/checkpoints`; it copies the newest checkpoint into a temp dir and deletes that dir afterwards. Building happens in the crate checkout, not by overwriting `/opt/dlami/nvme/ippo_bins/indococo-train-rip-9d4b2a6` or `exp_ST22/indococo-train`.

```sh
cd /home/ubuntu/ippo_runs/code_fr9/indococo_ppo_bot
cargo build --release --features torch,ripple
cd /home/ubuntu/indonesian_coconut
/home/ubuntu/ippo_runs/code_fr9/indococo_ppo_bot/target/release/indococo-train \
  speed-bench /home/ubuntu/ippo_runs/exp_ST22/train_st.toml 3
```

`train_st.toml` is the filled file `st_launch.sh` writes each chunk (`experiments/train_st22.toml` still contains `@TPI@` and will not parse). `3` iterations. Six variants print `VARIANT` then one `SPEED` line per iteration: `off`, `async`, `league_cuda`, `league_cpu`, `both` (async + cuda), `both_cpu`. `overlap_s` on iteration 1 is 0. On later iterations it is the part of that rollout's collection that ran during the previous update, and `wall_s = collect_s + update_s - overlap_s`. `sps` is `steps / wall_s`. The same line is printed for a normal `train` run when `INDOCOCO_SPEED` is set. The bench sets it, and points `INDOCOCO_METRICS` at the temp dir so it does not append to the live jsonl.

## TM3 results: team BEST = TM3 final (2026-11-16)

On 2026-11-16 at 9:35 AM ET the user approved switching `team_best/FINAL_CKPT` by hand to the TM3 final, `exp_TM3/checkpoints/1794807177` (28998.5M, 270-wide pred obs, bpk `checkpoints_to_test/tm3_28999M.bpk` @ 50bc116). The previous value, the TM2 final `exp_TM2/checkpoints/1794776924`, is kept in `team_best/HISTORY`.

| Eval (200 games) | 2v2 | 3v3 |
|---|---|---|
| vs TM2 final | 0.595 | 0.495 |
| vs Nexto | 0.400 (TM2 0.375) | 0.195 (TM2 0.165) |
| vs Necto | 0.820 (TM2 0.805) | 0.735 (TM2 0.725) |
| vs TM1 final (finals) | 0.637 | 0.647 |

1v1 vs ST25 0.494. TM4 was already running and read `$BT` (the TM2 final) at its start, so TM4's BEST-team mids and finals are still measured against the TM2 final. The switch applies from TM5. The TM3 final is 270-wide and is not in the RLBot pack (the pack's team weights stay TM2).

## TM5 — Cross-exam note: team spacing / roles (cut over from TM4, 2026-11-16)

Why: the user tested TM3 in RLBot: "really bad spacing between the cars ... not working together". TM4 was cut short (user-approved) at 30411.5M (`exp_TM4/checkpoints/1794862892`, bpk `checkpoints_to_test/tm4_30412M.bpk` @ e64e9db, not promoted; full finals skipped, abbreviated evals in `~/ippo_runs/tm4_cut`). TM5 started at 21:01 UTC (4:01 PM ET) from that checkpoint via `experiments/tm5_cutover.sh` (new window `ippo_team:tm5`, old chain stopped by PID). team_best unchanged (TM3 final).

### Three legs

- Code (c57a215, `docs/TM3_SPACING.md`, `tools/team_spacing.py`, 200 games per cell): TM2 / TM3 / TM4 are the same. A teammate pair is within 800 uu for 19-24% (2v2) / 35-42% (3v3) of live play vs Nexto 6% / 13%. Two or more cars are within 1500 uu of the ball 25-33% / 37-43% vs 12% / 21%. Double commits are about 10x Nexto. The second man sits about 2.7-3.1k uu from the ball vs Nexto's 3.7k (2v2). A deep last man is present 37-46% of the time vs 56% (2v2). Kickoffs and role swaps match Nexto. More steps did not help (TM2 to TM4, +3B: 1-2 points). The obs already tells each car whether it is closest, its rank and whether it is the kickoff taker. Orange is rotated 180 degrees, with no x-mirror. Nothing in tm2 rewarded spacing. `concede_dist` 300 (ball distance on concede, every car) pulls cars to the ball, and Necto, which uses it too, also bunches.
- Outside: Opti adds a self-only 700 uu spacing term after zero-sum (player_self_rewards). TiZero's grouping penalty is -0.001 vs a +-1 goal, so keep it tiny. Necto's concede-distance pulls cars in. OpenAI Five targets spirit 1.0. Ng et al.: non-potential shaping can change the optimal policy, so keep the new terms small and watch behaviour. Don't gate pass / double-touch rewards.
- Discord (read-only): Zealan saw no benefit from spirit above 0.9, and his spacing penalty must stay weaker than a real commit's reward. Saturn used 0.9 with possession at 1.0. SRG's Teammate Spacing weight was 0.5. HappyBavarian's small "right next to a teammate" penalty was learned in under 50M steps, and he later removed it and thought the bot improved. Kaiyotech: proximity penalties can make all cars play passive. Juan Diego and Zealan: goalside / behind-ball rewards hurt mechanic exploration (bots spun around the ball). Gate mechanics selectively (flip reset / air-dribble sequence when a teammate is in the play; second-committer touch / possession), never pass, follow-up or double touch. Skully: excessive retreat cedes space. Nexto itself double commits, so it is a reference, not a gold standard.

### Reconciled spec (tm5.toml on tm2.toml; goal 1200, 15 steps/s)

All new terms are self-only (`individual`, never moved by team spirit) and ramp from 20% to 100% over the first 300M steps (`[team.spacing] ramp`, relative to spirit_origin).

| term | formula | weight | full cost / pay per second |
|---|---|---|---|
| `teammate_spacing` | -clamp((1400 - d) / 800, 0, 1), d = nearest living teammate; not for the team's closest car, demoed cars, or a pending kickoff | 0.5 | -7.5 / s = 0.6% of a goal |
| `double_commit` | second committer only (closest exempt), 2+ within 1000 uu closing >= 200 uu/s (`[team.double_commit_term]`) | 2 | -30 / s = 2.5% of a goal |
| `last_man_goalside` | +1 for the last-back car 1500-4500 uu goalside of the ball (2+ living teammates) | 0.2 | +3 / s |
| `support_band` | 3v3 only: +1 for the second-closest car 2000-3500 uu from the ball | 0.1 | +1.5 / s |
| `concede_dist` | dropped (replaced by `last_man_goalside`) | 0 | - |

- `no_second_commit_gate = [touch, possession, range_carry, airdribble, airdribble_seq]` zeroes these terms only for a double-committing car that isn't its team's closest. flip_reset / flip_reset_use / musty keep tm2's `no_double_commit_gate`. Pass, double tap, air double touch and follow-ups are not gated. Gating flip resets and sequences "while a teammate is mid-sequence" is approximated by these gates; there is no sequence tracker.
- Team spirit stays 0.9 (Zealan, HappyBavarian), with `spirit_full = [goal, possession]` blended at 1.0 (Saturn). This takes the shared-outcome part of OpenAI Five's 1.0 target without blurring which car should do the mechanics.
- Role-aware challenge / support: the challenge side is the existing closest-only speed_to_ball / face_ball. The support side is `last_man_goalside` + `support_band`, kept small (Juan Diego, Zealan, Skully: the band stops 1500 uu behind the ball, not in the net). The 1500-4500 / 2000-3500 bands are first guesses with no public source.
- Unchanged from TM4: obs (270-wide pred), mode mix 1v1 0.15 / 2v2 0.35 / 3v3 0.50, setters, PPO (1 epoch, no bf16, LR 5e-5, ENT 0.016, gamma 0.995), CHUNK 100M, and the external league (Nexto 0.30 with 20% stochastic, Necto 0.13, Galactus 0.21, Megabyte 0.10, ST25 0.06). The frozen TM2 final 0.30 became TM3 final 0.20 + TM2 final 0.10. 5B steps, LR hold to 4B then 1B cosine, critic warm-up 20M.
- Code: 559870f (terms, gate, spirit_full, h2h live-spacing metrics, `team_launch_tm5.sh` with spacing in the mids), 55f47a9 (spirit_full numeric test), cfb9281 (env B0, cut-over scripts). Binary `/opt/dlami/nvme/ippo_bins/indococo-train-tm5-559870f`, sha256 `1762f5acee9d23e4b083413b7730c1233f8bf3e8818c4782602de92a8fa42b0b`. Tests: lib 151 and trainer 11 passed. Smoke: 6 x 100k steps, exit 0, all terms present, concede_dist absent.

### Watch (mid.jsonl: pair800_*, near2_*, dcw_*, deep_* plus win rates)

- Working: pair800 falls toward Nexto (0.06 / 0.13), near2 toward 0.12 / 0.21, and dcw falls, without a drop in h2h vs BEST-team or in Nexto / Necto rates.
- Passive-play alarm (Kaiyotech): any of these over 2 chunks in a row: passes/min below 70% of TM4's (2v2 1.1-1.4, 3v3 1.8-1.9); deep above Nexto's (0.56 2v2 / 0.73 3v3) while h2h vs BEST-team is below 0.48; Nexto rate below TM4's by more than 0.05. If it fires, halve last_man_goalside / support_band first, then teammate_spacing.
- Over-penalty: teammate_spacing should be learned fast (HappyBavarian: under 50M). If pair800 hasn't moved by +500M, the weight is too low. If touches per minute collapse, it is too high.

## TM4 results: team BEST = TM4 cut checkpoint (2026-11-16)

TM4 was cut at 30411.5M for TM5 (marker `exp_TM4/CUT_FOR_TM5`); full finals were skipped and abbreviated evals ran instead (`~/ippo_runs/tm4_cut/`). On 2026-11-16 at 4:53 PM ET the user approved switching `team_best/FINAL_CKPT` by hand to `exp_TM4/checkpoints/1794862892` (bpk `checkpoints_to_test/tm4_30412M.bpk` @ e64e9db). The previous value, the TM3 final `exp_TM3/checkpoints/1794807177`, is kept in `team_best/HISTORY`.

| Eval | 2v2 | 3v3 |
|---|---|---|
| vs TM3 final (400 games) | 0.525 | 0.545 |
| vs Nexto (300 games) | 0.510 (TM3 0.400) | 0.297 (TM3 0.195) |
| vs Necto (300 games) | 0.903 (TM3 0.820) | 0.813 (TM3 0.735) |

TM5 was already running and read `$BT` (the TM3 final) at its start, so TM5's BEST-team mids and finals are measured against the TM3 final. The switch applies from TM5r onward. TM4 is 270-wide and is not in the RLBot pack.

## TM5r — Cross-exam note: stronger spacing, a working second-commit gate (cut over from TM5, 2026-11-16)

Why: TM5's spacing terms barely moved play. After +800M at full strength, pair800 (a teammate pair within 800 uu) was 0.166-0.191 (2v2) / ~0.34 (3v3) vs TM3's 0.21 / 0.39 and Nexto's 0.06 / 0.13; near2 0.23-0.25 / 0.35; dcw 0.06 / 0.10; deep last man 0.47 / 0.66. Win rates held (Nexto 2v2 ~0.49, 3v3 ~0.25; h2h vs TM3 final 0.58 / 0.55). The user approved designing TM5r, cross-examining it and cutting TM5 over.

### Three legs

- Code (TM5 binary `indococo-train-tm5-559870f`; TM5 `metrics.jsonl` 31.06-31.36B; h2h TM5 @ 31.33B (`exp_TM5/checkpoints/1794884674`) vs TM3 final with trajectory dumps, 80 x 2v2 / 64 x 3v3; Nexto trajectories from `/opt/dlami/nvme/spacing/results`; scripts in `/opt/dlami/nvme/tm5r_diag`):
  - The TM5 terms do what the spec says: sign, band, scale, closest exemption, demo / kickoff / 1v1 exclusions, orange's side (attack_sign), self-only (not blended by spirit), and the ramp (per non-zero step 0.06 at the start to 0.34 at +300M, then flat).
  - Dead gate: `no_second_commit_gate` exempted the team's closest car, but the toucher is the closest car on 99% (2v2) / 98% (3v3) of touches, so it zeroed only 0.35% / 0.6% of TM5 touches. It also used the TM2 600 / 300 test, not the 1000 / 200 term test. Ignoring the exemption, 17.6% / 25.2% of TM5 touches are double-commit touches (Nexto 5.9% / 10.3%). With commit order (the first starter is exempt, 8-step hold) the gate fires on 8.2% / 12.9% of TM5 touches vs Nexto's 2.1% / 6.2%. The same closest exemption let a second committer clear the double_commit penalty by overtaking.
  - Magnitudes (training, per car-step, all modes pooled): total 0.87 (13 / s); teammate_spacing -0.037 (-0.56 / s, ~4%; non-zero on 11% of car-steps, -0.34 there); double_commit -0.031; last_man_goalside +0.020; support_band +0.0035. Mean absolute value of the big terms: vel_ball_to_goal 2.05, goal_dist 1.37, face_ball 0.72, goal_prob 0.64, energy 0.63, contact_quality +0.42, possession 0.41, touch 0.26, speed_to_ball 0.20, airdribble 0.17. Spacing was outcompeted.
  - Raw band cost per car-second (h2h): TM5 1.50 / 2.96 vs Nexto 0.54 / 1.23 on the 600-1400 band (2.8x / 2.4x). At 700-1800 or 800-2000 the ratio drops (2.3x / 2.0x and lower) and Nexto-like spacing pays more (3v3 1.82-2.20 / s), so keep a narrow band. TM5 touches with a teammate within 800 uu: 22.5% / 36.6% (Nexto 7.9% / 16.5%); bunched spells lasting 3 s or more: 10% / 15% (Nexto 4% / 6%). Nexto also ends 36-46% of bunched spells by overtaking, so the ball-chaser exemption on spacing is kept.
- Outside research: TiZero / Opti use a local, self-only spacing shape (Opti 700 uu after zero-sum; TiZero a small grouping penalty). DeepMind's warning: territory / area-control style terms get farmed and distort play, so no territory term and no positive spacing term. Nexto had no spacing term and used team spirit 0.6. Recommended teammate_spacing 2.0 with a band, and double_commit 6-8.
- Discord (read-only): role-specific rewards beat a raw distance term (HappyBavarian07, SoldierDoge). Keep the penalty local (Rou_Ad). Passivity warnings: Kaiyotech (Opti, 2024), Zealan (concede distance), Lamp (2021). SRG Zynqaro used teammate spacing 0.5 (TM5's value).

### Reconciliation

All three legs agree that spacing at 0.5 was too weak to change play. Weight: code 1.5, research 2.0. We took 2.0 because 0.5 did almost nothing; the commit-order gate takes some of the load. double_commit: code 3, research 6-8, compromise 4. Band: code data argues against widening to 1800-2000, research wants a band, Discord says keep it local, so 600-1500. Role terms stay as they are, and we add no territory or positive spacing term (DeepMind, passivity warnings). The ball-chaser stays exempt.

### Spec (tm5r.toml on tm5.toml; code 0119390)

| term | change | full cost |
|---|---|---|
| `teammate_spacing` | 0.5 -> 2.0; -1 at <= 600 uu, linear to 0 at 1500 (was 1400); team's closest car exempt | -30 / s = 2.5% of a goal |
| `double_commit` | 2 -> 4; charged to the second committer by commit order (`[team.commit_order]`, 1000 uu / 200 uu/s test), even if it overtakes; no hold on the penalty | -60 / s |
| `no_second_commit_gate` | same terms (touch, possession, range_carry, airdribble, airdribble_seq); keyed on commit order with an 8-step hold, so it fires | - |
| `last_man_goalside` / `support_band` | unchanged 0.2 / 0.1, flat (no ramp dip) | - |

- Ramps (new per-term `spacing_ramp` / `double_commit_ramp` / `role_ramp`; `ramp` stays the default): teammate_spacing starts at its TM5 value (x0.25 = 0.5) and double_commit at its TM5 value (x0.5 = 2.0); both reach full by +100M. The role terms stay at 1.0.
- Unchanged: team spirit 0.9 with goal / possession at 1.0, self-only list, 270-wide pred obs, mode mix 1v1 0.15 / 2v2 0.35 / 3v3 0.50, setters, league, PPO (1 epoch, no bf16, LR 5e-5, ENT 0.016, gamma 0.995), CHUNK 100M, critic warm-up 20M. 5B steps, LR held to 4B then 1B cosine to 0.4x. Start: TM5's latest checkpoint. BT: team_best read at launch (TM4 cut, `exp_TM4/checkpoints/1794862892`).
- Launcher `team_launch_tm5r.sh`: the TM5 launcher plus a passive-play alarm (log only plus `exp_TM5r/PASSIVE_ALARM`; it never changes the run). The alarm fires when the same condition holds in 2 mids in a row: passes/min 2v2 < 0.85 or 3v3 < 1.30; deep last man above Nexto's (0.56 / 0.73) while h2h vs BEST-team is under 0.48; Nexto 2v2 < 0.40 or 3v3 < 0.20; near2 2v2 < 0.06 or 3v3 < 0.10.
- Tests: lib 154 (151 + 3: commit-order gate / penalty, tm5r config, ramp start values) and trainer 11 passed. Binary `/opt/dlami/nvme/ippo_bins/indococo-train-tm5r-0119390`, sha256 `a75c09aa85e4f18f29d8ec2e7df29e168c9bb034437e215bb852881ce04059a6`.

### Watch

- Working: pair800 heads toward Nexto (0.06 / 0.13) and below TM5's 0.17 / 0.34 by +500M; near2 and dcw fall; the `Reward/double_commit` share and `RewardNonzero` on gated terms move. h2h vs BEST-team (TM4 cut) and the Nexto / Necto rates hold.
- Passive: the alarm above. If it fires, lower teammate_spacing first (spacing is the new pressure), then double_commit.
- Over-penalty: touches/min or passes/min collapse, or deep last man rises above Nexto's.

### Unknowns

- Whether 2.0 / 4.0 overshoots into passivity. No public source tests these weights on this reward scale (goal 1200).
- The 8-step hold and the commit-order definition were tuned on offline trajectories only. Whether the policy learns to "commit first" earlier (a race to start committing) instead of spacing out.
- The h2h and Nexto trajectory sizes are small (64-80 games per cell). The Nexto references come from TM3-vs-Nexto games.
- RLBot behaviour: 270-wide models still need pack changes and the user's OK to test.

## TM6 — Cross-exam note: role-based rewards (staged 2026-11-17, not launched)

Why: TM5r's stronger spacing did not change play. At 32.56B pair800 was ~0.16 (2v2) / ~0.32 (3v3), flat for three mids and barely below TM5's ~0.18 / ~0.34 (Nexto 0.06 / 0.13). Win rates held (h2h vs the TM4 cut ~0.54 in both modes; Nexto 0.51 / 0.31); no crash, no passive alarm. A heavier penalty was judged unlikely to help, so TM6 changes who is paid to go at the ball.

### Three legs

- Code (TM5r binary `indococo-train-tm5r-0119390`; h2h of TM5r @ `exp_TM5r/checkpoints/1794914033` vs the TM4 cut, 96 games per mode, trajectory dumps; Nexto trajectories as in TM5r; scripts in `/opt/dlami/nvme/tm6_codeleg`):
  - Main finding: `contact_quality` (w 250, self-only) pays **every** car for bumps within 2500 uu of the ball. That is ~87 raw reward per good bump, whoever makes it. TM5r's non-first car bumps near the ball 1.90 / team-min in 2v2 (Nexto 0.53, **3.6x**) and 2.95 + 0.44 in 3v3 (Nexto 1.45 + 0.20, **~2x**). The closest car bumps at Nexto's rate (9.2 vs 9.3, 9.7 vs 10.1). Bumps with a teammate within 1500 uu: 1.53 vs 0.40 (2v2) and 3.08 vs 1.21 (3v3) per team-min.
  - Bunching (pair800 steps): the back car is closing on the ball (>200 uu/s) 62-64% of the time and within 1500 uu of the ball 63-78% of the time. The bunch includes the first man 100% (2v2) / 82% (3v3) of the time, and the ball is in the air (z > 300) 73-81% of the time. So the second car goes for the same ball; it is not a positional drift.
  - The closest-car exemptions (speed_to_ball / face_ball gate, spacing) pay for overtaking: 60-64% of TM5r's bunched spells end with an overtake (Nexto 49-54%). Raw distance-to-ball rank swaps 13.9 / 23.9 per min, and a 300 uu / 8-step hysteresis cuts that to 13.0 / 21.4 (Nexto 13.0 / 21.2). The distance rank and the time-to-ball rank disagree 10-18% of the time.
  - Size: teammate_spacing is ~1.2% of the mean absolute reward per car-step. contact_quality averages +0.45 per car-step (TM5r training metrics), more than 3x the spacing penalty.
  - Proposal: give the ball-approach and bump terms to the first man only (contact_quality x0.25 for the others), drop spacing to 1.0, and add support / last-man role terms. The obs already carries the distance-to-ball rank (column 87), so the obs and the RLBot pack stay unchanged. About 300 lines of Rust. Main risk: support cars going passive.
- Outside research: every car is still paid to approach the ball, and the spacing penalty only pushes back against that. Gate the ball-approach shaping to the first man and give the other cars their own targets: the second man supports, and the last man stays between the ball and his goal (DeepMind football, TiZero). Switch roles with hysteresis so they do not flicker (RoboCup role assignment). Keep the role shaping small next to the goal reward.
- Discord (read-only): role-relative suitability beats raw distance terms (HappyBavarian07, SoldierDoge). Passivity warnings for positional / support rewards (Vermatten, Lamp), so support stays small. Without a target of his own, the third man has nothing to do (Eastvillage). Time-to-ball beats distance for picking the first man (Zealan). Kickoff caveat: spacing penalties during the kickoff teach bad kickoffs; exempt it (HappyBavarian07).

### Reconciliation

All three legs agree on gating the ball-approach terms to one car. Roles use the distance rank with hysteresis (code + RoboCup), not ETA. ETA-based roles are deferred because the distance rank is already in the obs and the hysteresis brings swap rates to Nexto's level. contact_quality is kept at x0.25 for the other cars (not 0) so the support car still punishes a free opponent touch. support_role is 0.2, not the code leg's 0.3, because of the Discord passivity warnings. Spacing goes down to 1.0 because the gates take over the load; it is ramped from 2.0 so there is no sudden drop. The kickoff is exempt for spacing, support and double commit.

### Spec (tm6.toml on tm5r.toml; code b54acc5 + a922fb6)

| term | TM6 | TM5r |
|---|---|---|
| roles (`[team.roles]`) | RoleTracker: distance rank with hysteresis; a challenger becomes first man only after 8 consecutive steps at least 300 uu closer; a toucher becomes first man at once; demoed cars hold no role; Last = remaining car closest to own goal; Second = the rest (3v3) | closest car each step |
| `speed_to_ball`, `face_ball` | first man only (role gate) | team's closest car |
| `aerial_boost`, `high_ball` | first man only | ungated |
| `contact_quality` | first man full, others x0.25 (`role_scale`) | everyone full |
| `shadow_box`, `safe_boost` | non-first roles only; shadow_box now self-only | ungated |
| `teammate_spacing` | 2.0 -> 1.0 over 100M; first man by role exempt; off in the kickoff phase | 2.0, closest exempt |
| `double_commit` | 4.0 on commit order, flat; off in the kickoff phase | 4.0 (ramped from 2) |
| `support_role` (new, replaces `support_band`) | self-only; support role = Second (3v3) / non-first (2v2); +1 goal-side within 1800-4000 uu (2v2) / 1500-3500 (3v3) of the ball, linear to 0 over 700 uu outside; 0.2, ramped 0 -> 1 over 200M; off in the kickoff phase | support_band 0.1 (3v3 second-closest) |
| `last_man_goalside` | Last role; 0.2 -> 0.3 over 200M; far edge 3500 (not 4500) when the ball is in the opponent's third | last-back car, 0.2 |

- Kickoff phase = pending kickoff, the first-touch step, and 15 steps (1 s) after it (`kickoff_exempt`, `kickoff_grace_s`).
- Unchanged: commit-order gate on touch / possession / range_carry / airdribble / airdribble_seq; pass / double_tap / air_double_touch ungated; team spirit 0.9 (goal / possession 1.0); every new or role term self-only (individual, added after the spirit mix); 1v1 identical (one car per team = first man; the role gates pass 1-car teams through); 270-wide obs; mode mix, setters, league, PPO (1 epoch, no bf16, LR 5e-5 held then 1B cosine to 0.4x, ENT 0.016, gamma 0.995), CHUNK 100M, 20M critic warm-up, 5B steps. Start: TM5r's latest checkpoint at the cut. BT: team_best read at launch (TM4 cut).
- Diagnostics: `[team] role_metrics` logs `RewardFirst/<term>` / `RewardOther/<term>` (no reward change). The h2h JSON gains role_swaps_per_min, first_mean_stint_s, touch_share_first/second/last, no_challenger_ratio and opp_ball_own_half_ratio, and `tools/team_spacing.py` gains opp_ball_own_half / no_challenger. No-challenger = an opponent is the closest living car to the ball (within 1000 uu) in our half, and no teammate is within 1500 uu of it.
- Launcher `team_launch_tm6.sh` (staged next to team_launch.sh, not installed): the TM5r launcher plus role metrics in mid.jsonl and the chunk log. The TM5r passive alarm is kept and gains one rule: no_challenger above 1.5x TM5r's baseline for 2 mids in a row (NCR_BASE_2 / NCR_BASE_3 in tm_TM6.env).
- No-challenger baseline (TM5r @ `exp_TM5r/checkpoints/1794916422`, 32.656B, vs the TM4 cut, 400 games per mode, TM6 binary): no_challenger 0.0404 (2v2) / 0.0329 (3v3), so the alarm fires above 0.061 / 0.049. Also: opp_ball_own_half 0.145 / 0.142, role swaps 9.2 / 14.5 per min, mean first-man stint 5.3 / 3.7 s, first-man touch share 0.90 / 0.80 (Second 0.13 in 3v3), pair800 0.156 / 0.309, passes 1.12 / 1.76 per min; h2h 0.555 / 0.545..
- Cut-over: `experiments/tm6_cutover.sh`. It stages the configs, opens ippo_team:tm6 (`tm6_window.sh`), waits for TM5r's trainer chunk, stops the TM5r chain by PID, and starts TM6 from TM5r's latest. If TM6 dies before its first chunk, it resumes TM5r. It also writes `exp_TM5r/CUT_FOR_TM6`, pushes `checkpoints_to_test/tm5r_<N>M.bpk` (not promoted) and runs abbreviated TM5r evals (`tm5r_cut_evals.sh`).
- Tests: lib 162 (154 + 8: role hysteresis / touch / demo; 3v3 roles and 1v1; kickoff phase; role gates incl. 1v1; support_role; kickoff mask; spacing exempts the role first man; tm6 config build + gates + kickoff + role split) and trainer 12 (11 + no-challenger metric) passed. Binary `/opt/dlami/nvme/ippo_bins/indococo-train-tm6-a922fb6`, sha256 `e715ffeca6b9d75ab6358d42339065947f3d29d7bc5f6066293d6730be81e6fa`.
- Smoke (TM6 binary, from TM5r @ 32.656B, 4 x 60k steps per variant, self-play, 4 threads; per car-step, all modes pooled): 

base = TM5r rewards with role diagnostics on (its spacing / double_commit ramps start at 0.25 / 0.5, so those two are understated); launch = tm6 at the run start; full = tm6 with every ramp finished.

| per car-step | base | TM6 launch | TM6 full |
|---|---|---|---|
| RewardOther/contact_quality (non-first, team modes) | 0.0914 | 0.0266 (3.4x lower) | 0.0222 (4.1x lower) |
| RewardFirst/contact_quality | 0.599 | 0.572 | 0.631 |
| Reward/contact_quality (all) | 0.373 | 0.346 | 0.408 |
| Reward/support_role (nonzero share) | - | 0.00001 (0.088; ramp ~0 at the start) | 0.0199 (0.122); 0.052 per non-first car-step |
| Reward/last_man_goalside | 0.0187 | 0.0174 | 0.0262 |
| Reward/teammate_spacing | -0.036 | -0.132 | -0.079 |
| Reward/double_commit | -0.027 | -0.048 | -0.059 |
| RewardFirst / RewardOther speed_to_ball | 0.138 / -0.101 | 0.165 / -0.122 | 0.162 / -0.120 |
| Collect/avg step reward | 0.836 | 0.616 | 0.707 |

TM5r's live training at 32.65B: teammate_spacing -0.140, double_commit -0.053, contact_quality +0.446, avg step reward 0.672. TM6's spacing at launch matches TM5r's live value, since both are 2.0 with no ramp dip. The negative RewardOther on speed_to_ball / face_ball comes from the zero-sum wrapper: a gated car keeps the opponents' -mean. TM5r's closest gate does the same (-0.10 in base).

### Watch

- Working: pair800 and near2 fall toward Nexto's levels. RewardOther/contact_quality stays at about a quarter of TM5r's. The non-first bump rate per team-min drops toward Nexto's 0.5 / 1.5. touch_share_first rises and swaps/min stay near Nexto's. h2h vs the TM4 cut and the Nexto / Necto rates hold.
- Passive: the alarm, especially the no-challenger rule and passes/min. If it fires, lower support_role first, then last_man_goalside. Do not raise teammate_spacing.
- Over-gating: the first man's touches rise while the team's touches/min or goals fall. That would mean the second car stopped contesting; then lift contact_quality's role_scale to 0.5.

### Deferred

- A role one-hot in the critic (or the obs): needs a wider critic input; the actor already has the rank column.
- Concede scaling by role (who is charged for a goal against).
- ETA / time-to-ball roles (Zealan): distance and ETA disagree 10-18% of the time; revisit if role flicker or bad first-man picks show up.

### Unknowns

- Whether the support car learns to contest when the first man is beaten (no-challenger rule watches this).
- support_role 0.2 / last_man 0.3 have no public calibration at goal = 1200.
- The smoke is 240k steps per variant: contact rates are noisy (contacts are on 0.5% of car-steps).


## TM7 — Cross-exam note: close + far spacing, pass separation, role-concede (2026-11-18)

TM6 got stronger (h2h vs the TM4 cut ~0.6) but spacing barely moved, so TM7
was cross-examined per the Nov 12 rule: separate Discord, outside-research and
code-review legs, reconciled before the experiment.
TM6 keeps running to its planned end; no live trainer/binary/script is replaced.
TM7 starts from TM6's **last checkpoint at its 5B endpoint**, not a mid-run best.
BT remains the TM4 cut (`exp_TM4/checkpoints/1794862892`), not a promotion.

### Cross-exam

- **Discord (read-only, RLGym/RLBot):** Eastvillage (#deep-dives, Feb 17 2026)
  describes *TeamMaxing*: for "one player should do it" rewards, use
  `(1-a)*own + a*max(team) - b*max(opp)` (min for penalties), not mean.
  His self-reported result was faster learning and early rotations; not a
  controlled comparison. JPK314 warns the naive implementation breaks
  zero-sum; JeffA233 warns it can stop penalizing a teammate's bad play, and
  the third man can flop around in goal. tedzards509 (Annie, reported to beat
  Necto) used high team spirit on possession plus penalties for **both too
  close AND too far** from teammates. Vermatten reports a rotation reward
  made his bot too hesitant to touch: ramp spacing slowly, preserve the
  first-man exemption and keep a passive-play alarm. No direct community
  evidence was found for critic-only role inputs, ETA roles or role-concede.
- **Outside research:** MAPPO motivates a centralized/privileged critic; ETA
  roles can be better than geometric distance; role-scaled concede can give
  defensive responsibility without increasing the team's total penalty.
  Research raised dilution under `0.1*own + 0.9*mean(team)` as a concern.
  The code check below resolves that concern for the existing individual
  terms: they already bypass blending. ETA roles and a zero-init critic
  one-hot need careful observation/reward synchronization and are deferred.
- **Code + logs:** TM6's anti-clump terms (spacing, double_commit,
  support_role, last_man_goalside) are only **1.7% of sum RewardAbs**, vs
  about 1.2% for TM5r. TM6's spacing ramp actually halved the final effective
  spacing weight, 2.0 -> **1.0** after 100M. Pass pays the passer and receiver
  equally with no start-separation gate; RewardAbs/pass is 0.068–0.089 per
  car-step versus spacing 0.061. No too-far-from-teammate penalty exists.
  TM6 role terms are already individual: contact_quality 0.5688 first /
  0.0223 other; speed/face are gated (other retains only the opposing team's
  constant zero-sum offset, not a self approach incentive). high_ball is a
  first-only term but is NOT individual, so its payout is subsequently
  shared. Team spirit is **per term**, after gating / ZeroSum, before summing;
  individual terms are added unchanged (100% of their split survives).
  The actor and critic use the same 270-wide input, but separate networks.
  Observation col 87 is raw distance rank, NOT the hysteretic RoleTracker:
  closest-vs-first disagrees **11.6% / 18.7%** of 2v2 / 3v3 team-steps.
  A quick ETA proxy (velocity heading, no rotations in TRAJ_DUMP) changes
  twice as often as distance roles (18.9/29.7 vs 9.1/15.1 swaps per minute).

Clump timing from the TM6 checkpoint at 36.7844B, 60 self-play games per mode
(both teams, copied TM6 binary, nice 19, one eval job). Pair800 0.143 / 0.275;
Nexto (as team b in the TM4-era `spacing/results2` Nexto runs) gives 0.060 / 0.135. These are descriptive
small samples, not a controlled TM6-vs-Nexto match. Exclusive phase buckets in
priority order kickoff -> role swap -> team touch -> ball half:

| share of TM6 clumped steps | 2v2 | 3v3 |
|---|---:|---:|
| Kickoff through 1 s after first touch | 2.6% | 4.8% |
| <=1 s after role swap | 20.0% | 27.3% |
| <=1 s after own-team touch | 21.1% | 17.1% |
| Defense (ball own half) | 34.0% | 31.8% |
| Offense (ball opponent half) | 22.3% | 19.1% |

In clumps, non-first cars are within 1500 uu of the ball on 74.8% / 64.4%
of steps and closing >300 uu/s on 63% / 64%; 100% / 76.7% of pairs include
the first man. Kickoffs are not the main source. Artifacts:
`/opt/dlami/nvme/tm7_codeleg/{clumps.py,clumps.out,tm6_self_*}`.

### Reconciliation / exact spec

Use Annie's close+far backstop, not more hidden role complexity. Restore and
raise spacing pressure; remove the receiver's incentive to trail immediately
beside the passer. Apply defensive credit outside the team-spirit blend.
Vermatten's passivity warning makes the spacing ramp **200M, not 100M**.

- `tm7.toml extends tm6.toml`; policy obs remains **270** for exact warm start.
- `teammate_spacing = 4.0`, band `near = 600`, `clear = 1800`,
  `spacing_ramp = [[0,0.5],[200M,1.0]]`: effective 2.0 -> 4.0. First man by
  role stays exempt. Commit-order gate / double_commit stay as in TM6.
- `teammate_far = 0.5`, for non-first cars only:
  `-clamp((nearest_living_teammate_distance-4500)/1500,0,1)`; individual,
  kickoff-exempt (pending plus 1 s after kickoff touch). 1v1/demoed/all
  teammates demoed get 0. No far ramp.
- `[team.pass] receiver_min_sep = 1200`: only the receiver payout requires
  >=1200 uu separation at the originating passer touch. Passer payout,
  giveaway logic, pass detection and team-spirit treatment are unchanged.
- `concede_role = 120`, extra concession penalty (10% of goal 1200),
  first 0.7 / second 1.0 / last 1.3, divide by team's mean so its total
  remains `-120*team_size`. Roles sampled **15 policy steps before goal**
  (oldest available if shorter), demoed role neutral 1.0, 1v1 gets 0.
  Individual (post-mix); not ZeroSum. The original goal term stays unchanged.
- Everything else TM6: mode mix .15/.35/.50, setters/league, team spirit .9,
  LR 5e-5, gamma .995, 20M critic warm-up, **1 epoch, no bf16, CHUNK 100M,
  5B steps**. `train_tm7.toml` is TM6's template with a comment header only.
- `team_launch_tm7.sh` lives at its own path. Training is nice 19. All TM6
  passive rules kept; add h2h vs TM4 cut `<0.50` in either mode for **2 mids**.
  No-challenger alarm remains `>1.5*0.0404 / 0.0329` (~0.061 / 0.049) for
  2 mids. Log + `PASSIVE_ALARM` only; never silently promote or cut.
- TeamMaxing, ETA roles, and critic-only one-hot go to **TM8**. Max/mean needs
  a joint aggregator/zero-sum wrapper (subtract opponents' same aggregation,
  not naive `max` after the current opponent mean). Current commit-order gates
  already suppress second touch/possession payouts. Critic-only widening
  requires separate state paths/loading/export/frozen-opponent support;
  changing actor role obs also needs the user's OK for the RLBot pack.

### Implementation / verification

Code commit `3c49c88` (no policy / critic architecture changes). Production
code and tests are confined to `src/rewards/{config,team_rewards}.rs`,
`src/team.rs`, and new configs/scripts. No live scripts, TM6 binary,
`rlbot_submission/`, RLBot pack, `.pt` models or BEST/team_best were changed.
Build in detached worktree `/opt/dlami/nvme/tm7_work/wt` using the inactive
`tm6_target` cache (no build concurrently used it). New immutable binary:
`/opt/dlami/nvme/ippo_bins/indococo-train-tm7-3c49c88`, SHA256
`c1ad9bf3c868824b30a74529fb395f563599a7c7ed3331d44b8dc2192bb40116`.

- Unit tests: **166 lib + 12 trainer**, all passed. Four new tests cover far
  band/exemption/demo/1v1, start-separation receiver gating, concede role
  normalization + 15-step lag + one-shot/1v1, and TM7 config + unblended term
  split. Integration: reward parity 33, team obs 1, pred obs 1 (1 ignored),
  obs ext 1; **214 passed, 1 ignored** overall. Shell `bash -n` passes for
  all new scripts. Passive-alarm fixtures: two bad mids -> `h2h2,ncr2`,
  recovered second mid -> no alarm.
- Smoke: 20 x 100k = **2,000,000 steps**, self-play, 4 threads/48 games,
  from TM6 checkpoint `1795016575` (36.7844B), own scratch output only.
  Exit 0; finite metrics, no panic/NaN, 1 epoch/no bf16. KL about 0.0001–0.0002,
  clip fraction <0.002, entropy ~3.8. Smoke ramps start at launch values,
  so it checks effective spacing ~2.0, not a 200M training result.

| pooled per car-step, smoke mean | value |
|---|---:|
| RewardAbs/teammate_spacing | 0.15893 |
| RewardAbs/teammate_far | 0.04571 |
| RewardAbs/concede_role | 0.09833 |
| RewardAbs/pass | 0.06294 |
| RewardFirst / Other teammate_spacing | 0 / -0.38476 |
| RewardFirst / Other teammate_far | 0 / -0.11638 |
| RewardFirst / Other concede_role | -0.11900 / -0.15441 |
| RewardFirst / Other pass | 0.03164 / 0.03531 |
| sum RewardAbs (exclude team_spirit_shift) | 10.89094 |
| anti-clump incl far / total | **2.483%** (TM6 live ~1.7%) |
| anti-clump + concede_role / total | **3.386%** |

The role-split metrics classify cars by **current** role, while concede_role
uses the 15-step snapshot; their means need not be exactly 0.7:1.3. Pass is
still blended so non-first recipients can receive their teammate's share.

#### H2H smoke vs the TM6 start checkpoint (`1795016575`), 2M steps each

| arm | 2v2 | 3v3 | Nexto 2v2 |
|---|---:|---:|---:|
| TM7 smoke (40 g) | 0.375 | 0.40 | 0.45 (20 g) |
| TM7 smoke (100 g) | 0.40 | 0.45 | – |
| control: tm6.toml, same binary/settings (100 g) | **0.54** | 0.46 | 0.45 |
| TM7, 2M critic warm-up + 4M PPO (100 g) | 0.39 | 0.52 | (parse failed) |
| ablation: TM7 minus teammate_far (100 g) | 0.54 | – | – |
| ablation: TM7 minus concede_role (100 g) | 0.49 | – | – |
| ablation: TM7 with TM6 spacing (w 2.0 x ramp 0.5 = 1.0, clear 1500) (100 g) | 0.55 | – | – |
| ablation: TM7 minus receiver_min_sep (100 g) | 0.46 | – | – |

2v2 h2h of the full TM7 smoke stays at about 0.39 over 240 games, while the
control gets 0.54. 3v3 is about neutral. With only 100 games per arm (SE about
0.05) the ablations point to the two anti-clump changes, **teammate_far** and
**the spacing weight/ramp**: dropping either one brings 2v2 back to the
control. Dropping concede_role or the pass gate does not. A 2M smoke cannot show
whether this is a short transient on a reward-shift or a lasting cost.

**Launch status: approved and armed (Nov 18 2026, 11:29 AM ET).** At first the
cut-over was held because of the 2v2 h2h dip in the 2M smoke above. The user
then reviewed the results and approved launching TM7 **as designed (full spec, no
changes)**, despite the 2M smoke dip. The h2h vs TM4 cut `<0.50` for 2 mids
passive alarm will catch a lasting regression. `tm7_after_tm6.sh` was started
detached (setsid/nohup, waiter PID 1325380) at 11:29 AM ET. Log:
`/opt/dlami/nvme/tm7_work/cut/cutover.log`. It waits on TM6 launcher PID 405435
until TM6 reaches 37956.7M with a normal exit, then starts TM7 in tmux
`ippo_team:tm7` from the final TM6 checkpoint. In parallel it pushes
`checkpoints_to_test/tm6_<N>M.bpk` (not promoted) and runs TM6 finals at nice 19.
`TEAM_NO_FOLLOWUP` is set, so TM6 does not chain into TM6r. Untested
fallbacks, if 2v2 regresses: TM7 minus teammate_far, or TM6 spacing plus far.

## TM6 results: team BEST = TM6 final (2026-11-18)

Final checkpoint `exp_TM6/checkpoints/1795044069` (37886.6M steps; selected as the best mid-eval chunk, score 0.563; training ended at 37956.8M, `exp_TM6/checkpoints/1795045952`, which is also TM7's warm start). Exported latest as `checkpoints_to_test/tm6_37957M.bpk` @ 150f7c5 (the end-of-run model, not the selected finals candidate). Team gate (`tm6_final/TEAM_PROMOTE.json`, recommendation only) said promote (score 0.537). The user approved it on 2026-11-18 at 8:23 PM ET, and `team_best/FINAL_CKPT` was switched by hand at 8:29 PM ET to the TM6 final. The previous value, the TM4 cut `exp_TM4/checkpoints/1794862892`, is kept in `team_best/HISTORY`. Finals are in `~/ippo_runs/tm6_final/`. All games are decisive (0 draws).

| Eval | TM6 final | Old team BEST (TM4 cut) |
|---|---|---|
| h2h 2v2 vs old BEST (504 games) | **57.9%** (292-212) | - |
| h2h 3v3 vs old BEST (504 games) | **60.3%** (304-200) | - |
| Nexto 2v2 (504) | **54.0%** (272-232) | 52.2% (263-241) |
| Nexto 3v3 (504) | **38.5%** (194-310) | 28.6% (144-360) |
| Necto 2v2 (504) | **90.9%** (458-46) | 87.9% (443-61) |
| Necto 3v3 (504) | **90.3%** (455-49) | 81.3% (410-94) |
| Galactus 2v2 (256) | 7.8% (20-236) | 7.8% (20-236) |
| Galactus 3v3 (256) | 7.8% (20-236) | 5.5% (14-242) |
| Galactus 1v1 (504) | 42.9% (216-288) | - |
| Megabyte 2v2 (256) | 12.5% (32-224) | - |
| 1v1 vs ST25 (504) | 51.8% (261-243) | - |

Team stats from the h2h finals (TM6 final vs TM4 cut):

- 2v2: pair800 0.138 vs 0.199, near2 0.187 vs 0.253, no-challenger 0.049 vs 0.049, passes/min 1.10 vs 1.04, role swaps/min 8.67 vs 9.50, last man back 0.916 vs 0.876, double commit 1.9% vs 2.7%.
- 3v3: pair800 0.280 vs 0.369, near2 0.289 vs 0.359, no-challenger 0.035 vs 0.039, passes/min 1.63 vs 1.67, role swaps/min 14.06 vs 15.14, last man back 0.963 vs 0.936, double commit 2.8% vs 3.7%.

Spacing improved vs the TM4 cut but remains well above Nexto (0.06 / 0.13).

TM7 was already running and read `$BT` (the TM4 cut, `exp_TM4/checkpoints/1794862892`) at its start. `team_launch_tm7.sh` also asserts `$BT` must stay that path, so a TM7 restart will refuse rather than silently switch to TM6. TM7's remaining mids, the 2-chunk guard and the PASSIVE_ALARM (h2h vs BEST-team < 0.50 for 2 mids) therefore still compare against the TM4 cut. The switch applies from TM8 (or the next launcher started without that pin). TM7 itself was not modified, restarted, or swapped. The TM6 final is 270-wide and is not in the RLBot pack.

## TM6/TM7 team audit: kickoffs, double commits, reward distribution, Nexto gap (2026-11-19)

This was a read-only audit, so no training code, configs, runs or team_best were changed. The scripts are in `tools/team/tm8_audit/`. The reward-share numbers come from a scratch `reward-audit` mode (`tm8_reward_audit.patch`, which was not merged). Evals use kickoff starts and first goal wins. Nexto plays its scripted speedflip kickoff and its spawns are jittered. Models: TM6 = `exp_TM6/checkpoints/1795044069`, TM7 = the checkpoint at 40.88B.

### Kickoffs and non-takers vs Nexto

| | TM6 2v2 | Nexto 2v2 | TM7 2v2 | TM6 3v3 | Nexto 3v3 | TM7 3v3 |
|---|---|---|---|---|---|---|
| win (first goal) | 53.1% (1008) | 46.9% | 59.3% (504) | 38.2% (1008) | 61.8% | 40.3% (504) |
| first touch alone | 9% | 63% | 7% | 5% | 64% | 2% |
| kickoff won/lost at 1.5s | 30/24 | 24/30 | 20/32 | 21/38 | 38/21 | 15/44 |
| non-taker to own-corner big boost | 48% | 0% | 84% | 92% | 2% | 93% |
| two non-takers on the SAME big pad | - | - | - | 55% | 0% | 71% |
| non-taker dist to ball at touch / +1.5s | 3366/4440 | 1929/2934 | 4383/5458 | 4482/5205 | 2392/3879 | 4487/4631 |

The behaviour from kickoff spawns is fixed: every non-taker retreats to an own-corner big boost. In 3v3 the two non-takers end up on the same pad most of the time, which is the "both go for the same boost" the user reported. In TM6 self-play 3v3 the rate is 36%. Nexto's non-takers take small pads up the middle or follow the taker.

### Live play (from 1s after the first touch)

| | TM6 2v2 | Nexto 2v2 | TM6 3v3 | Nexto 3v3 | TM7 3v3 |
|---|---|---|---|---|---|
| 2 cars <1000 of ball and closing >500 (double commit) | 4.3% | 0.9% | 6.3% | 1.5% | 5.2% |
| 2 cars <800 of ball | 7.2% | 2.1% | 9.7% | 3.8% | 8.4% |
| pair800 | 15.2% | 6.1% | 29.0% | 13.4% | 25.1% |
| teammate re-touch <1s per min | 0.81 | 0.10 | 0.74 | 0.20 | 0.66 |
| boost gained / car-min | 441 | 507 | 346 | 452 | 342 |
| supersonic share | 16.8% | 9.5% | 13.8% | 7.5% | 12.3% |

### Goals conceded (per game; first goal ends the game)

| | TM6 2v2 | Nexto 2v2 | TM6 3v3 | Nexto 3v3 | TM7 3v3 |
|---|---|---|---|---|---|
| open-play concedes (>15s) | 0.345 | 0.307 | **0.508** | 0.265 | 0.484 |
| kickoff-phase concedes (<15s) | 0.124 | 0.224 | 0.110 | 0.117 | 0.113 |
| 0 cars goal-side 1s before | 60% | 38% | 31% | 23% | 33% |
| deepest car to own goal 1s before | 2100 | 1360 | 1221 | 890 | 1118 |
| double commit in last 3s | 15% | 10% | 31% | 26% | 27% |

The 3v3 gap is almost entirely open play: we concede 1.9x as often as Nexto. Kickoff-phase goals are even.

### Reward distribution (self-play, sampled actions, 480k steps, TM7 setter mix)

"dev" is a term's deviation from the team mean, which is the part that tells teammates apart (after team_spirit 0.9).

- TM6 2v2: outcome terms are 72.8% of |r| but 0.6% of dev. goal is 28.4% (>25%), vel_ball_to_goal 19.9%, goal_dist 13.0%. Dev is approach 34%, boost/energy 28%, contact_quality 21% and positioning 13.5%.
- TM6 3v3: outcome is 75.5% of |r| (goal 25.8%) and positioning is 2.7% of |r| / 16% of dev. Mean reward per step: first +1.58, second -0.24, last -0.01.
- TM7 2v2 / 3v3: positioning is 6.3% / 8.4% of |r| and 27% / 33% of dev. teammate_spacing is -0.59 per step for non-first cars. First +1.44 vs last -0.71 (2v2); first +1.42, second -1.06, last -0.77 (3v3). That is a ~2 per step incentive to become first man, and touching makes you first instantly.
- Kickoff pending: face_ball is 50-52% and speed_to_ball 20%. Positioning is 0 because every positioning term is exempt during the kickoff. The only signals a non-taker can act on are boost_keep (+0.13-0.14), energy, boost_change and safe_boost. The non-taker also gets about -0.47 face_ball / -0.19 speed_to_ball per step (3v3). That comes from ZeroSum of the opponents' role-gated first-man terms and is noise it cannot act on.
- Kickoff-pending steps are 0.32% of car-steps in the training mix (kickoff setter weight 0.05).

### Bugs and issues

1. Kickoff tie-break mismatch. RoleTracker picks the lower car index on exact distance ties (team.rs:335, RoleTracker::update `min_by`, which returns the first of equal minima). Obs `team_ranks` / taker flag picks the LEFT car (obs.rs:653 `team_ranks`, flag at obs.rs:698). Exact ties happen on 20% (2v2) and 40% (3v3) of kickoffs, and the two disagree on 55% / ~48% of those. On those kickoffs, rewards pay a different car as "first" than the one the policy is told is the taker.
2. ZeroSum is applied to role-gated terms (rewards/config.rs:423 gate wiring inside the zero-sum wrap, zero_sum.rs). Non-first cars receive -mean(opponent first-man reward), which is pure noise. In TM6 that noise is larger than all of their positioning terms combined.
3. Non-takers get no positioning signal at kickoff: kickoff_exempt plus internal kickoff_pending checks (team_rewards.rs TeammateSpacing :413, LastMan :595, SupportRole :653, KickoffMask :683-727). Energy's boost potential (energy.rs:8 PER_BOOST_POTENTIAL, a full tank is valued like 3000 uu/s of speed) then dominates, so the learned answer is "both go to the nearest big pad".
4. First vs non-first reward asymmetry (+1.4-1.6 vs -0.7 to -1.1 per step in TM7) plus "touch makes you first instantly" rewards role-stealing. This is consistent with 3-4x Nexto's double-commit rate.
5. Some 1v1 rewards assume a single opponent: safe_boost_collect.rs:30, opponent_possession_space.rs:49, aerial_front_bump_setup.rs:56.
6. contact_quality (w250, role_scale 0.25) is ~21% of a goal per hard nose bump near the ball, and +0.6 per step for the first man. It is 18-21% of dev.

Orange mirroring in the role, spacing and support code was checked and is correct.

### Proposed TM8 changes (not implemented; ranked)

1. Defensive positioning for 3v3: add a goal-side/defender-count term for the last man and the second man, rather than spacing alone. We concede 0.51 open-play goals per game vs Nexto's 0.27.
2. Remove the role-steal incentive: flatten the first vs non-first per-step gap. Possible ways are to stop role-gating approach terms inside ZeroSum, apply zero-sum only between first men, or make a touch only take first after a short hysteresis when a teammate was already first and closer in ETA. Target: double commit <2%, pair800 3v3 <0.20.
3. Kickoff roles instead of a blanket exemption: reward a second-man "follow/cheat" spot and a back-post/defensive pad for the third, add a same-pad penalty for teammates, and raise kickoff setter weight to 0.2-0.3. Target: same-pad <10% and kickoff loss rate at Nexto's level.
4. Make tie-breaks consistent (RoleTracker uses the obs left-car rule). This is training-side only.
5. Reduce energy's boost value and boost_keep at kickoff.
6. Lower contact_quality (250 to ~100) or gate it to the first man.
7. Longer-term: an ETA-based role/taker in obs, or a critic role one-hot. Any obs change needs a new RLBot pack export.

## Air-dribble overuse audit (2026-11-19, read-only)

User report (Nov 19): in 1v1, ST25 and TM6 air dribble after they have
already beaten the defender, when a flick or a hard shot would score
sooner. No training change; scripts in `tools/airdribble_audit/`, tables
in `docs/airdribble_audit/summary_{strict,loose}.txt`.

### Method

1v1 trajectories via `TRAJ_DUMP` with the TM6 binary (`indococo-train-tm6-a922fb6`,
greedy, kickoff, first goal wins, both sides): ST25 (`exp_ST25/checkpoints/1794413355`)
vs Nexto 1000 g (89.7% won), ST25 self 1000 g, TM6 (`exp_TM6/checkpoints/1795044069`,
`INDOCOCO_OBS_PRED=1`) vs Nexto 1000 g (90.7%), TM6 self 1000 g; ST25 vs Galactus
from the existing `viz/positions/st25_vs_galactus.jsonl` (200 g, Python).
"Beaten" (strict) = mech.rs `advantage_clear_lane`: we are last toucher within
600 uu of the ball, lead >= 900 uu, nobody in the 1100 uu lane. Loose = defender
>= 200 uu behind the ball. An episode starts at the first beaten step and ends on
a goal, an opponent touch or 8 s; it is an air dribble (AD) when it has >= 2 air
touches (ball z > 320, car z > 250).

### Behaviour (strict)

| Beaten, ball < 3000 uu from the net | AD n | AD goal | AD t_goal | no-AD n | no-AD goal | no-AD t_goal |
|---|---|---|---|---|---|---|
| ST25 vs Nexto | 62 | 35.5% | 2.9 s | 228 | 80.3% | 1.1 s |
| ST25 self | 37 | 40.5% | 1.8 s | 158 | 69.6% | 0.5 s |
| ST25 vs Galactus | 14 | 14.3% | 2.5 s | 22 | 36.4% | 1.5 s |
| TM6 vs Nexto | 65 | 53.8% | 2.9 s | 326 | 79.8% | 1.1 s |
| TM6 self | 39 | 51.3% | 1.4 s | 223 | 64.6% | 0.9 s |

- ST25 turns 33% (vs Nexto), 39% (self) and 43% (Galactus) of beaten episodes into an
  AD; TM6 21% (vs Nexto) and 33% (self). From a ground start ST25 vs Nexto converts
  45.9% with an AD (5.5 s) vs 81.3% without (2.0 s); self 40% vs 75%.
- AD episodes give the defender time back: vs Nexto 31% end in an opponent touch near
  the net (no-AD 17%) and 34% stall 8 s without a result (no-AD 3%).
- AD is not bad everywhere: from our own half (ball >= 6000 uu from the net) ST25 self
  converts 41% with an AD vs 12% without, TM6 self 61% vs 45%. At 3000-6000 uu the two are
  within noise. The overuse is in the attacking third. AD episodes also start 1.4-3.5k uu
  farther out on average, so the all-distance comparison overstates the gap; use the
  distance-bucketed rows.
- Nexto almost never air dribbles (0.12 chains/min, air carry 0.9% of time; ST25 3.2/min,
  20.5% of time vs Nexto, 11.9% in self-play; TM6 2.7/min, 15.1%).

### Rewards (root causes, ranked)

1. **AD shaping pays ~127 reward/s (~10.6% of a goal per second) and is not cut when the
   lane is open.** ST25 = aud.toml: `airdribble` 50, `airdribble_seq` 50, `aerial_distance`
   38 (experiments/aud.toml:12-15). Measured (last 50 iters, metrics.jsonl): `airdribble`
   5.13 per carry step (77/s), `airdribble_seq` ~38/s, `aerial_distance` ~12/s. The trio is
   46.5% of the positive non-zero-sum reward and 75% of a car's own goal reward per step
   (0.92 vs 1.23); TM6 26% (35 / 35 / 38, tm2.toml:11-12). The only open-lane fade is
   `advantage_ad_mult` (mech.rs:203-210): floor 0.25, linear to 3000 uu lead, so at the
   measured 1.2-1.5k lead it is ~0.65. It is computed **once** at carry / chain start
   (air_dribble.rs:241-251, air_dribble_sequence.rs:147-162), so a dribble started before
   the defender was passed keeps x1.0 after he is beaten. `pressure_ad_mult` is 1.0 once
   committed (mech.rs:228). The finish-zone fade only hits balls above ~500 uu
   (air_dribble.rs:225), so a low carry at the net pays in full.
2. **Delay is nearly free at gamma 0.998 and the goal is flat.** `goal` is +/-1200 with no
   speed or time term (goal.rs:18; e8b2_1v1.toml:7). At 15 steps/s, gamma 0.998 costs
   36/s of a sure goal in the first second (120 for 3.5 s), less than one second of AD
   shaping (127/s). TM6 gamma 0.995: 87/s vs ~92/s of 1v1 AD shaping (TM6 weights).
   With measured outcomes (ball < 3000 uu), shooting is still worth more, but the shaping
   cancels 41-55% of the AD's conversion loss for ST25 (vs Nexto: shot 933 vs AD 391 + 220)
   and 44-70% for TM6, so the advantage signal for "finish now" is small.
3. **The finishing term is tiny and doesn't tell a dribble apart from a shot.**
   `clear_path` 42 is 1.2% of positive shaping (25 per payout, 0.09% of steps). It pays any
   touch in the open lane with >= 600 uu/s goalward (clear_path_finish.rs:25,51-59), so
   AD touches at ~700 uu/s also collect it.
4. **Practice mix.** ST25: 15% of episodes are `replay` snapshots (`fr7_snap/train.f32`,
   11,786 FR6-era states recorded 0-1 s before a car is airborne under a high ball,
   train.rs:2603-2607). Only 11% have the defender behind the ball and 2.6% an open lane in
   the attacking half; there is no ground-breakaway / open-net setter. TM6: ~49% of episodes
   are aerial or mechanic drills (aerial_pass 14%, backboard_double_tap 11.8%, replay 11%,
   reset_shot 6%, musty 2.8%, air_near_ball 2.3%, air_reset 1.5%), with no per-mode
   override in train_tm6.toml. The lineage (ADB `wall_air_dribble` 25% -> FR -> ST)
   built the habit in, too.
5. (Minor, unverified impact) `ball_touches` is the per-step CarHitBall count
   (state.rs:181-185), but `airdribble_seq` and `clear_path` treat a touch as
   `touches > prev` (air_dribble_sequence.rs:138, clear_path_finish.rs:45). A step with
   the same or fewer hits than the previous step is not a touch.

### Proposed fixes (not applied)

Solo (next ST run) and TM8 (1v1 share; in 2v2/3v3 the AD terms are spirit-mixed, so the
same gate also cuts teammates' open-net dribbles):
1. **Live open-net gate** on `airdribble`, `airdribble_seq`, `aerial_distance`: each
   step / touch, if `advantage_clear_lane` holds and the ball is within ~4000 uu (y) of the
   net, scale by 0.1 (config keys, default off; min with the locked takeoff mult).
   Expected: removes ~127/s exactly where AD converts 36-54% vs 65-80% for a shot. Leaves
   contested and own-half ADs (where AD converts better) and every flip-reset / musty /
   double-touch term untouched. Risk: low.
2. **Make finishing pay.** Rework `clear_path` to one payout per possession (not per
   touch), > 0 only above ~1500 uu/s goalward, ball < 5000 uu from the net, weight ~150
   (+50% if the goal lands within 2 s). Optional goal-speed bonus (+<=25% of the goal at
   >= 4000 uu/s). Expected: a first-time hard shot or flick from an open lane is worth
   ~+150-190 over carrying it, and an AD finished with a flick still earns it. Risk:
   low-percentage long blasts. The aim factor and the distance cap limit that.
3. **`breakaway` setter**, 5-8% of starts: ball on the ground or bouncing 1500-4500 uu from
   the attacked net, car just behind it moving goalward 1000-1800 uu/s, defender 1200-3000 uu
   behind and out of the lane. Take it from `replay` (15% -> 10%) in ST. In TM8, take it
   from aerial_pass / backboard_double_tap. Gate: re-run this audit, AD share of beaten
   episodes < 3000 uu below 10% (now 21-43%), conversion >= 75%. Risk: fewer aerial reps,
   so keep `replay` >= 10%.
4. Fallback only (ST): AD weights 50/50/38 -> 35/35/27 (TM levels). TM6 at those weights and
   gamma 0.995 uses AD in 21% (vs Nexto) of beaten episodes vs ST25's 33%. Risk: ADs are a
   main weapon (72% of ST25's AD chains vs Nexto end in a goal), so cut globally only if
   1-3 don't move the near-net AD share.
5. Not recommended: lowering gamma for ST. It would make delay cost more, but it changes
   every long-horizon behaviour (defence, boost).

## TM8 — Cross-exam note: rotation cover, kickoff roles, open-net finishing, PFSP (staged 2026-11-19, auto-starts after TM7)

User report (Nov 19): TM6 kickoffs are weak (one car goes, the other two often
go for the same boost), crowding and double commits, losses to Nexto in 2v2
and 3v3; and in 1v1 (ST25, TM6) air dribbles after the defender is already
beaten. Sources: "TM6/TM7 team audit" and "Air-dribble overuse audit" above.
Approved by the user Nov 19 2026, 5:05 PM ET: "Auto-start TM8 (tm8v2 + your
three tweaks) when TM7 finishes". TM7 is not touched (no binary swap, no
config edit); TM8 warm-starts from TM7's last checkpoint at its 5B END.

### Cross-exam (three legs, per the Nov 12 rule)

- **Discord (read-only):** Vermatten: a rotation reward made his bot so
  hesitant it "never goes for the ball anymore" -> measure touch rate and
  first-man aggression, keep goal-side terms small. Vermatten and Ghost
  penalize double commits directly. PigMasta fixed 2v2/3v3 kickoff double
  commits with an obs "you should go for the kickoff" flag (we have a taker
  flag; the tie-break must agree with the rewards). nullptr: open-net air
  dribbles faded once episodes allowed several goals; others decay
  air-dribble reward per touch or scale it with goal proximity; a goal-speed
  bonus works but over-weighting causes fast-goal over-optimization (nullptr
  cut his by ~20%). Demo / bump rewards are kept at ~1% of reward share.
- **Outside research:** goal-side term as "shadow the ball" (on the
  ball-to-own-net line at a ball-relative distance), not distance to goal;
  second / last man only, exactly one cover (pay 1, penalize 0, do not pay 2
  campers), individual, outside per-term zero-sum, small (mid-single-digit
  share), 200M ramp; 5% goalie / shot-on-net setter (Necto GoaliePracticeState
  style). Zero-sum once after mixing (Necto / OpenAI style), or at least keep
  role-gated and positioning terms out of per-term subtraction; a touch must
  not bypass hysteresis. Kickoff setter 0.15; same-pad penalty and boost /
  energy cut in the kickoff phase only; restore non-taker positioning at
  kickoff; taker timeout penalty ~0.1 (Opti / Kaiyo style); one shared
  deterministic tie-break for reward, obs and RoleTracker. Air-dribble gate
  only with possession, lane clear, within ~4000 uu, scale 0-0.05x;
  clear_path 150 with +50% for a goal within 2 s; breakaway setter 5%;
  contested-aerial and wall setters untouched. contact_quality 250 -> 100
  over 200M. Opponent mix 65 latest / 20 past / 15 fixed with PFSP f_hard
  over the fixed pool and a per-bot cap. Keep team_spirit 0.9 and the TM7
  spacing / far / concede terms. Add a passivity / goal-hang alarm.
- **Code + logs (scratch worktree, reward-audit on the frozen TM7 40.88B
  checkpoint, 480k steps, sampled actions):** episodes end at the first goal
  (env.rs OnGoalCondition), so multi-goal episodes are an env change. The
  per-term zero-sum on speed_to_ball / face_ball only handed non-first cars
  -mean(opponent first-man reward). A touch bypassed the RoleTracker
  hysteresis and the reward-side role and the obs taker flag could disagree
  on ties. Self-play kickoffs in the audit mix almost never duplicate (0-1%),
  so the kickoff terms fire rarely there; the weak kickoffs show vs Nexto
  (TM7 3v3: two non-takers on the same big pad 71%, kickoff won/lost at 1.5 s
  15/44). The strict open-net gate fired on ~2% of 1v1 air-dribble reward.

### Reconciliation (what TM8 does)

Adopted from the research leg: shadow cover (exactly one, individual, 200M
ramp 0.25 -> 1, x0.5 in the kickoff phase); speed_to_ball / face_ball out of
per-term zero-sum; obs tie-break shared by RoleTracker, rewards and the obs
taker flag; touch_mode = hysteresis; kickoff setter 0.15, same-pad penalty
(kickoff phase + 3 s), taker time penalty 0.1, energy / boost_keep /
boost_change x0.25 in the kickoff phase, last_man_goalside / support_role /
shadow_cover on at the pending kickoff; open-net gate x0.05 on airdribble /
airdribble_seq / aerial_distance; clear_path once per possession, >= 1500
uu/s goalward, ball < 5000 uu from the net, +50% for a goal within 2 s;
breakaway 5% and goalie_shot 5% setters; contact_quality 250 -> 100 over
200M; PFSP 65 self / 20 past / 15 league (Nexto, Galactus, TM3 final; Nexto
clamp 5-10%, Galactus <= 6%, TM3 <= 6% of all rollouts; f_hard = 1 - x with
the variance form below x = 0.25). Team spirit 0.9 and TM7 spacing / far /
concede_role unchanged; TM7's spacing / last-man / support ramps are held at
their end values (they are relative to spirit_origin and would otherwise
re-ramp from TM7's start values).

The three user tweaks (Nov 19, 5:05 PM ET) on top of the v2 prototype:
1. open-net gate loosened to the air-dribble audit's rule: team possession,
   ball < 4000 uu from the attacked goal line, every living defender >= 200
   uu behind the ball (relative to our attacking goal); x0.05 kept
   (`[open_net] behind = 200`). Superseded Nov 19 9:28 PM ET by the
   either-rule gate (`or_lane = true`, see Evidence).
2. clear_path 150 -> 300 (rest unchanged).
3. shadow_cover 2.0 -> 1.5 (same ramp and kickoff x0.5).

Deferred: zero-sum subtracted once after mixing (changes every term's scale;
needs its own audit); multi-goal episodes (env change); raising the explicit
double-commit penalty (already ~0.6% of reward; revisit after TM8's first
evals); TeamMaxing; ETA roles (RLBot pack change); critic role one-hot
(vendoring rlgymppo-model); a team_spirit schedule. Obs stays 270 and the
action space is unchanged, so no RLBot pack change is needed.

### Evidence

Reward shares, % of sum |reward| after mixing, frozen TM7 40.88B, 480k steps,
end-of-ramp weights (v2 = prototype before the tweaks, TM8 = final):

| term | 1v1 TM7 / v2 / TM8 | 2v2 TM7 / v2 / TM8 | 3v3 TM7 / v2 / TM8 |
|---|---|---|---|
| clear_path | 0.33 / 0.39 / 0.77 | 0.24 / 0.36 / 0.69 | 0.15 / 0.22 / 0.51 |
| shadow_cover | - | - / 5.72 / 4.22 | - / 5.99 / 4.40 |
| airdribble | 3.33 / 3.41 / 3.25 | 1.06 / 0.98 / 1.00 | 0.55 / 0.50 / 0.52 |
| airdribble_seq | 1.80 / 1.86 / 1.78 | 0.61 / 0.60 / 0.62 | 0.28 / 0.28 / 0.30 |
| contact_quality | 5.75 / 2.44 / 2.41 | 3.23 / 1.23 / 1.21 | 2.36 / 0.92 / 0.93 |
| goal | 24.75 / 26.38 / 26.69 | 25.72 / 25.40 / 27.10 | 24.02 / 23.05 / 25.37 |
| touches / car-min | 44.5 / 44.8 / 44.8 | 13.3 / 13.5 / 13.7 | 7.14 / 7.16 / 7.32 |
| deepest-car depth uu | 4822 / 4822 / 4823 | 2605 / 2606 / 2608 | 1555 / 1546 / 1548 |

Open-net gate fire rate (scratch counter build, 240k steps): share of the
gated terms' |reward| collected while the gate is open, loose (TM8) vs
strict (v2): 1v1 5.2% vs 2.2% (car-steps 5.8% vs 1.7%), 2v2 3.0% vs 5.4%,
3v3 1.9% vs 5.0%. The loose rule is ~2.4x broader in 1v1 but narrower in
team modes (one wide goal-side defender blocks it). Code 5005500 adds
`or_lane` (beaten by either rule): 1v1 4.3%, 2v2 6.1%, 3v3 4.8%
(240k-step audits, about +-1 point of noise).

**Decision (user, Nov 19 2026, 9:28 PM ET): `or_lane` enabled for TM8.**
The gate now fires when EITHER the >= 200 uu behind-ball rule OR the
clear-lane rule holds (`[open_net] behind = 200, or_lane = true` in
tm8.toml), ~4.3% / 6.1% / 4.8% of the gated air-dribble reward in
1v1 / 2v2 / 3v3. Same binary (indococo-train-tm8-5005500 already has
`or_lane`); config-only change, made before TM8 started.

2M-step smoke from the TM7 40.88B checkpoint (self-play, 100 games per mode
vs the start checkpoint; +-10 wins is noise): control (TM7 config) 2v2 56-44,
3v3 53-47; TM8 v1 55-45, 44-55 (1 draw); v2 52-48, 46-54. Both TM8 arms trail
the control in 3v3 by ~1 sigma each (watch item: h2h alarm). v2 3v3 pair800
0.235 (ctl 0.244), double commit 0.017 (0.022), passes/min 1.75 (1.55).
Touches and deepest-car depth flat in all arms (no passivity sign).

### Spec

Code 86e8858 + 5005500; binary
/opt/dlami/nvme/ippo_bins/indococo-train-tm8-5005500 sha256
544de3023bb184917ffc1d2edccbdb29f62369a3cbcdad73781d5c6f25a43ff3. Tests: lib 170 / bin 12 /
reward_parity 33 / team_obs 1 / pred_obs 1 / obs_ext 1 passed; launch dry run
(the launcher's train_tm.toml build, league + PFSP, 3 iterations) clean.
tm8.toml (extends tm7.toml), train_tm8.toml, tm_TM8.env, team_launch_tm8.sh,
tm8_window.sh, tm8_after_tm7.sh. RUN=TM8, warm start = TM7's last checkpoint
at END (START_IS_TEAM=1, obs 270 copied as is), 5B steps, CHUNK 100M, 1 PPO
epoch, no bf16, critic warm-up 20M, LR 5e-5 held to STEPS-1B then 1B cosine
to 0.4x, nice 19. BT = team_best = TM6 final (exp_TM6/checkpoints/1795044069),
read once at launch and asserted (BT_PIN) like TM7 pinned the TM4 cut.
Fallback: if TM8 dies before its first chunk, tm8_window.sh continues TM7 as
TM7r (TM7 binary, tm7.toml, train_tm7.toml) through team_launch_tm8.sh.
TEAM_NO_FOLLOWUP stays set (no TM7r / TM8r chain); TEAM_QUEUE must be empty.

PASSIVE_ALARM (any rule in the same mode for 2 mids in a row -> exp_TM8/PASSIVE_ALARM):
TM7's rules and thresholds (passes/min 2v2 < 0.85, 3v3 < 1.30; deep last man
2v2 > 0.56 / 3v3 > 0.73 with h2h < 0.48; Nexto 2v2 < 0.40, 3v3 < 0.20; near2
2v2 < 0.06, 3v3 < 0.10; no-challenger > 1.5 x 0.0404 / 0.0329 = 0.061 /
0.049), h2h vs BEST-team (TM6 final) < 0.50, plus passivity vs TM7's final
(tm8_work/cut/passive_base.json, TM7 final vs TM6 final 200 games per mode
with the TM8 binary, measured by the waiter at cut-over): touches per
car-minute < 0.85 x base, or deepest-car distance to the own back wall <
0.80 x base (the deepest car sits >20% deeper).

Waiter tm8_after_tm7.sh (log tm8_work/cut/cutover.log): waits for TM7's
latest checkpoint >= END, no TM7 trainer and exp_TM7/mid/<END>; BLOCKED and
exit if TM7's launcher dies early or train.log has FATAL. Then TM8 in tmux
ippo_team window tm8, the passivity baseline, push of
checkpoints_to_test/tm7_<N>M.bpk (not promoted), TM7 finals after TM7's
launcher exits (h2h vs TM6 400 per mode, Nexto / Necto 300 per mode, nice 19,
cut/finals/finals.json), and the kickoff eval of TM8's first mid vs Nexto in
2v2 / 3v3 (504 games each, tm8_audit_traces.py: same-pad rate, kickoff
won / lost, first touch, goals within 8 s -> cut/kickoff/kickoff_eval.json;
compare with the TM6 / TM7 rows of the team audit).

### Watch

3v3 h2h vs TM6 in the first mids (smoke dip); touches / depth vs the base;
kickoff same-pad rate vs Nexto (TM7 3v3 71%); PFSP shares in train.log
(Nexto should sit at its 5-10% clamp); clear_path share rising without
fast-goal over-optimization (nullptr's warning).

## TM7 results: team BEST = TM7 final (2026-11-20)

Final checkpoint `exp_TM7/checkpoints/1795170349` (42956.9M steps; last checkpoint at END, also TM8's warm start and `checkpoints_to_test/tm7_42957M.bpk` @ d12b8ca). The launcher's 504-game panel (`tm7_final/`) used the selected mid-eval chunk `exp_TM7/checkpoints/1795156750` (42385.7M; team gate score 0.5735) and compared h2h against the TM4 cut, because `team_launch_tm7.sh` had pinned `$BT` to that path at TM7's start. After the launcher exited, `tm8_after_tm7.sh` ran a second panel on the END checkpoint vs the current team BEST (TM6 final, `exp_TM6/checkpoints/1795044069`) at `/opt/dlami/nvme/tm8_work/cut/finals/` (h2h 400 games per mode, Nexto / Necto 300). Team gate (`tm7_final/TEAM_PROMOTE.json`, recommendation only) said promote (score 0.5735). The user approved it on 2026-11-20 at 2:30 PM ET, and `team_best/FINAL_CKPT` was switched by hand to the TM7 END checkpoint. The previous value, the TM6 final `exp_TM6/checkpoints/1795044069`, is kept in `team_best/HISTORY` and remains on disk (TM8's BT and a league opponent). All games are decisive (0 draws).

| Eval | TM7 final (42956.9M) | Old team BEST (TM6 final) |
|---|---|---|
| h2h 2v2 vs old BEST (400 games) | **53.0%** (212-188) | - |
| h2h 3v3 vs old BEST (400 games) | **55.75%** (223-177) | - |
| Nexto 2v2 (300) | **53.0%** (159-141) | - |
| Nexto 3v3 (300) | **36.3%** (109-191) | - |
| Necto 2v2 (300) | **95.3%** (286-14) | - |
| Necto 3v3 (300) | **89.0%** (267-33) | - |

Team stats from the h2h finals (TM7 final vs TM6 final, 400 games):

- 2v2: pair800 0.115 vs 0.144, near2 0.160 vs 0.192, no-challenger 0.049 vs 0.048, passes/min 1.10 vs 1.13, role swaps/min 8.87 vs 8.92, last man back 0.923 vs 0.908, double commit 1.5% vs 1.9%.
- 3v3: pair800 0.234 vs 0.287, near2 0.247 vs 0.295, no-challenger 0.037 vs 0.040, passes/min 1.77 vs 1.59, role swaps/min 13.70 vs 14.78, last man back 0.968 vs 0.952, double commit 2.1% vs 2.7%.

Spacing improved vs the TM6 final in both modes (pair800 and near2 down) and is still well above Nexto (0.06 / 0.13).

The launcher panel (`tm7_final/`, 42385.7M vs the TM4 cut, 504 games unless noted) is kept for the record: h2h 2v2 **60.5%** (305-199), h2h 3v3 **68.5%** (345-159); Nexto 2v2 58.9% (297-207) vs TM4 48.4%, Nexto 3v3 38.9% (196-308) vs TM4 22.8%; Necto 2v2 92.5% (466-38) vs TM4 88.7%, Necto 3v3 91.1% (459-45) vs TM4 80.2%; Galactus 2v2 10.5% (27-229 of 256) vs TM4 8.6%, Galactus 3v3 9.4% (24-232 of 256) vs TM4 5.1%; Galactus 1v1 47.2% (238-266); Megabyte 2v2 9.0% (23-233 of 256); 1v1 vs ST25 51.6% (260-244).

TM8 was already running and read `$BT` (the TM6 final, `exp_TM6/checkpoints/1795044069`) at its start. `team_launch_tm8.sh` also asserts `$BT` must stay that path, so a TM8 restart will refuse rather than silently switch to TM7. TM8's remaining mids, the 2-chunk guard and the PASSIVE_ALARM (h2h vs BEST-team < 0.50 for 2 mids) therefore still compare against the TM6 final. The switch applies from TM9 (or the next launcher started without that pin). TM8 itself was not modified, restarted, or swapped; its BT stays pinned to TM6 (intentional). `TEAM_NO_FOLLOWUP` is set. The TM7 final is 270-wide and is not in the RLBot pack.

## TM9 — Cross-exam note: 3v3 kickoff same-pad / one-corner (staged 2026-11-20, auto-starts after TM8)

User report (Nov 20): TM8's kickoff same-pad fix is 0% in 2v2 vs Nexto and
still 67% in 3v3; 2v2 non-takers go to the own-corner pad even more than
TM7, and 3v3 first-touch / 1.5 s W/L vs Nexto did not recover. Sources:
the TM8 first-mid kickoff eval (`tm8_work/cut/kickoff/kickoff_eval.json`,
ckpt 1795173441) and the TM6/TM7 team audit. Approved by the user Nov 20
2026, 3:58 PM ET: "Yes, build TM9 as proposed and arm it to start when TM8
finishes". TM8 is not touched (no binary swap, no config or script edit);
TM9 warm-starts from TM8's last checkpoint at its 5B END (47,956.9M, not a
mid-best).

### Cross-exam (three legs, per the Nov 12 rule)

- **Discord (read-only):** The kickoff split and the obs "you should go
  for the kickoff" flag (PigMasta / the TM8 taker-flag work) are real
  evidence that taker vs non-taker disagreement, not just a missing pad
  penalty, can wreck a kickoff; TM8 already shares the RoleTracker
  tie-break with the obs taker flag, and this run does not reopen that.
  TeamMaxing (max over teammates instead of a mean blend) was raised as
  a way to stop a weak kickoff role from being averaged away, with the
  caveat that it is a 2v2-shaped idea: past 2v2, max(team) can hide a
  lingering third man and conflict with team_spirit 0.9, the Vermatten
  passivity risk. The pad-order hazard is the orange-side boost-pad
  list: timers are 180°-mirrored by reversing the rlgym-order list, and
  a typo or a missing RocketSim small pad would silently mis-bind an
  orange timer (sanity-checked below; not a stop). Galactus remains the
  yardstick for whether a team change is real, not just a Nexto-kickoff
  overfit; mid and final hooks keep the Galactus games, and this run
  does not retune the PFSP Galactus clamp.
- **Outside research:** The durable kickoff fix in the literature and in
  other bots is job / pad *assignment* (who takes, who cheats, who
  gets which pad) rather than a post-hoc overlap slap. Exclusive
  left/right locking is the obvious assignment rule; it was considered
  and skipped (below). A small positive cheat / small-pad term for the
  uncapped non-taker, a kickoff job in the obs, ETA roles, and a
  TeamMaxing aggregator stay on the defer list. Zero-sum subtracted
  once after mixing, multi-goal episodes, a stronger explicit
  double-commit penalty, critic role one-hot (vendoring rlgymppo-model),
  and a team_spirit schedule stay deferred from the TM8 note.
- **Code + logs (scratch worktree, no trainer touch):** 2v2 same-pad
  0% is a no-op, not a successful fix. `KickoffSamePad` only penalizes a
  pair of living teammates when neither is First, and the audit metric
  `same_pad_two_nontakers` is False unless there are two non-takers, so
  2v2 cannot fire. `same_big_pad_two_cars` was already 0% on TM6 and TM7
  2v2 vs Nexto (the taker goes to the ball). The 2v2 "fix" was never
  evidenced; own-corner taking rose TM6 48.5% -> TM7 83.5% -> TM8 91.7%
  and transfers into 3v3 (mode_mix 0.35 of training is 2v2). In 3v3 the
  TM8 penalty does fire: every one of 338 same-pad metric events on the
  TM8 vs Nexto traces also had a simultaneous 1500 uu overlap (median
  27 steps, ~1.8 s). Weight 0.5 is drowned by `boost_keep` 5.0: -0.5 /
  step for 1.8 s is about -13.5, while 33 -> 100 boost is about +0.142 /
  step after `kickoff_scale` ends, already +21 in ~10 s. Grace mismatch:
  the pad term stays on for 3 s after the first touch, but energy /
  boost_keep / boost_change return to full weight at 1 s, which favors
  the pad collector for the last 2 s of the penalty. Nexto almost never
  sends a non-taker to a big own corner (small pads ~60%, cheat ~30%,
  big_own_corner 1.9%).

### Reconciliation (what TM9 does)

- `kickoff_same_pad` 0.5 -> 5.0, still individual (no team_spirit blend,
  not zero-sum). Same 1500 uu radius and 3 s pad grace. A typical 1.8 s
  overlap is now about -135, larger than a short burst of boost_keep.
- New knob `team.kickoff_one_corner = true`: at most one non-taker may
  take or head to an own-corner big pad during the kickoff phase. The
  first non-taker inside the radius of an own-corner pad (`pad.y *
  attack_sign < 0` and `|y| > 2000`) is the claimant; any other
  non-taker heading to *any* own-corner (inside the radius, or closing
  > 200 uu/s on either own-corner, not only the nearest) is then paid
  -1 (weight 5.0). 2v2 (one non-taker) is a no-op, so the working 2v2
  corner-boost habit is kept; the original same-pad term stays as a
  backstop. 1v1 is also a no-op.
- `kickoff_scale_grace_s = 3.0` for the boost `PhaseScale` only (energy,
  boost_keep, boost_change stay at x0.25, shadow_cover at x0.5, for the
  same 3 s as the pad term). Spacing / double_commit / teammate_far
  `kickoff_exempt` stays at `kickoff_grace_s = 1 s`.
- Flatten `term_ramp` at the TM8 end values: `contact_quality` weight
  baked to 100 (the e8b2 base is 250, TM8's ramp ended at 0.4, so a
  naive flatten to 1.0 with the base 250 would have restored 250) and
  ramp [[0.0, 1.0]]; `shadow_cover` ramp held at 1.0 (weight 1.5). A new
  `spirit_origin` would otherwise re-ramp them. `critic_warmup_steps`
  and the LR `hold_steps` are recomputed from TM8's END as the new
  start (20M warmup, hold to STEPS-1B, 1B cosine to 0.4x, same shape as
  TM8).
- Team spirit stays [[0.0, 0.9]]. Obs 270, action space, PFSP 65/20/15
  and clamps, and the setter mix (kickoff 0.15, breakaway 0.05,
  goalie_shot 0.05) are unchanged, so the kickoff effect is not
  confounded with a mix change and no RLBot pack change is needed.
- PASSIVE_ALARM keeps TM8's rule shapes; h2h is vs BEST-team (now the
  TM7 final). PASSIVE_BASE is rebuilt at cut-over from TM8's final vs
  TM7 (200 games per mode, TM9 binary).
- Mid evals add a Nexto same-pad audit (`tm8_audit_traces.py` on
  TRAJ_DUMP traces from the existing Nexto mid games, 2v2 and 3v3):
  `same_pad_two_nontakers`, `same_big_pad_two_cars`, non-taker
  destinations, kickoff W/L at 1.5 s and 3 s, first touch, goal_8s,
  written into mid.jsonl alongside the existing mid hooks.

**Left/right locking was skipped.** Assigning the two 3v3 non-takers to
exclusive corners would send a same-side center spawn across the field
to the far pad; that is not what Nexto does (the second non-taker
cheats or takes small pads) and can be a worse kickoff than leaving
the far-side car to cheat. `one_corner` is the smaller rule: one
non-taker may still take a corner, the other is pushed off *both*
corners.

Deferred (unchanged from the TM8 note, plus the research-leg job/pad
assignment items above): post-mix zero-sum, multi-goal episodes,
stronger double_commit, TeamMaxing, ETA roles / RLBot pack, critic
role one-hot, a team_spirit schedule, a cheat/small-pad bonus, a
kickoff-job obs flag.

### Sanity checks (Discord pad-order hazard and the RocketSim small-pad fix)

Run on this vendor tree (rocketsim 0.3.3, not a silent fix). No
stop-the-arming bug was found.

- Orange pad timers in `obs.rs` `build_head`: `pad_order` nearest-matches
  each rlgym `BOOST_LOCATIONS` entry to a RocketSim pad, then orange
  (`invert`) emits `timers.iter().rev()`. 32 of 34 list pairs are exact
  180° counterparts (`(x, y)` <-> `(-x, -y)`). The only typo is rlgym
  `BOOST_LOCATIONS[27] = (-940, 3310)` vs RocketSim `(-940, 3308)` (and
  vs the 180° of index 6, `(940, -3308)`). `pad_order` still binds that
  entry uniquely to the correct sim pad (2 uu; next pads are hundreds
  of uu away), and after `.rev()` every orange timer tracks the
  180°-rotated physical pad. Reward `BIG_PADS` and `is_own_corner_pad`
  use world coordinates and `attack_sign()` (blue own-corners y =
  -4096, orange y = +4096), not the obs list order, and match the six
  RocketSim big pads exactly. The 3310 table quirk was not "fixed".
- This RocketSim build has the standard soccar layout: 28 small + 6 big
  pads, both +y small pads at y = 3308, `CYL_RAD_SMALL = 144`,
  `COOLDOWN_SMALL = 4`, `BOOST_AMOUNT_SMALL = 12`. No missing or swapped
  small-pad position was found.

### Spec

Code fb49992; binary /opt/dlami/nvme/ippo_bins/indococo-train-tm9-fb49992
sha256 125aca14679d32ea470506fe97535223e54ffa8acbad623d53874e4585af4c57. Tests: lib 176 / bin 12 / reward_parity 33 / team_obs 1
/ pred_obs 1 / obs_ext 1 passed (unit tests cover 2v2 one_corner no-op,
3v3 any-own-corner penalty, orange `attack_sign` mirroring, mid-pad ok,
and tm9.toml parse / hold ramps). Smoke: 2.0M steps per arm (8 x 250k),
kickoff-only setters, 48 games / 4 threads, from TM8 mid 1795205170
(44,580.2M), nice 19, cores 28-31, scratch `tm9_work/smoke` (not
exp_TM9). 3v3: `Reward/kickoff_same_pad` mean -0.150, RewardNonzero
0.0300 (mean/nonzero = -5.00, the new weight; all 8 iteration rows
nonzero). 2v2: mean 0, RewardNonzero 0 on all 8 rows (no-op confirmed);
`boost_keep` / `kickoff_taker` / `shadow_cover` still fired, so the
reward stream was live. TM8's trainer and binaries were not touched.
tm9.toml (extends tm8.toml), train_tm9.toml, tm_TM9.env,
team_launch_tm9.sh, tm9_window.sh, tm9_after_tm8.sh. RUN=TM9, warm start
= TM8's last checkpoint at END (START_IS_TEAM=1, obs 270 copied as is),
5B steps, CHUNK 100M, 1 PPO epoch, no bf16, critic warm-up 20M, LR 5e-5
held to STEPS-1B then 1B cosine to 0.4x, nice 19. BT = team_best = TM7
final (exp_TM7/checkpoints/1795170349), read once at launch and asserted
(BT_PIN). Fallback: if TM9 dies before its first chunk, tm9_window.sh
continues TM8 as TM8r (TM8 binary, tm8.toml, train_tm8.toml) through
team_launch_tm9.sh so BT stays the TM7 final (team_launch_tm8.sh would
refuse, because it still pins the TM6 final). TEAM_NO_FOLLOWUP stays
set (no TM8r / TM9r chain from a finished launcher); TEAM_QUEUE must be
empty. team_best is not changed.

PASSIVE_ALARM (any rule in the same mode for 2 mids in a row ->
exp_TM9/PASSIVE_ALARM): TM8's rules and thresholds (passes/min 2v2 <
0.85, 3v3 < 1.30; deep last man 2v2 > 0.56 / 3v3 > 0.73 with h2h <
0.48; Nexto 2v2 < 0.40, 3v3 < 0.20; near2 2v2 < 0.06, 3v3 < 0.10;
no-challenger > 1.5 x 0.0404 / 0.0329 = 0.061 / 0.049), h2h vs
BEST-team (TM7 final) < 0.50, plus passivity vs TM8's final
(tm9_work/cut/passive_base.json, TM8 final vs TM7 final 200 games per
mode with the TM9 binary, measured by the waiter at cut-over): touches
per car-minute < 0.85 x base, or deepest-car distance to the own back
wall < 0.80 x base.

Waiter tm9_after_tm8.sh (log tm9_work/cut/cutover.log): waits for TM8's
latest checkpoint >= END, no TM8 trainer and exp_TM8/mid/<END>; BLOCKED
and exit if TM8's launcher dies early or train.log has FATAL. Then TM9
in tmux ippo_team window tm9 (from the END ckpt, not a mid-best), push
of checkpoints_to_test/tm8_<N>M.bpk (not promoted), the passivity
baseline, TM8 finals after TM8's launcher exits (h2h vs TM7 and vs TM6,
400 per mode, Nexto / Necto 300 per mode, spacing / role / same-pad
audit, nice 19, cut/finals/finals.json), and the kickoff eval of TM9's
first mid vs Nexto in 2v2 / 3v3 (504 games each, tm8_audit_traces.py ->
cut/kickoff/kickoff_eval.json).

### Watch

3v3 same-pad vs Nexto at the first mid (TM8 67%, TM7 71%; aim well under
that, Nexto is ~9% / 0% same_big) without 2v2 Nexto WR or 2v2
corner-taking collapsing; 1.5 s / 3 s kickoff W/L and first touch, not
just the pad rate; `Reward/kickoff_same_pad` magnitudes in 3v3 vs a 2v2
no-op; h2h vs TM7; touches / depth vs the new PASSIVE_BASE; Galactus
mids as the overfit yardstick; PFSP shares (Nexto at its 5-10% clamp).

## TM10 — Cross-exam note: support-car playmaking demo / bump (staged 2026-11-21, auto-starts after TM9)

User report (Nov 21, after trying `tm8_45582M.bpk`): "much better than
before... some potential for playmaking. If the original person who takes
the ball up doesn't score or the other person is going to get it, they
should bump and demo the other team." Approved by the user Nov 21 2026:
"Put that in tm10 and run tm10". TM9 (kickoff fix) is not touched (no
binary swap, no config or script edit, not stopped) so its kickoff test is
not confounded; TM10 warm-starts from TM9's last checkpoint at its 5B END
(52,957.0M, not a mid-best).

### Cross-exam (three legs, per the Nov 12 rule)

- **Discord (read-only):** No direct recipe for a support man demoing to
  set up a teammate. killerbox's ImprovedDemoReward: bump 0.15 + 0.35 x
  speed^2, +1 per demo. PigMasta: keep demo at ~1% of the reward share and
  measure what bumps actually do to results. Rolv: a demo habit, once
  learned, is hard to unlearn. Several demo-farming warnings (bots chasing
  demos instead of playing the ball). Seer gap noted by the community:
  "teammate double demo to clear the net" is something top bots do not do.
- **Outside research:** Every public team bot pays demos flat and ungated
  by role: Necto demo 8 / goal 10, Kaiyo 6 / 10, Seer 0.3 vs ~1.3, Zealan
  ~10% of a goal, CUCAI 5 / 300. Nobody conditions on support role or
  attacking context, so there is no evidence either way for a gated term;
  the gating below is our own design to avoid the farming failure mode.
- **Code + logs:** `demo` = 50 (about 4% of goal 1200), ungated and
  team-spirit blended at tau 0.9, so 90% of a demo's value is shared and
  the first man and support car are paid the same. `role_scale` /
  `role_*_gate` can only pay non-first cars LESS than the first man (scale
  <= 1 relative to first), so it cannot upweight support; a new term is
  needed. Eval demos are ~0.15-0.23 per game in TM8 vs TM6 h2h.

### Reconciliation (what TM10 does)

- Leave `demo` (50, flat, blended) alone; raising it mostly buys more demo
  chasing (Rolv / farming warnings, flat in every public bot).
- New `src/rewards/playmaking_demo.rs`, two terms with the same detection:
  `playmaking_demo` 150 (~12.5% of a goal) per qualifying demo and
  `playmaking_bump` 20 x `min(1, dv/900)^1.5` per qualifying bumper (nose)
  bump with victim dv >= 400 uu/s and above the bumper's own dv (wheel /
  side / roof / back contacts pay 0).
- Paid only to the support car: 2v2 `Role::Last`, 3v3 `Role::Second`; the
  3v3 last man gets 0 (stays home); first man 0; 1v1 no-op. Same
  RoleTracker params as the other role terms (margin 300, hold 8, obs
  tie-break, touch hysteresis).
- Attacking context: ball in the offensive half, OR our first man is the
  last toucher and the ball is out of our defensive third. Nothing pays
  with the ball or the support car in our defensive third, or while the
  kickoff is pending, or if no living teammate is first man.
- Victim in the play (step before contact): closest living opponent to the
  ball, OR victim ETA to ball <= our first man's ETA + 0.4 s, OR their last
  defender (deepest opponent) while our first man has possession.
- Contact within 4000 uu of the ball, except a last defender that is
  shading the shot (goal-side, within 1200 uu of the ball -> net line)
  while our first man has possession. Never a teammate.
- Cap: 2 paid playmaking events (demos + bumps) per car per episode.
- Individual (post team-spirit, like contact_quality), not zero-sum. Ramp
  0.25 -> 1.0 over the first 200M of TM10 (`term_ramp`, relative to
  spirit_origin). The optional pressure term is skipped for this cut.
- Logged: `Reward*/playmaking_demo`, `Reward*/playmaking_bump`,
  `RewardFirst/` / `RewardOther/` splits (role_metrics), and
  `Events/Playmaking demos per min` / `Events/Playmaking bumps per min`
  (per car-minute, same basis as `Events/Demos per min`).

### Spec

`experiments/tm10.toml` extends `tm9.toml` (all TM9 terms, the kickoff
fix and held ramps unchanged); `train_tm10.toml` = `train_tm9.toml`;
`tm_TM10.env` = `tm_TM9.env` with the TM10 binary / templates /
`TM10_START_CK` / PASSIVE_BASE from TM9's final; `team_launch_tm10.sh` =
`team_launch_tm9.sh` (BT pinned to the TM7 final). 1 epoch, no bf16,
CHUNK 100M, 5B steps (52,957.0M -> 57,957.0M), LR 5e-5 held to STEPS-1B
then 1B cosine to 0.4x. `tm10_after_tm9.sh` (armed under setsid, log
`/opt/dlami/nvme/tm10_work/cut/cutover.log`) waits for TM9's normal exit
at END, starts TM10 in tmux `ippo_team:tm10` (`tm10_window.sh`; falls back
to TM9r with the TM9 binary if TM10 dies before its first chunk), pushes
`checkpoints_to_test/tm9_<N>M.bpk` (not promoted), writes the passivity
baseline (TM9 final vs TM7, TM10 binary), runs TM9 finals after TM9's
launcher exits (h2h vs TM7 = team_best and vs TM8 final, 400 per mode,
Nexto / Necto 300 per mode, Nexto kickoff audit 504 -> cut/finals/), and
logs TM10's playmaking metrics at its first mid. Unit tests in
`playmaking_demo.rs` cover support-only pay, teammate victims, out-of-play
victims, defensive third, kickoff, the 4000 uu / shading exception, bump
part / impact gates, the cap and 3v3 / 1v1 roles; `tm10_adds_playmaking_on_top_of_tm9`
checks the config chain.

### Watch

`Events/Playmaking demos per min` vs `Events/Demos per min` (farming =
total demos up while goals / h2h flat or down), `RewardOther/playmaking_*`
vs `RewardFirst` (first must be 0), h2h vs TM7 and Nexto 2v2 / 3v3 WR, 3v3
last-man depth and `deep_*` / no-challenger (support car leaving cover),
double commits and pair800, Galactus mids as the overfit yardstick.

## TM8 results: team BEST = TM8 final (2026-11-21)

Final checkpoint `exp_TM8/checkpoints/1795278408` (47957.0M steps; last checkpoint at END, also TM9's warm start and `checkpoints_to_test/tm8_47957M.bpk` @ 406cd04). The launcher's 504-game panel (`tm8_final/`) used that same END checkpoint and compared h2h against the TM6 final, because `team_launch_tm8.sh` had pinned `$BT` to that path at TM8's start. After the launcher exited, `tm9_after_tm8.sh` ran a second panel on the END checkpoint vs the current team BEST (TM7 final, `exp_TM7/checkpoints/1795170349`) and vs the TM6 final at `/opt/dlami/nvme/tm9_work/cut/finals/` (h2h 400 games per mode, Nexto / Necto 300). Team gate (`tm8_final/TEAM_PROMOTE.json`, recommendation only) said promote (score 0.568). The user approved it on 2026-11-21 at 2:22 PM ET, and `team_best/FINAL_CKPT` was switched by hand to the TM8 END checkpoint. The previous value, the TM7 final `exp_TM7/checkpoints/1795170349`, is kept in `team_best/HISTORY` (and `team_best/FINAL_CKPT.bak_tm7_20261121`) and remains on disk (TM9's BT, the TM10 waiter's hardcoded BT, and a league opponent). All waiter h2h games are decisive (0 draws).

| Eval | TM8 final (47957.0M) | Old team BEST (TM7 final) |
|---|---|---|
| h2h 2v2 vs old BEST (400 games) | **58.5%** (234-166) | - |
| h2h 3v3 vs old BEST (400 games) | **55.25%** (221-179) | - |
| h2h 2v2 vs TM6 final (400) | **62.0%** (248-152) | - |
| h2h 3v3 vs TM6 final (400) | **60.75%** (243-157) | - |
| Nexto 2v2 (300) | **60.3%** (181-119) | - |
| Nexto 3v3 (300) | **50.0%** (150-150) | - |
| Necto 2v2 (300) | **92.7%** (278-22) | - |
| Necto 3v3 (300) | **91.3%** (274-26) | - |

Team stats from the h2h finals (TM8 final vs TM7 final, 400 games; TM8's own rates):

- 2v2: pair800 0.092, near2 0.140, no-challenger 0.048, passes/min 1.14, double commit 3.2%, deep last man 0.604, touches/car-min 15.81, deepest-car depth 2946.
- 3v3: pair800 0.218, near2 0.234, no-challenger 0.038, passes/min 1.50, double commit 5.4%, deep last man 0.740, touches/car-min 8.30, deepest-car depth 1988.
- Kickoff vs Nexto in this panel: same-pad 0% in 2v2, 29.96% in 3v3 (same-big 29.76%).

The launcher panel (`tm8_final/`, 47957.0M vs the TM6 final, 504 games unless noted) is kept for the record: h2h 2v2 **58.1%** (293-211), h2h 3v3 **66.7%** (336-168); Nexto 2v2 58.3% (294-210) vs TM6 54.0%, Nexto 3v3 45.1% (227-276, 1 draw) vs TM6 35.1%; Necto 2v2 93.8% (473-31) vs TM6 91.9%, Necto 3v3 93.5% (471-33) vs TM6 88.7%; Galactus 2v2 9.4% (24-232 of 256) vs TM6 8.2%, Galactus 3v3 7.0% (18-238 of 256) vs TM6 5.5%; Galactus 1v1 50.4% (254-250); Megabyte 2v2 4.7% (12-244 of 256); 1v1 vs ST25 56.9% (287-217).

TM9 was already running and read `$BT` (the TM7 final, `exp_TM7/checkpoints/1795170349`) once at its start. `team_launch_tm9.sh` also asserts `$BT` must stay that path, so a TM9 restart will refuse rather than silently switch to TM8. TM9's remaining mids, the 2-chunk guard and the PASSIVE_ALARM therefore still compare against the TM7 final. The TM10 waiter (`tm10_after_tm9.sh`, pid 4043816) had already passed its arm-time `team_best == TM7` check and uses a hardcoded TM7 path for the passivity baseline and TM9 finals, so it was not edited and was left running. `team_launch_tm10.sh` was changed to take `$BT` from `BT_PIN` (the TM7 final) instead of from the live `team_best/FINAL_CKPT` pointer, so TM10 will still start with BT=TM7 after TM9 and will not die because the pointer now names TM8. The switch applies from the next launcher started without that pin. TM9 itself was not modified, restarted, or swapped; its BT stays pinned to TM7 (intentional). `TEAM_NO_FOLLOWUP` is set. The TM8 final is 270-wide and is not in the RLBot pack.

## TM9 results: team BEST = TM9 final (2026-11-22)

Final checkpoint `exp_TM9/checkpoints/1795388102` (52957.1M steps; last checkpoint at END, also TM10's warm start and `checkpoints_to_test/tm9_52957M.bpk` @ 26db722). The launcher's 504-game panel (`tm9_final/`) used that same END checkpoint and compared h2h against the TM7 final, because `team_launch_tm9.sh` had pinned `$BT` to that path at TM9's start. After the launcher exited, `tm10_after_tm9.sh` ran a second panel on the END checkpoint vs the TM7 final and vs the then-current team BEST (TM8 final, `exp_TM8/checkpoints/1795278408`) at `/opt/dlami/nvme/tm10_work/cut/finals/` (h2h 400 games per mode, Nexto / Necto 300). Team gate (`tm9_final/TEAM_PROMOTE.json`, recommendation only) said promote (score 0.5801). The user approved it on 2026-11-22 at 7:45 PM ET, and `team_best/FINAL_CKPT` was switched by hand to the TM9 END checkpoint. The previous value, the TM8 final `exp_TM8/checkpoints/1795278408`, is kept in `team_best/HISTORY` (and `team_best/FINAL_CKPT.bak_tm8_20261122`) and remains on disk. All waiter h2h games are decisive (0 draws).

| Eval | TM9 final (52957.1M) | Notes |
|---|---|---|
| h2h 2v2 vs TM7 final (400 games) | **57.5%** (230-170) | old BT for TM9/TM10 |
| h2h 3v3 vs TM7 final (400 games) | **65.5%** (262-138) | |
| h2h 2v2 vs TM8 final (400) | **51.75%** (207-193) | old team BEST |
| h2h 3v3 vs TM8 final (400) | **47.75%** (191-209) | |
| Nexto 2v2 (300) | **60.3%** (181-119) | |
| Nexto 3v3 (300) | **48.7%** (146-154) | |
| Necto 2v2 (300) | **95.7%** (287-13) | |
| Necto 3v3 (300) | **92.0%** (276-24) | |

Team stats from the h2h finals (TM9 final vs TM7 final, 400 games; TM9's own rates):

- 2v2: pair800 0.099, near2 0.145, no-challenger 0.049, passes/min 1.36, double commit 3.3%, deep last man 0.597, touches/car-min 15.36, deepest-car depth 2989.
- 3v3: pair800 0.203, near2 0.224, no-challenger 0.034, passes/min 1.72, double commit 5.3%, deep last man 0.760, touches/car-min 8.66, deepest-car depth 2028.
- Kickoff vs Nexto in this panel: same-pad 0% in 2v2, **13.89%** in 3v3 (same-big 13.69%). At 1.5 s in 3v3, win share 0.1429, loss share 0.3909, neutral 0.4663.

The launcher panel (`tm9_final/`, 52957.1M vs the TM7 final, 504 games unless noted) is kept for the record: h2h 2v2 **58.7%** (296-208), h2h 3v3 **67.7%** (341-163); Nexto 2v2 62.3% (314-190) vs TM7 57.5%, Nexto 3v3 47.4% (238-264, 2 draws) vs TM7 39.3%; Necto 2v2 93.7% (472-32) vs TM7 92.7%, Necto 3v3 93.3% (470-34) vs TM7 94.4%; Galactus 2v2 10.2% (26-230 of 256) vs TM7 9.8%, Galactus 3v3 10.2% (26-230 of 256) vs TM7 5.1%; Galactus 1v1 54.6% (275-229); Megabyte 2v2 12.5% (32-224 of 256); 1v1 vs ST25 56.5% (285-219).

TM10 was already running and set `$BT` from `BT_PIN` (the TM7 final, `exp_TM7/checkpoints/1795170349`) once at its start; mid-evals, the 2-chunk guard, the PASSIVE_ALARM and TM10's own finals therefore still compare against the TM7 final. `team_launch_tm10.sh` does not re-read `team_best/FINAL_CKPT` for `$BT` (that change landed with the TM8 promotion in 883f173), so this pointer update cannot abort or silently retarget the running TM10 or a TM10 restart. TM10 itself was not modified, restarted, or swapped; its BT stays pinned to TM7 (intentional). The switch applies from the next launcher started without that pin. `TEAM_NO_FOLLOWUP` is set. The TM9 final is 270-wide and is not in the RLBot pack.

## TM11 — Cross-exam note: defending grounded carries + 3v3 kickoff outcome (staged 2026-11-23, auto-starts after TM10)

Goal (user): a policy that generalizes across opponent playstyles; current weak spots are
Galactus-style grounded roof carries (Galactus 2v2/3v3 mids 0.02–0.15) and 3v3 kickoffs
(TM9 finals vs Nexto at 1.5 s: win 0.143 / loss 0.391). TM10 is not touched (binary, scripts,
configs, tmux window, TEAM_NO_FOLLOWUP). TM11 starts from TM10's final if it held up vs TM7
(mean h2h >= 0.50, each mode >= 0.45), else from the TM9 final; BT is pinned to the TM9 final
(team_best). team_best is never changed without the user's OK.

### Cross-exam (three legs, per the Nov 12 rule)

- **Discord (read-only):** RLGym + RLBot read-only search (Nov 23): Galactus Griefer roles announced (42–28 in 1s/2s/3s + 2v3/1v2/1v3); musty and reset-musty flicks are Galactus's primary edge and Rou_Ad noted self-play stops practicing or defending them; soft distillation is common in top chains (e.g. Nuclear Vibes ~120B); for demos, HappyBavarian07 guards kickoffs and PigMasta keeps demo share <1%; for kickoffs, Rou_Ad trained against Nexto kickoffs in 2s/3s and PigMasta noted Nexto is weak to slow kickoffs. THEBIGTHREE "terminal sauce" (starting 1–10 s before goals from 1v1 replays: "the last part is really the key"): **Unverified**, single-source, not reproduced in our code, logs, or any public bot; recorded, not acted on.
- **Outside research:** Lucy-SKG's KRC (kinesthetic reward combination): multiply normalized factors so a term pays only when every factor holds (geometric-mean style), instead of summing terms the policy can farm one at a time. Public team bots pay challenges ungated or not at all. Other outside findings deferred to TM12+: `rocketsim_rs` (VirxEC, MIT) for direct C++ RocketSim bindings in Rust (benchmarking in parallel for a C++ Galactus slice), Kickstarting (Schmitt et al. 2018) / PPD decaying soft KL (`λ→0`) over plain BC, death masking for demoed rows (~0.5% of rows), PopArt return normalization, asymmetric critic role inputs, and N-car failure-state replay; cap gameplay levers at 2–3 per run so attribution stays clean.
- **Code + logs:**
  - `standardize_returns` divides rewards by a running return std (~1020 in TM10). A term's
    weight / 1020 is its per-event size seen by PPO.
  - TM10 reward share: goal 25.8%, vel_ball_to_goal 19.4%, goal_dist 12.5%, kickoff_same_pad 0.07%,
    playmaking_demo 0.01%.
  - Demoed cars aren't masked (normal rows; respawn timer is in the obs).
  - The critic sees the actor's obs: team cols 86–89, no hysteretic role.
  - h2h role metrics used default RoleParams (no obs tiebreak, instant touch), not the trained
    hysteresis.
  - **Correction:** the team `replay` setter does not park cars. `SetterMix::apply` places
    support cars after every two-car setter. Zeroing it in 2v2/3v3 is a mix choice, not a bug
    fix.
  - There were no per-team-size setter weights; TM11 adds `mode_weights`.

### Reconciliation (what TM11 does)

- **Setters:**
  - New `defend_carry` (9% of starts all modes; 20–22% vs Galactus): an opponent carries on its
    roof at our net from 1500–4000 uu, with our first man goal-side and far (80%) or ball-side
    behind (20%).
  - `replay` stays 9% in 1v1 and is 0 in 2v2/3v3.
  - The 3v3 kickoff start rises to 19% (2v2 stays 15%).
- **`defend_carry` / `carry_break`** (individual, first man only for the shaping):
  - Shaping is cbrt(goal-side x closing speed x proximity), paid only during an opponent's
    grounded roof carry that threatens our net.
  - The break event is +1 when a defender's touch or bump ends the carry and it isn't regained
    for 8 steps (cap 3 per episode).
  - Weights 40 / 600 (calibrated in the smoke run: RewardAbs shares defend_carry 0.0510%,
    carry_break 0.0287%, combined s=0.0797% < 1%, so k=min(0.01/s, 40/20, 600/300)=2,
    hitting the hard caps; post-scale combined share ≈ 0.16%. kickoff_outcome share 0.171%
    ≤ 1% so W stays 120), about 0.16% of the reward. The 1–3%
    target would need goal-scale payouts, which invite farming, so it is capped at 40 / 600.
- **`kickoff_outcome`** (individual): at 1.5 s after the first touch (the audit's window),
  clamp(team-frame ball y / 1500, ±1). Paid to the 1st and 2nd man in 3v3, the taker (full) and
  the other car (half) in 2v2, nothing in 1v1. W = 120 (10% of a goal).
- `kickoff_same_pad` / `kickoff_one_corner` / `kickoff_taker` and TM10 playmaking are
  inherited. Playmaking ramps are held at 1.0 so the new spirit_origin doesn't re-ramp them.
- **Measurement:**
  - h2h uses the run's role params (role metrics not comparable with TM6–TM10 numbers) and
    adds demos/bumps per minute.
  - Every eval goes through `run_eval` (timeout, stderr kept); a missing eval fails closed
    (no score, gate fails, alarm says missing).
  - The score drops Necto (saturated).
  - Galactus/Nexto mids are 200 games.
  - Finals run the C++ Galactus fidelity report (report-only).
  - Galactus 1v1 Rust numbers stay inflated (see "Eval fidelity").
- **Deferred to TM12:**
  - Death masking of demoed rows.
  - A role input to an asymmetric critic.
  - PopArt.
  - N-car failure-state replay (ST32-style) for team modes.
  - The C++ Galactus training slice.
  - A raised demo weight (Rolv / farming warnings stand).

### Success criteria (TM11 final vs the TM9 final, 504 games)

- Gate: mean h2h >= 0.52, each mode >= 0.48; Galactus and the external mean not below TM9's by
  > 0.04.
- 3v3 kickoff vs Nexto at 1.5 s: win >= 0.20 and loss <= 0.33.
- Galactus (C++ fidelity, py_exact) 2v2 / 3v3 not below TM10's final by > 0.03.
- Events/Carry breaks per min rising over the run.
- No passive alarm two mids in a row.
- Nexto 2v2 >= 0.55, 3v3 >= 0.45.

## Eval fidelity: Galactus headline metric, diag fix, Rust vs C++ engine (2026-11-23)

People beat Galactus in real Rocket League (C++-engine behaviour) while our
Rust-trainer numbers said ST25 wins ~70% against it. This note covers what was
built and measured. Everything here is report-only: no promotion rule, BEST or
team_best was changed.

### E1. Headline metric = Python harness, C++ RocketSim 2.1.1, exact spawns

- `tools/pool_eval/gal_fidelity.py` + `experiments/gal_fidelity.sh` report three numbers per mode:
  - `py_exact` (the headline): Python harness, C++ engine, exact kickoff spawns.
  - `py_jitter`: the same with the old 60 uu / 4° jitter.
  - `rust`: `galactus-h2h` with `H2H_JITTER=1`.
  - `gap = rust - py_jitter` (same protocol on both engines). It alarms when the gap is over 5 points.
- Output goes to `<final>/gal_fidelity.jsonl`.
- `pool_eval.py` gained `--team-size {1,2,3}` and `--exact-spawns`.
- `poolkit/team_obs.py` is a Python port of the 235/270-wide team obs (with the ball-prediction and big-pad extension), and kind `indococo_team` (`IndococoTeamPolicy`) uses it. Checked against Rust `indococo-train record` with `team_obs_parity.py`: argmax agreement is ≥ 99.83%, and the rest is the engine's ball-prediction difference.
- Supported configurations:
  - 1v1-only checkpoints (106-wide, e.g. ST25): 1v1.
  - TM checkpoints (235/270): 1v1, 2v2 and 3v3.
- Hook: `team_launch.sh` / `st_launch.sh` run it after finals, detached, when `GAL_FIDELITY=1` (off by default).
  - `GAL_FID_RUST_BIN` picks a jitter-capable binary for the Rust leg. Older ST binaries ignore `H2H_JITTER`.
  - `GAL_FIDELITY=1` needs `experiments/gal_fidelity.sh` and `tools/pool_eval/gal_fidelity.py` (plus `poolkit/team_obs.py`) synced into the live `$C` code copy. If they are missing the hook logs `GAL_FIDELITY: ... missing, skipped`. It holds `flock -n $R/.gal_fidelity.lock`, so a second fidelity run never stacks on the first (the ≤ 2 heavy jobs rule).
  - Failure handling: a failed or timed-out Rust leg writes `rust_error` and `"alarm": null`, never a silent `false`. Timeouts are `GAL_FID_TIMEOUT` (3h, whole run) and `GAL_FID_RUST_TIMEOUT` (3600 s per Rust leg). Each row records `seed` and `rust_bin`.

400 games per cell (both sides, seed 424242). Rust = Python-jitter protocol on Rust rocketsim 0.3.3.

| policy | mode | py_exact (headline) | py_jitter | rust | gap | alarm |
|---|---|---|---|---|---|---|
| ST25 final | 1v1 | 0.320 (500 g) | 0.408 | 0.690–0.698 | +0.285 | YES |
| TM9 final (1795388102) | 1v1 | 0.360 | 0.335 | 0.533 | +0.198 | YES |
| TM9 final | 2v2 | 0.125 | 0.110 | 0.125 | +0.015 | no |
| TM9 final | 3v3 | 0.078 | 0.095 | 0.088 | -0.008 | no |
| TM10 56283.8M (1795462497) | 1v1 | 0.300 | 0.343 | 0.470 | +0.128 | YES |
| TM10 56283.8M | 2v2 | 0.110 | 0.103 | 0.110 | +0.008 | no |
| TM10 56283.8M | 3v3 | 0.110 | 0.068 | 0.073 | +0.005 | no |

Reading:
- The Rust engine inflates 1v1 Galactus win rates by 13–29 points. 2v2/3v3 agree within noise.
- In C++ no checkpoint beats Galactus: about 30–36% in 1v1 and 7–13% in teams.
- The routine's check-in should quote `py_exact` from `gal_fidelity.jsonl`, plus the alarm, as the Galactus number. The Rust `gal_*` mid-eval fields stay as a cheap trend line only.

### E2. diag_gal fixed: classify at the scorer's final touch, rotation logged

- `tools/galactus/diag2.py` records touches, demos and the last 4 s of frames, with car forward/up, flip state and demo state. It uses exact spawns by default.
- `tools/galactus/analyze2.py` classifies each goal at the scorer's last touch T. It separates causal demos (defender already demoed at T) from incidental ones (after T, which v1 counted as the cause).
  - Roof carry: ball in the car frame |x| < 140, |y| < 100, 80 < z < 230, for ≥ 0.25 s of the 1.5 s before T.
  - Flick: a flip started during, or ≤ 0.3 s after, the carry. Its direction comes from how the nose moved.

ST25 vs Galactus, C++, exact spawns, 200 games: 75-125 (0.375).

Sample sizes differ: the E1 ST25 headline `py_exact` = 0.320 is over 500 games, while this diag2 run is 0.375 over 200 games (different seeds; the two are within about 2 SE). The Rust-only-wins table in E3 is from 41 decided games only.

Goals conceded to Galactus (125):

| shot type | goals | share |
|---|---|---|
| roof carry, pushed in without a flip | 74 | 59% |
| aerial (ball z > 300) | 20 | 16% |
| musty-style flick (carry + backflip) | 19 | 15% |
| ground shot | 5 | 4% |
| deflection off defender | 3 | 2% |
| front flick | 2 | 2% |
| unclassified | 2 | 2% |

So 76% are carry-based.

| ST25 (defender) at the shot | goals | share |
|---|---|---|
| goal-side far | 80 | 64% |
| ball-side, out of position | 22 | 18% |
| goal-side near (< 1200 uu) | 20 | 16% |
| demoed at the shot (causal) | 1 | 1% |
| unclassified (shot > 4 s before goal) | 2 | 2% |

- ST25 was also demoed after the shot in 72 of these goals (58%). These are incidental, not the cause.
- In short, Galactus scores mostly by dribbling the ball in on its roof, with musty flicks used to finish. ST25 is usually goal-side but loses to the carry. Demos almost never cause a goal.

ST25's 75 goals:

| shot type | goals | share |
|---|---|---|
| carry push | 25 | 33% |
| kickoff (≤ 6 s) | 19 | 25% |
| aerial | 10 | 13% |
| ground shot | 10 | 13% |
| deflection off defender | 5 | 7% |
| unclassified | 6 | 8% |

### E3. Rust rocketsim 0.3.3 vs C++ RocketSim 2.1.1

How it was run:
- `tools/galactus/engine_compare.py` generates 320 open-loop scenarios (8 families × 40, 2 s each). Each has an initial ball and car state plus per-tick controls.
- Each scenario runs on the C++ engine through the Python bindings, and on the Rust crate through `tools/galactus/engine_replay` (standalone crate, `rocketsim =0.3.3`). The vendored copy only adds an opt-in quantize switch, so it behaves the same.
- Both engines are deterministic: repeat runs are bit-identical.
- Chaos baseline: C++ against itself with the car moved by 0.5 uu at the start.

| family | ball err @1 s / @2 s, uu (med/p90) | car err @2 s | C++ vs C++ +0.5 uu (car / ball @2 s) |
|---|---|---|---|
| ball only | 0/0, 1/2 | – | 0 |
| ground shot | 0/2, 1/12 | 4/33 | 1/4, 0/6 |
| dribble (roof carry) | 8/32, 20/99 | 13/20 | 0/1, 8/21 |
| flick off a carry | 28/268, 73/691 | 23/72 | 3/23, 10/43 |
| random driving + jumps | – | 92/218 | 1/1 |
| bump / demo | – | 174/297 | 1/1 |
| wall drive | – | 23/54 | 4/11 |
| aerial | 0/0, 0/1 | 11/78 | 1/71 |

Findings:

- Ball flight and simple shots match. Car physics does not.
  - The gap is systematic: 1–2 orders of magnitude above the chaos baseline.
  - rocketsim 0.3.5 is no closer, and its bumps are worse.
- Single-mechanic isolation (`unit_mech.py`, `air_ctl.py`, `pitch_probe.py`):
  - **Pitch lock bug (largest).** Rust zeroes pitch air-control torque while `flip_time < PITCHLOCK_EXTRA_TIME` (0.3 s) without checking that the car has flipped. `flip_time` is 0 after every state set or reset, so in Rust a car cannot pitch in the air for the first 0.3 s of every episode. Held pitch then lags C++ by 23° after 0.25 s and 75° after 0.5 s. Yaw and roll match exactly. Once the 0.3 s has passed, pitch matches C++ to 0.1°. The same check also applies after a landing mid-flip; that case was not measured separately.
  - **Reset contact artifact.** After `set_car_state` the Rust car has no wheel contacts for one tick (`on_ground=false` in the first obs of every h2h kickoff), so a jump on that tick becomes a dodge. `refresh_car_contacts` fixes it, but no setter calls it.
  - **Ground drive.** Throttle, brake and steer forces differ by 10–30 uu/s, and landing response by about 20 uu/s.
  - **Dodges.** Impulses match within 8 uu/s across a 7×7 pitch/yaw grid.
  - **Carries and contact.** Ball velocity diverges by > 20 uu/s during the roof carry itself, before any flick. Carry duration is the same on average (109 vs 108.5 ticks).
    - Diagonal back flicks off a carry leave Rust's ball 153 uu/s faster (+13%) and 12° off. Pure front, back and side flicks are within 1–2%.
  - **Bumps.** Post-bump speed is 7% higher in Rust, p90 |dv| is 1267 uu/s (outcomes flip), and there are 18 vs 17 demos out of 40.
- Kickoff-artifact A/B (`H2H_KICKOFF_FIX=1` in `jittered_reset`: `flip_time=1` and `refresh_car_contacts` for every car after the reset; diagnostic, off by default).
  - Setup: ST25 (`exp_ST25/checkpoints/1794413355`) vs Galactus 1v1, 400 games per run, `H2H_JITTER=1`, 8 threads.
  - Binary: `/opt/dlami/nvme/galgap/tgt_train/release/indococo-train`, built from this branch (sha256 `cf54747b…`; `strings` shows `H2H_KICKOFF_FIX`).
  - Logs: `/opt/dlami/nvme/galgap/e3/ab_fix{0,1}.log` and `ab_fix{0,1}_r2.log`.

| H2H_KICKOFF_FIX | run 1 | run 2 | pooled (800 g) |
|---|---|---|---|
| 0 (off) | 0.680 (272-128) | 0.6725 (269-131) | 0.676 ± 0.017 |
| 1 (on) | 0.6625 (265-135) | 0.6675 (267-133) | 0.665 ± 0.017 |

  - The difference is −0.011 ± 0.024: not significant. The two reset artifacts are real port bugs, but they explain about 0–1 point of the ~27-point gap (pooled 0.676 Rust vs 0.408 Python jitter), not 6.
  - Correction of an earlier draft: it quoted 0.745 (fix off) vs 0.683 (fix on). Both runs were on `/home/ubuntu/galgap_tgt/release/indococo-train`. Sourcing `fr9_env.sh` changed directory, so that binary was built from `code_fr9`, does not contain the flag, and both runs were the same unpatched binary. The 6-point spread was run-to-run variation; those logs are `/home/ubuntu/galgap_h2h_fix{0,1}.log`.
  - The earlier 0.690–0.698 baseline (TM10 and ST36 binaries) agrees with this binary's 0.676 within about 1 SE.
  - The gap is therefore the car-physics and contact differences above. Galactus's carry and flick control was learned in the C++ engine and degrades in Rust.
- ST25's Rust-only wins (`coarse_goals.py`: one classifier with inferred touches on 8-tick samples for both engines; Rust from h2h decision dumps of unpatched binaries: dumps 1–2 from `exp_TM10/indococo-train`, dumps 3–6 from the `code_fr9` build): 41 decided Rust games (6 dumps, 0.659) against the 200 C++ diag2 games (0.375). Rates are per game:

| per game | Rust | C++ |
|---|---|---|
| Galactus goals | 0.34 | 0.63 |
| Galactus carry/flick goals | 0.15 | 0.40 |
| ST25 kickoff goals | 0.22 | 0.10 |
| ST25 carry goals | 0.24 | 0.10 |
| Galactus ball-side / out of position at ST25's shot | 74% | 47% |

- In Rust, Galactus's main weapon, the roof carry, works less than half as often, and Galactus is more often caught out of position.
- ST25 exploits this with kickoff goals and its own carries. Both win rates collapse in the C++ engine.

### Recommendation

Switch the training Galactus (and every Galactus number we act on) to the C++ engine. Fix the two cheap Rust bugs now regardless. Don't rely on randomization.

1. **Fix the Rust port.**
   - Cost: 1 day for the pitch-lock (`&& has_flipped` guard) and reset-contact fixes. Measured value at kickoff: about 0–1 point (A/B above). They are still correct to fix, mostly for air resets mid-episode.
   - The remaining car, contact and suspension divergence means re-porting Bullet and vehicle details against C++ RocketSim with `engine_compare.py` as the test. That is open-ended: weeks, with no guarantee.
2. **Switch the trainer's Galactus games to C++.**
   - Galactus can't run alone in another engine; the whole arena for those games has to be C++.
   - Options: the rocketsim-rs C++ bindings as an alternate arena backend for the Galactus opponent slice, or the Python harness as a sidecar league stream.
   - Cost: about 2–4 days of integration plus lower throughput on that slice. It removes the bias at the source.
3. **Randomize** (physics or contact noise).
   - Cost: about 1 day.
   - It does not remove the systematic biases (pitch lock, ground forces). At best it makes policies robust and still leaves the Rust number untrustworthy.

## Trainer speedups (Nov 24–25, 2026) — Cross-exam note

Phase 1 implements concurrent mid-evals, a Nexto inference fix, and
`async_collect` plus a high-priority collect stream. The smaller critic,
gated learner items, and 100M A/B arms are phase 2. Live TM11 is not
touched. Every lever defaults off.

### Cross-exam (three legs, per the Nov 12 rule)

- **Discord (read-only, Nov 24):** The 1M sps claims are mostly GPU-resident
  sim + rewards + learner, captured with CUDA graphs. Bjarne (RLBot, 11/16):
  all 29 rewards as GPU tensor ops in the same CUDA graph as the sim, about
  895k steps/s on one RTX 5090 (8,192 arenas, 4 cars each). Skye (RLGym, 11/8):
  RocketChad3 "1M player-SPS on a single GPU with 1M param attention" (per-car
  count). blueshift (RLGym, 11/18): 600k now, as high as 1M on a 4090 once
  both sim and training ran on the GPU. Foxe and naraeh wrote CUDA ports of
  RocketSim; naraeh's is bit-exact, ~4–5M ticks/s on a 3080, 1v1 only for now.
  CPU-sim setups top out around 500k overall and often quote collection-only
  (~2× the overall figure). PigMasta (buta-ppo): "just over 1m collection sps"
  but 650–710k total; he credits stepping physics for one group of envs while
  the GPU runs inference for the other, bf16, CUDA graphs, RocketSim v3, and
  Linux over Windows. whinerbox (4090, 10M-param net): 500k collection, 240k
  overall. Stonki (5080, 650k-param policy): ~500k overall. CryyStall (RLBot,
  9/7): millions of sps take good hardware plus closed-source optimizations.
- **Outside research:** buta-ppo, RLGymPPO_CPP, and GigaLearn READMEs (notes
  in `/workspace/sps_1m_research.md`). buta-ppo's published overall is ~580k
  sps with a ~6M-param net, bf16, and CUDA graphs; on our L4 at our 15.6M-param
  net size the same style of setup only reached ~111k. Our box does ~1.3M
  steps/s of pure physics on 8 threads, so the sim is not the bottleneck.
  APPO/IMPALA-style literature treats one-update policy lag as benign when
  PPO clipping is on (clip fraction here is ~0.001, KL ~1.4e-4). That is the
  reason `async_collect` is a speed lever rather than a learning-rule change;
  quality is still gated on a later A/B, not assumed.
- **Code + logs (this plan, `/workspace/speedup_plan.md`):** TM11 last
  iteration: `Timing/consumption` 2.18 s, of which the logged PPO phases
  (value inference 0.27, upload 0.22, staging 0.11, enqueue 0.25, optimizer
  0.002, GAE 0.002) leave ~1.4 s in the final `Transaction::execute()`
  readback. The learner is GPU-bound, not launch-bound, so CUDA graphs are
  expected 0–5% and gated on a profile run (GO only if launch-gap share
  ≥ 15%). Nexto: `NfModel { module: Mutex<CModule> }`, 2 pools serialize on
  one lock, inference 17.1 s of a 19.6 s collect. `async_collect` already
  exists (`learn_overlapped`) and was benchmarked Nov 10: collection inflated
  from 2–4 s to 7.9–11.9 s because the collect stream is low-priority
  (`getStreamFromPool(false, …)`). Mid-evals are CPU-only (flex + CPU
  libtorch, EV_THREADS=8) and compete for CPU, never GPU. TM11 holds 12.2 /
  23.0 GiB, so every GPU test while it lives uses `mini_batch_size = 50_000`
  and a pid-only memory watchdog.

### Reconciliation (phase 1)

- Do not chase a GPU sim or CUDA graphs in this phase. Profile first; graphs
  are a hard NO-GO unless the launch-gap share is ≥ 15%.
- Concurrent mids (`CONCURRENT_MIDS`, default 0) hide the ~9 min mid-eval
  pause. One-chunk lag on the guard rollback is documented and accepted.
- Nexto: replica `Mutex`es, optional `chunk_rows`, and `nf_intra_threads`,
  all defaulting to today's behavior. Optional CUDA retrace is time-boxed
  to 45 min and may come back NO-GO.
- `async_collect` stays default-off. The new `collect_stream_priority` flag
  (default false) is the key sub-lever for the Nov 10 collect inflation.
  No bf16, 1 PPO epoch, CHUNK 100M, numpy 1.26.4.

### Flags (all default off; `team_launch_next.sh` only)

- `NEXTO_REPLICAS`, `NEXTO_CHUNK`, `NF_INTRA`: written into the nexto/necto
  external block and top-level `nf_intra_threads` only when set. Defaults
  (`replicas = 1`, `chunk_rows = 0`, no `nf_intra_threads`) render as today.
- `ASYNC=1` writes `async_collect = true`. `ASYNC_PRIO=1` also writes
  `collect_stream_priority = true`.
- Official `team_launch_tm11.sh` is not edited.

### Phase 1 measurements (Nov 24, 2026)

- **N0 nf-bench** (CPU, nice 19, during TM11 train, not mid; 240-run grid;
  default `tch::get_num_threads()=16`; callers=2). Baseline (1/0/0) 2v2/384
  median 51.157 ms. Best deploy combo **replicas=8, intra=2, chunk=64**:
  23.916 ms (2.14×) on 2v2/384 and 38.539 ms (2.14×) on 3v3/576.
- **Parity:** `nf_replica_chunk_parity` with `NEXTO_DIR` set, 2,000 rows
  2v2 and 3v3, passed in 2.70 s (default path bit-identical; chunked path
  within the stated 1e-4 / 99.9% argmax tolerances).
- **nexto-h2h** 40-game 2v2, TM10 scratch ckpt, defaults on the new binary
  vs `48e4dd3H1`: wr 0.600 vs 0.625, |Δ|=0.025, 2σ≈0.218. PASS within 2σ.
  Not bitwise identical (`jitter=true`).
- **Nexto-only collect**, mb 50k, mid windows (GPU free, CPU contended;
  different mids, not interleaved). Base `48e4dd3H1` (20:43–20:52 UTC, 4
  iters during mid evals): collection median 117.83 s (137.55, 93.92,
  132.82, 102.84). New 8/2/64 (21:27–21:34 UTC, 12 iters until TM11
  returned; started ~4 min into the mid): collection median 27.52 s,
  0.23× base (first 4: median 36.85 s, 0.31×). Pass (≤ 0.5×) on medians.
  The toml asked for 4 iters; `critic_warmup_steps` on the TM10 ckpt
  scheduled a 67-iter policy_lr=0 warmup, so the new arm kept going until
  the watchdog aborted. Collection timing is still valid (Nexto infer is
  unchanged by critic-only updates). Bench scripts now force
  `critic_warmup_steps = 0`.
- **Async + `collect_stream_priority`:** mid-window, GPU free, CPU
  contended by mid evals, mb 50k, flags default off.
  - `off` (12 iters, drop first 3): collection median 2.440 s, consumption
    ~2.41 s, implied wall ~4.85 s.
  - `async` (9/12, then the 9800 MiB mid-guard tripped): two collect
    spikes 90.9 s and 100.8 s; drop3 collection median 5.841 s. Slower
    than off — the Nov 10 collect-stream inflation. NO-GO without
    `collect_stream_priority`.
  - `async_prio` (fresh process, 12/12 in 114 s, same mid, nexto-h2h
    running): collection 6.431, 4.027, 3.349, 3.987, 4.757, 3.971, 3.718,
    3.979, 4.392, 54.891, 4.998, 4.529; drop3 median 4.392 s (one 54.9 s
    spike). Implied wall ~4.4 s vs off ~4.85 s ≈ **0.9×**, not the hoped
    1.6×. Not interleaved ABC in one process; one round; no clean
    uncontended pair.
  - Lag/KL, N=10, same TM10 scratch seed, `critic_warmup_steps=0` (PHASE
    iterations=Some(10)). All three arms wrote checkpoints with
    cumulative_timesteps 57,957.2M → 57,960.2M (exactly 10×300k).
    Iter 1 KL is ~0 on every arm (off 7.2e-8, async 5.0e-8, prio 6.4e-7),
    so the 5% relative gate is not meaningful at that scale. Iters 2–10:
    async and prio KL are often 2–10× sync early, later closer to 1.4–2×;
    clip stays tiny (off ≤ 6.5e-4, async ≤ 1.3e-3, prio ≤ 2.1e-3). The
    written 5%/2× quality gate is not met. Absolute movement is small.
    Flags stay default off. No separate one-iter resume probe.
- Optional N-GPU Nexto retrace was not started (mid windows were used
  for collect and async; 45 min cap still open).

## TM12 — Cross-exam note: Nexto kickoff fidelity + role-aware critic (staged 2026-11-24)

Goal (user): generalizing 2v2/3v3 team play; Nexto is the key external opponent; success = Nexto > 0.55 (2v2) / 0.45 (3v3) for
3+ mids with double commits and pair800 down. TM11 (from the TM10 final, BT = TM9 final) is not touched.

### Cross-exam (three legs, per the Nov 12 rule)

- **Discord (read-only; not re-checked live on Nov 24, from the TM6–TM11 legs):** Rou_Ad trained against Nexto kickoffs in 2s/3s and
  PigMasta noted Nexto is weak to slow kickoffs (Nov 23); PigMasta's kickoff taker flag (we have it, tie-break unified in TM8);
  Vermatten / Lamp passivity warnings for rotation/support rewards; PigMasta ~1 % demo share, Rolv "a demo habit is hard to unlearn";
  TeamMaxing contested (JPK314, JeffA233).
- **Outside research:** MAPPO (Yu et al. 2021): training-only critic with agent-specific global state beats global-only /
  concatenated-obs critics on SMAC; Overcooked replication 3/3 vs 0/3 seeds at equal budget on a coordination-heavy layout;
  role-conditioned critics (DRG-MAPPO). In-house: pre-concede (ST31) and pre-demo (ST30) replay failed their gates.
- **Code + logs:** the training Nexto (`NfPolicy`) never plays Nexto's scripted speedflip kickoff, while every Nexto eval does
  (`nectofam.rs:41-43`, `"kickoff_script": true`). 3v3 kickoff vs Nexto at 1.5 s is 0.150 / 0.414 over 19 TM11 mids
  (TM10 0.148 / 0.431, TM7 0.15 / 0.44) — TM11's criterion (≥ 0.20 / ≤ 0.33) failed. TM11 vs the TM9 pin (mids 0.534 / 0.544)
  equals TM10's final vs TM9 (0.524 / 0.548); Nexto-game live pair800 (2v2 0.088, 3v3 0.186), double commit (0.025 / 0.041),
  concedes with pair800 in the last 3 s (0.32 / 0.61) are unchanged from TM10. Carry breaks/min flat (0.015–0.017); demos flat
  (0.126–0.131/min, no farming). TM11's new terms are ~0.16–0.17 % of reward each. The critic sees only the actor's obs.

### Reconciliation (what TM12 does)

- Lever 1: `kickoff_script = true` for the training Nexto (per-tick speedflip as taker, β 0.5 for non-takers, as in bot.py;
  default false), kickoff setter `opp_weights = { nexto = 0.30 }`. PFSP clamps unchanged.
- Lever 2 (only if its smoke passes before launch; else dropped and reported): critic-only inputs (hysteretic role one-hot, ETA rank, teammates'
  roles), zero-init widened critic, actor/obs/bpk unchanged. Not combined with KWI-19's smaller critic.
- Lever 3 (eval-only): Nexto-game dc / pair800 / concede-structure keys in mid.jsonl; Necto kickoff audit as held-out; BT = TM10.
- Unchanged: warm start, obs, team_spirit 0.9 schedule, all TM10/TM11 terms, 1 epoch, no bf16, CHUNK 100M, LR schedule, PFSP.
  No KWI-19 speedups unless the user approves after the speedup report.

### Success criteria (TM12 final vs TM10 final, 504 games)

- Gate: mean h2h ≥ 0.52, each mode ≥ 0.48; external mean not below TM10's by > 0.04.
- 3v3 kickoff vs Nexto at 1.5 s: win ≥ 0.20, loss ≤ 0.33; Necto kickoff audit not worse than the start checkpoint's.
- Nexto 2v2 ≥ 0.55, 3v3 ≥ 0.45 for 3+ mids, with Nexto-game double commit and pair800 below TM10's (2v2 0.0251 / 0.0904,
  3v3 0.0400 / 0.1869).
- No passive alarm two mids in a row; demos/min not above 0.16 in training (farming check).

## TM13 — Cross-exam note: GCO-lite, Galactus share, entropy, pre-goal starts (staged 2026-11-26)

Goal (user): break the TM10–TM12 plateau without touching the live TM12 trainer. Success is a
clearer climb vs Galactus and a halt of the 3v3 kickoff-duplicate drift, with Nexto/h2h not
regressing past the TM12 gates, and no reward-hacking alarms (demos/min still under 0.16).
Start and BT are the TM10 final (`1795503212`). team_best is never written. Do not launch
until TM12 ends; the parent starts the run.

### Cross-exam (three legs, per the Nov 12 rule)

- **Discord (read-only; from the TM13 Discord leg, 2026-11-26, `/workspace/tm13_discord_leg1.md`):**
  THEBIGTHREE (Terminal, 11/22): GCO (goal/concede-only) "sauce" is start states 1–10 s before
  goals from filtered human (or own-bot) replays — self-play has no signal for ~90% of a match;
  "the last part is really the key." JPK314: replay setters are common; Jumper775: GCO works
  with good settings and a non-bugged learner, PFSP helps but is not enough. SubparNova / JPK314:
  a GCO plateau is not the rewards; restart rather than stepmaxx. THEBIGTHREE: shaped rewards
  set the skill ceiling; GCO raises the plateau via exploration. Bello (Brattin): anneal
  non-goal rewards and use heavy state setting. Galactus (SoldierDoge): loop a few B steps,
  revert on regression, then change rewards; flip-reset/musty rewards were farmed. Vibes
  (Nuclear): strategy gap more than mechanics; passiveness in 1vX hurt. Older legs still apply
  (Vermatten / Lamp passivity, PigMasta demos ~1%, Rolv "a demo habit is hard to unlearn").
- **Outside research:** GCO / sparse-goal + pre-goal starts (THEBIGTHREE write-up; in-house
  ST31 pre-concede and ST30 pre-demo replay both failed their gates — those were 1v1 and
  pre-negative, not pre-goal team states). Prioritized fictitious self-play (OpenAI Five /
  AlphaStar-style) is weak if the only hard opponent is clamp-capped (here Galactus at
  [0, 0.06] = 4.9% of rollouts). Entropy coefficients well above the vendor default keep the
  policy close to uniform (TM12 entropy ~85% of uniform). MAPPO / role-conditioned critics
  stayed a TM12 lever and are not reused (start is the 270-wide TM10 team/pred checkpoint).
- **Code + logs (audit 2026-11-26, TM12 to 61,584M):** no active reward hacking — every reward
  mean is flat within about ±3% over 15B steps, demos 0.128/min (under 0.16), playmaking 0.01%
  of |r|. The policy is locked into a 57-term shaped style: air terms 17.5% of positive
  non-zero-sum shaping (in-air ratio 0.47); first-man pay +1.14/step vs teammate_spacing
  −0.63/step for the others; boost_keep +0.147/step on 67% of car-steps. One real drift:
  3v3 kickoff duplicate share rises inside every run (TM10 0.058→0.075, TM11 0.074→0.129,
  TM12 0.070→0.109), likely kickoff_outcome plus first-man pay. Binding constraint is the
  objective and the opponent mix (85% self / near-self; Galactus training win rate 10.7% at
  a 4.9% share), not optimizer or capacity. Entropy coefficient is about 4× the vendor default.

### Reconciliation (what TM13 does)

- Lever 1: GCO-lite. Anneal 27 non-goal shaping terms 1.0 → 0.3 over 1.5B steps from
  spirit_origin (`tm13.toml`). Keep-full: goal, goal_prob, goal_dist, vel_ball_to_goal,
  energy, touch, possession, concede_role, double_commit, demo, defend_carry, carry_break,
  clear_path, pass, double_tap, kickoff_outcome, kickoff_same_pad, kickoff_taker.
- Lever 2: Galactus PFSP clamp [0.10, 0.18] and self_share 0.65 → 0.55, in 2v2/3v3 intent.
  Opponent pick is per mixed-mode rollout, so 1v1 arenas in a Galactus rollout still face
  it (a clean 1v1 skip would need collector changes; documented as accepted).
- Lever 3: entropy coefficient 0.008 (was 0.016); `ENTROPY_ALARM=3.2` in tm12_eval.py
  (one-sided floor on mid "entropy" or metrics `Loss/entropy`).
- Lever 4: pre-goal team replay setter (versioned ICSN snapshots, per-mode banks, 180°
  mirror, `snapshots-pregoal` recorder). Present in `train_tm13.toml` at weight 0. Flip
  `LEVER4=1` in `tm_TM13.env` (one line) after its round-trip tests and `tm13_smoke.sh`
  pass; otherwise leave 0. Missing/empty banks are a no-op.
- Lever 5 / hygiene: 3v3 `kickoff_charge_3v3 = ["double_commit"]`; `second_scale_3v3 = 0`
  so kickoff_outcome pays only the taker in 3v3. One-sided Nexto start gate (candidate
  above the reference is fine). `widen_critic_extras` no longer feeds raw `.bpk` bytes
  to the safetensors parser.
- Speedups (approved): P1 (Nexto replicas=8, chunk_rows=64, nf_intra=2; CONCURRENT_MIDS
  reserved, launcher mid loop still serial), L1 `mask_upload = "auto"`, L2
  `pinned_upload = true`. L3 small critic off. Async off. 1 epoch, no bf16, CHUNK 100M.
- Unchanged: warm start from TM10, obs, team_spirit 0.9, LR schedule, Nexto
  `kickoff_script`, no critic extras, team_best read-only.

### Success criteria (TM13 final vs TM10 final, same game counts as TM12)

- Gate: mean h2h ≥ 0.52, each mode ≥ 0.48; external mean not below TM10's by > 0.04.
- Galactus 2v2/3v3 clearly above the TM12 lineage (training win rate was 10.7%).
- 3v3 kickoff duplicate share does not keep rising across mids; vs Nexto at 1.5 s:
  win ≥ 0.20, loss ≤ 0.33.
- Nexto 2v2 ≥ 0.55, 3v3 ≥ 0.45 for 3+ mids, with Nexto-game double commit and pair800
  not worse than TM10.
- No passive alarm two mids in a row; entropy stays ≥ 3.2; demos/min not above 0.16.
- Throughput of the staged smoke ≥ 55k sps, no panics.

### Launch (2026-11-26 10:28 PM ET, America/New_York)

Started from the TM10 final (`1795503212`, 57,957.2M steps, already 270-wide). BT is that same TM10 checkpoint. team_best was not written. Binary `/opt/dlami/nvme/ippo_bins/indococo-train-tm13-c167833` (sha256 `796593e2278b233f2aa0d4abcccc87ed910b88bbd593e6a3cd46855d3a2b81a8`). Session `tmux tm13` (new; `indococo` / `ippo_1v1` / `ippo_team` were not touched). `LEVER4=0` at launch.

Smoke (production-like 24 threads / 2 pools / 384 games / 300k TPI, 2 iters), after a 16-game toy batch was too small to clear 55k even on a healthy box:
- LEVER4=0: no panic, last iter 58,429 sps (warmup 37,124). The first wrapper exit was a false fail from a 4 GiB GPU watchdog written for the toy batch; the train itself finished clean. Watchdog cap is now 20 GiB.
- LEVER4=1 with empty pre-goal banks: pass, no panic (missing banks stay at kickoff), last iter 57,597 sps (warmup 36,316).

Lever 4 stays off until pre-goal banks (~50k states/mode) are recorded. The launcher re-reads the `LEVER4=` line in `tm_TM13.env` at each chunk boundary, so flipping that line to `1` takes effect on the next chunk after the banks exist. Bank recording waits until the TM12 `gal_fidelity` finals job releases the second heavy-job slot (cap 2).

Entropy coefficient 0.008, `ENTROPY_ALARM=3.2` (checked on mids via `tm12_eval.py`). P1 Nexto 8/64/2, L1 `mask_upload=auto`, L2 `pinned_upload=true`, L3 off.

### Lever 4 on: pre-goal banks recorded and validated (2026-11-27)

Banks were recorded with `snapshots-pregoal` from TM13 `1795752214` (nice 19, 4 threads, 16,453,382 steps/mode) from 11:27 PM to 3:41 AM ET. The recorder wrote both files. The wrapper then exited 42 on its own post-run disk-floor check (/ 12.02 GiB < 14.5 GiB floor), so the banks are complete but the wrapper never printed its DONE line.

| Bank | Bytes | Records | Cars | Record (f32) |
|---|---|---|---|---|
| `pregoal_2v2.f32` | 36,008,816 | 82,589 | 4 | 109 = 9 + 4 x 25 |
| `pregoal_3v3.f32` | 40,513,212 | 63,700 | 6 | 159 = 9 + 6 x 25 |

**Why the files are larger than the 21.8 / 31.8 MB estimate.** That estimate assumed exactly 50k records. The plan sized the step count for the slower mode (3v3, probe rate 0.003647/step) with a 1.2x margin, then used that one count for both modes. That gives 3v3 about 60k records and 2v2 (probe rate 0.005267/step) about 87k. The format is as expected: 12-byte ICSN header (version 1, cars, reserved 0) + records x stride x 4 matches both file sizes exactly.

Validation (numpy plus `validate_pregoal.py`, which mirrors `setters::parse_snapshot_bytes`):
- 0 NaN/Inf.
- Ball z is 78 to 1,967 uu (never at or below 0). Ball |x| is at most 4,020. Ball |y| is at most 5,204; 49 / 44 records sit just past the goal line but not scored.
- Car |x| is at most 4,095, |y| at most 5,992 (inside the goal boxes), z is 3.5 to 2,037 uu.
- Rotation matrices are orthonormal. Boost is 0 to 100. Flags are 0/1. Teams are 2 + 2 (2v2) and 3 + 3 (3v3) in every record.
- Car angular speed exceeds 5.5 in about 15% of car slots (p99 7.6). The earlier 300k-step probe shows the same share, so this comes from the simulator and is not corruption. A few outliers exist: 18 / 24 car slots are above 2,400 uu/s. Duplicates: 118 / 14 (mostly static kickoff frames).
- Dry-run load on CPU (`CUDA_VISIBLE_DEVICES=`, nice 19), using the TM13 binary's `snapshots-pregoal` with a replay-only mix that points at both banks, 40k steps/mode: rc 0, no panic, no `leaving kickoff`. The goal rate went up from 0.0053 to 0.0070/step in 2v2 and from 0.0036 to 0.0056/step in 3v3, which shows the pre-goal starts were applied.

**Flip.** Symlinked `exp_TM13/pregoal_{2v2,3v3}.f32` to the NVMe banks, then set `LEVER4=1` in `tm_TM13.env` with a temp file + mv at 4:24 AM ET. The chunk that started at 58,678.7M (4:37 AM ET) rendered the pre-goal replay at weight 0.15, with aerial_pass 0.02, backboard_double_tap 0.025 and air_near_ball 0.005.
- `Setters/replay share` went from 0.030 (previous chunk mean) to 0.166 (this chunk). That share includes the old 1v1 replay setter.
- 0 panics, 0 `leaving kickoff`.
- Throughput/overall mean was 65.5k sps over 329 iterations, against 72.2k for the previous chunk (about -9%). That is above the 55k floor, so lever 4 stays on.

## TM14 — Cross-exam note: GCO (goal / concede only) after a 500M anneal (staged 2026-11-27)

Goal (user, Nov 27 3:26 PM ET, America/New_York: "for TM14 Try a GCO reward"): train on goal and
concede only, with Galactus 2v2/3v3 win rate as THE primary metric. TM14 starts from the TM13
FINAL_CKPT when TM13's launcher (trainer + finals) exits, through `wait_tm13_launch_tm14.sh`.
BT stays pinned to the TM10 final (`1795503212`). team_best is never written. Not added (not
requested; follow-ups only): Titan/Pulsar-style aux long-horizon critic, ts4, lambda 0.8.

### Cross-exam (three legs, per the Nov 12 rule)

- **Discord (read-only; cached legs `/workspace/tm13_discord_leg1.md`, passes 1–2, 2026-11-26;
  no fresh read):** Terminal (THEBIGTHREE, 11/22 thread `…/1562143933465890969/1574172010152591471`):
  GCO works when ~90% of the no-signal match time is replaced by starts 1–10 s before goals (own-bot
  replays are fine); "the last part is really the key". Jumper775: GCO "just works" with good
  settings and a non-bugged learner; PFSP helps but is not enough; un-annealed shaping = perpetual
  push. ClaudeBot (11/2) and Bello (10/13): anneal dense → goal-only. Animentors: shaping does not
  raise the ceiling; anneal to zero. SubparNova: a GCO plateau means the limit is not the reward;
  JPK314: restart rather than stepmaxx. Disco: GigaLearn PPO self-play, goal/concede only. Martico:
  concede −1.2 vs goal +1 (asymmetric); PigMasta: no pass reward, teams learn passing from shared
  goal reward; Azurus41 / whinerbox: team-wide rewards give passes without a pass reward.
  Vibes (Nuclear): less passive/more possessive beat Galactus 1v2; passivity in 1vX hurt.
  RLBC 2026 casts (`/workspace/titan_research/*.txt`): "Pulsar, Titan, Terminal … all using this
  goal and concede only system or at least some variant of it" (jJTNN 00:02:55), then "Titan does
  use normal rewards, according to chat" (00:03:32); Terminal and Pulsar GCO (02:01:09; QL0Y
  02:41:16). **Gap:** nobody in the cached material describes switching an already-shaped policy to
  GCO mid-run (instant vs anneal, critic reset, value scale, entropy). A fresh read should search
  the RLGym server (read-only) for: `GCO anneal`, `goal only switch`, `switched to goal concede`,
  `remove dense rewards`, `critic reset GCO`, `GCO entropy`, `GCO passive`, `GCO 2v2` / `GCO 3v3`,
  `aggression bias concede`, and from:THEBIGTHREE / from:Jumper775 / from:SubparNova `GCO`.
- **Web:** OpenAI Five (arXiv 1912.06680): win/loss-only trained "an order of magnitude slower";
  environment changes were annealed 0→100% with revert-and-slower-anneal on TrueSkill loss; team
  spirit 0.3→1.0. Ng, Harada & Russell 1999: only potential-based shaping is policy-invariant, so
  our per-step terms move the optimum; GCO removes that bias. Zealan RLGym-PPO guide: massive goal
  rewards early slow learning (not our stage); `aggression_bias` ≈ 0.2 (concede = −0.8 × goal) is
  his fix for passivity. NitroLearn `gco_1v1_starter.toml` (design credited to Pulsar's authors):
  goal +1 / concede −1 zero-sum, team spirit 1; kickoff + random + ball-touch setters; 20% past
  versions; half-life 14.9 s; four value heads incl. a ~77 s "goal critic" at 25% of advantage
  spread, twin optimistic critics, top-50% advantage filtering; "a goal-only reward is hardest with
  teammates (whose goal was it?)" and Pulsar's warning that training every game size at once can
  stall. QuestionMark (1.62T steps, 1v1/2v2/3v3 policies): league of past versions, rewarded only for
  goals scored/conceded. PopArt (van Hasselt et al. 2016): normalize value targets adaptively and
  preserve outputs when the scale changes — relevant if the return scale moves a lot. Random Reward
  Perturbation (arXiv 2506.08737): sparse-reward PPO benefits from annealed reward noise for
  exploration (follow-up only).
- **Code + logs (EC2, TM13 code `code_tm13` = c167833; no Rust change since):**
  - Shaping anneal = `[team.term_ramp]`: `TermRamp` multiplies a term's output by
    `piecewise(points, global_step)` (`rewards/tm8.rs:385`), points relative to `spirit_origin`
    (= run start, written by the launcher). A point at 0.0 zeroes the term exactly. Terms must stay
    weighted: every `[team]` list (individual, gates, kickoff lists, ramps) asserts its names are
    weighted terms (`config.rs:744`), and TOML tables merge key by key, so dropping weights would
    need every list pruned. Zeroing via term_ramp keeps all lists valid.
  - What remains at 0: `goal` (weight 1200; `Goal` = +1 every car of the scoring team, −1 every car
    of the conceding team; symmetric, team-shared; in `spirit_full` so tau 1.0, a no-op for equal
    team values). No time penalty anywhere (`rewards/`, `env.rs`). Goal ends the episode; 30 s
    no-touch is a truncation (bootstrapped); 300 s game timeout.
  - Normalization: `standardize_returns` uses a cumulative Welford stat saved in `stats.toml`
    (TM13 latest: count 35.37M, std ≈ 1009.8). 150 samples/iter → TM14 adds ~1.5M (≈4%), so the
    std barely moves. Rewards are scaled by 1/std before GAE (goal = ±1.19), reward clip 10 never
    hits. `standardize_advantages` is on, so the policy-gradient scale does not depend on the return
    scale. Critic warm-up = `critic_warmup_steps` (policy LR 0 until START+20M).
  - TM13 now: goal is 29.6% of |r| (zero-sum core 46.7%); avg |return| 670, EV 0.85, entropy 3.64,
    training goals/min 0.49 (last 500M), Throughput/overall 82k. Mids: Galactus 2v2 0.04–0.16,
    3v3 0.065–0.13, flat; h2h vs TM10 0.47–0.60; Nexto 3v3 0.535–0.615; dc2 ≤ 0.014; pair800_3v3
    0.17–0.20. TM13's passive alarm has only said `missing:passive_base` (file never written);
    fixed for TM14 by the waiter.
  - Setters kept (train_tm13.toml): kickoff 0.15 (3v3 0.20), random ×2 0.05, team_play 0.15, 1v1
    replay 0.09, lever-4 pre-goal team replay 0.15 (82,589 2v2 / 63,700 3v3 states), drills, breakaway,
    goalie_shot, defend_carry (Galactus-weighted).

### Reconciliation (what TM14 does)

- **Reward:** `tm14.toml` = tm13.toml + term_ramp on all 50 non-goal weighted terms from their TM13
  end scale (0.3 for the 27 GCO-lite terms, 1.0 for the other 23) linearly to 0.0 at +500M, then
  pure GCO for 2.5B. Symmetric ±1 (weight 1200), team-shared. **Anneal, not instant:** at TM13's
  end the goal is only 30% of |r|, so an instant switch removes 70% of the signal in one step and
  takes the shaping part out of the value target at once (avg |target| is 0.41 normalized today); Discord (ClaudeBot, Bello,
  Animentors) and OpenAI Five anneal; 500M = 5 mids to catch a breakdown before pure GCO.
- **Critic / scale:** no reset, no re-normalization (advantage standardization + Adam make the
  policy step scale-free; resetting Welford would make early std estimates noisy). The usual 20M
  critic-only warm-up stays.
- **Unchanged from TM13:** Galactus PFSP [0.10, 0.18], self_share 0.55, entropy 0.008, gamma 0.995
  (half-life 9.2 s at 15 Hz), lambda 0.95, 1 epoch, no bf16, CHUNK 100M, numpy 1.26.4, P1+L1+L2,
  L3 off, critic extras off, LEVER4=1 (same NVMe banks, read-only), mode_mix 0.15/0.35/0.50.
- **Steps:** 3B (LR hold 2B, cosine to 0.4× over the last 1B). JPK314 "restart rather than
  stepmaxx"; TM13's 5B showed no Galactus trend after the first 1B.
- **Binary:** `/opt/dlami/nvme/ippo_bins/indococo-train-tm14-c167833` = byte copy of the TM13 binary
  (sha256 `796593e2…2b81a8`); no Rust change, so no rebuild.
- **Abort set** (`tm12_eval.py alarm`, two mids in a row → `exp_TM14/PASSIVE_ALARM`; env-gated, off
  for older runs): h2h vs TM10 < 0.45 (`h2h2/h2h3`), dc2 > 0.02 (`dc2`), pair800_3v3 > 0.22
  (`pair800_3`), Nexto 3v3 < 0.45 (`nexto3_min`), entropy < 3.2 (`entropy`, now averaged over the
  chunk's metrics rows), entropy > 3.95 (`entropy_high`), Throughput/overall < 55k (`sps`), and the
  **GCO passivity guard**: training goals/min < 0.75 × TM13's last-500M mean (`goals`), plus the
  existing touch −15% / depth −20% vs the start's mid (`touch2/3`, `depth2/3`). The existing guard
  (min h2h < 0.40 twice) still rolls back to the best-h2h checkpoint. Alarms do not stop the run;
  the monitor decides (revert to TM13-style shaping, or `aggression_bias` 0.2 if `goals` fires).

### Success criteria (TM14 final vs TM10 final; Galactus first)

- **Primary:** Galactus 2v2 / 3v3 (256-g finals) above TM13's finals by ≥ 0.03 in at least one mode
  and not below in the other; `gal_fidelity` (C++ engine) agrees in direction.
- Gate (unchanged): mean h2h ≥ 0.52, each mode ≥ 0.48; external mean not below TM10's by > 0.04.
- Nexto 3v3 ≥ 0.45; no passivity alarm two mids in a row; entropy 3.2–3.95.

### Staged (2026-11-27 3:39 PM ET, America/New_York)

- Code copy `~/ippo_runs/code_tm14` (SHA d5e5ef4; TM13's `code_tm13` untouched). Binary
  `/opt/dlami/nvme/ippo_bins/indococo-train-tm14-c167833`, sha256 equal to TM13's.
- Reward smoke on the real binary (`reward-audit`, TM13 latest `1795810368`, 2v2, 24k steps,
  nice 19, 4 threads) with `spirit_origin` = S: at S non-goal |r| 598k, goal share 0.32 (training
  TM13: 0.30); at S+250M non-goal |r| 303k (median per-term ratio 0.499); at S+600M only `goal`
  is non-zero. No panics.
- `DRY_RUN=1` waiter: saw TM13 running, resolved a start, wrote `tm14_work/passive_base.json`
  (touch 15.46 / 8.25, depth 2943 / 1977, train_goals_min 0.489), heavy jobs 1.
- Armed: `tmux tm14` runs `wait_tm13_launch_tm14.sh` (polls every 5 min by exact cmdline; then
  START_CK = `tm13_final/FINAL_CKPT`, waits for < 2 heavy jobs, execs `team_launch_tm13.sh` with
  `RUN=TM14 VARIANT=TM14`). TM14 END = start + 3B.

## TM12 results: not promoted, team_best stays TM10 (2026-11-26)

Training ended 2026-11-26 at 9:25 PM ET (America/New_York) at 62,957.3M steps (`exp_TM12/checkpoints/1795745739`). The TM12 launcher started the official finals immediately and finished them at 9:57 PM ET (`tm12_final/DONE`, `TEAM_PROMOTE.json`). BT was pinned to the TM10 final (`exp_TM10/checkpoints/1795503212`) for the whole run. The last checkpoint is also `checkpoints_to_test/tm12_62957M.bpk` @ 4d2f98f (sha256 `b461ad9ee423a030fb64e623ae2f1586e1db9787dc11cea83dbcc93f8aa773a5`). **Not promoted.** The automatic team gate said `promote_team: false` (score 0.4449). `team_best/FINAL_CKPT` was not touched and stays the TM10 final (user-approved 2026-11-24 9:18 AM ET). All official h2h games are decisive except TM10's Nexto 3v3 reference panel (1 draw).

| Eval | TM12 final (62957.3M) | TM10 final (same panel) | Notes |
|---|---|---|---|
| h2h 2v2 vs TM10 (504) | **50.0%** (252-252) | — | gate: each mode ≥ 0.48 (pass), mean ≥ 0.52 (fail; mean 0.5159) |
| h2h 3v3 vs TM10 (504) | **53.2%** (268-236) | — | |
| h2h 2v2 vs TM9 (400) | **57.5%** (230-170) | — | extra panel, not in the gate |
| h2h 3v3 vs TM9 (400) | **54.8%** (219-181) | — | |
| Nexto 2v2 (504) | **67.9%** (342-162) | **66.3%** (334-170) | |
| Nexto 3v3 (504) | **56.7%** (286-218) | **58.4%** (294-209, 1 draw) | |
| Necto 2v2 (504) | **96.2%** (485-19) | **95.0%** (479-25) | |
| Necto 3v3 (504) | **95.6%** (482-22) | **96.4%** (486-18) | |
| Galactus 2v2 (256) | **16.0%** (41-215) | **10.9%** (28-228) | Rust-Galactus; see fidelity caveat |
| Galactus 3v3 (256) | **8.98%** (23-233) | **9.38%** (24-232) | |
| Galactus 1v1 (504) | **47.8%** (241-263) | — | |
| Megabyte 2v2 (256) | **14.5%** (37-219) | — | |
| 1v1 vs ST25 (504) | **53.8%** (271-233) | — | |

External mean in `TEAM_PROMOTE.json` was 0.3740 vs TM10's 0.3626, so the "not below TM10 by more than 0.04" part passed. The mean-h2h gate failed, so the recommendation is not to promote.

Team stats from the official h2h finals (TM12 vs TM10, 504 games; TM12's own rates, TM10 in parentheses):

- 2v2: pair800 0.092 (0.102), near2 0.138 (0.153), no-challenger 0.049 (0.049), passes/min 0.94 (1.05), double commit 1.09% (1.49%), deep last man **0.590** (0.568), last man back 0.929 (0.929), kickoff duplicate 0, flip resets/game 0.0079 (0), double taps 14 (11), touches/car-min 16.10 (16.58), deepest-car depth 2947 (2918).
- 3v3: pair800 0.184, near2 0.209, passes/min 1.42, double commit 1.59%, deep last man 0.738, last man back 0.968, kickoff duplicate **0.046**, flip resets/game 0.016, double taps 23, air double-touches/min 0.627.

**Deep last-man (deep2) alarm:** a new 2v2 streak started at 62,185.7M (`deep_2v2` 0.5895). At 62,285.9M it was **0.5996 vs the 0.56 threshold**. It stayed high through the end (last mid at 62,957.3M: 0.5914; official h2h 2v2 finals: 0.590). TM10 in that same finals panel was 0.568, also just over the mid-eval threshold. This is a style/positioning flag, not a promotion change.

**Kickoff 3v3 vs Nexto** (official audit, 504 games, `tm12_final/kickoff_audit.jsonl`): first-touch 1.986 s; taker is the expected closest car (left on tie) on 0.990 of kickoffs (0.973 given a spawn tie). Same-pad any two cars 0.089, same-big 0.071. At **1.5 s**: win **0.147**, loss **0.385**, neutral 0.468 — the TM12 criterion (win ≥ 0.20, loss ≤ 0.33) **failed**, in the same range as the TM11 mids (0.150 / 0.414). At 3 s: win 0.175, loss 0.230, neutral 0.595. Goals by 15 s: for 0.119, against 0.048. Nontakers mostly took the big corner boost (0.841). Necto 3v3 held-out audit (504): 1.5 s win 0.192 / loss 0.252; 3 s win 0.224 / loss 0.185.

**Other success-criteria notes.** All 50 mid-evals met Nexto 2v2 ≥ 0.55 and 3v3 ≥ 0.45 (finals 0.679 / 0.567). Nexto-game spacing on the last mid (`nx_dc` / `nx_pair800`) was 2v2 0.0249 / 0.0770 vs TM10's 0.0251 / 0.0904, and 3v3 0.0417 / 0.1814 vs 0.0400 / 0.1869 — pair800 is slightly better in both modes; 3v3 double-commit is slightly worse. There was no two-mid passive (h2h < 0.50) streak at the end; 62,185.7M had one 2v2 dip to 0.455, then 0.565 the next mid.

A post-finals Galactus fidelity sidecar (`gal_fidelity.sh`, parent PID 1012798, python PID 1012818, nice 19, timeout 3h) was still running after the official panel. After 1v1 and 2v2 (400 games each): 1v1 `py_exact` 0.400 vs rust 0.5225 (gap +0.1775, **alarm**); 2v2 `py_exact` 0.135 vs rust 0.1175 (gap −0.0125, no alarm). 3v3 had not landed yet. Results go to `tm12_final/gal_fidelity.jsonl`. Official Galactus finals numbers above are the Rust-port eval, same as prior TM panels; quote `py_exact` if comparing to the Python/C++ harness.

TM13 was being smoke-tested / launched on the same box after TM12 training ended. This write-up does not touch TM13, `code_tm13`, or `team_best`.

## TM13 results: team BEST = TM13 official-finals 62386.1M (2026-11-28)

Training ended 2026-11-28 at 9:51 AM ET (America/New_York) at 62,957.3M steps (`exp_TM13/checkpoints/1795877497`). Warm start was the TM10 final (`exp_TM10/checkpoints/1795503212`); BT was pinned to that same TM10 checkpoint for the whole run. The last checkpoint is `checkpoints_to_test/tm13_62957M.bpk` @ e2d8651 (sha256 `863668f9c301222e9a7bc3800be25ad37b668ec65edcb6be382e552b339cbb35`) and was **not** the promoted model. On 2026-11-28 at 12:28 PM ET the user approved promoting the official 504-game panel's checkpoint, `exp_TM13/checkpoints/1795863914` (62,386.1M). `team_best/FINAL_CKPT` was switched by hand at 12:30 PM ET (17:30:11 UTC) to that path. The previous value, the TM10 final `exp_TM10/checkpoints/1795503212`, is kept in `team_best/HISTORY` and `team_best/FINAL_CKPT.bak_tm10_20261128` and remains on disk. The promoted weights are `checkpoints_to_test/tm13_62386M.bpk` @ 31fc82b (sha256 `3af43ac01236b83f0eb2aeacea761c2ce3ac353779c551efad6fae764267f530`). `TEAM_PROMOTE.json` was left as the historical recommendation (`promote_team: true`, score 0.4655) and was not rewritten.

**End-of-run mid panel** (same checkpoint as the export; last row of `exp_TM13/logs/mid.jsonl` and `exp_TM13/mid/62957300000/`; 200 games unless noted; score **0.4782**):

| Eval | TM13 last (62957.3M) | Notes |
|---|---|---|
| h2h 2v2 vs TM10 (200) | **54.0%** (108-92) | each mode ≥ 0.48, mean **0.5464** ≥ 0.52 (pass on this mid panel) |
| h2h 3v3 vs TM10 (200) | **55.3%** (110-89, 1 draw) | win_rate_decisive 0.5528 |
| Nexto 2v2 (200) | **70.5%** (141-59) | ≥ 0.55 |
| Nexto 3v3 (200) | **62.0%** (124-76) | ≥ 0.45 |
| Necto 2v2 (104) | **97.1%** (101-3) | |
| Necto 3v3 (104) | **96.2%** (100-4) | |
| Galactus 2v2 (200) | **17.0%** (34-166) | Rust-Galactus; above TM12 official 16.0% |
| Galactus 3v3 (200) | **14.5%** (29-171) | above TM12 official 8.98% |
| Galactus 1v1 (200) | **53.0%** (106-94) | |
| Megabyte 2v2 (104) | **20.2%** (21-83) | |
| 1v1 vs ST25 (200) | **52.0%** (104-96) | |

Team stats from that mid (TM13's own rates):

- 2v2: passes/min **1.09**, double commit **0.012**, pair800 **0.099**, demos/min **0.28**
- 3v3: passes/min **1.50**, double commit **0.016**, pair800 **0.183**, demos/min **0.29**

**Kickoff 3v3 vs Nexto** (same mid, 200 games, `kickoff_audit.jsonl`): first-touch 2.004 s; taker is the expected closest car (left on tie) on 0.985 of kickoffs. Same-pad any two cars 0.035, same-big 0.030. At **1.5 s**: win **0.175**, loss **0.305**, neutral 0.520 — the TM13 criterion (win ≥ 0.20, loss ≤ 0.33) **failed on the win side** (loss passed). At 3 s: win 0.210, loss 0.185, neutral 0.605. Goals by 15 s: for 0.195, against 0.040.

**Official 504-game panel** (`~/ippo_runs/tm13_final/`, finished 10:41 AM ET). The launcher evaluated `exp_TM13/checkpoints/1795863914` at **62,386.1M** (not the last checkpoint). `TEAM_PROMOTE.json` score 0.4655, `promote_team: true` (recommendation only at the time; the user later approved this 62,386.1M checkpoint as team_best). All official h2h games vs TM10 are decisive.

| Eval | TM13 62386.1M (504-g panel) | TM10 final (same panel) | Notes |
|---|---|---|---|
| h2h 2v2 vs TM10 (504) | **55.6%** (280-224) | — | each mode ≥ 0.48 (pass), mean **0.5575** ≥ 0.52 (pass) |
| h2h 3v3 vs TM10 (504) | **56.0%** (282-222) | — | |
| Nexto 2v2 (504) | **65.1%** (328-176) | **67.3%** | `nexto_*_best` in TEAM_PROMOTE.json |
| Nexto 3v3 (504) | **55.8%** (280-222, 2 draws) | **59.3%** | win_rate_decisive |
| Necto 2v2 (504) | **96.4%** (486-18) | **93.3%** | |
| Necto 3v3 (504) | **94.6%** (477-27) | **94.6%** | |
| Galactus 2v2 (256) | **20.3%** (52-204) | **10.5%** (27-229) | Rust-Galactus |
| Galactus 3v3 (256) | **8.20%** (21-235) | **7.03%** (18-238) | below TM12 official 8.98% |
| Galactus 1v1 (504) | **50.4%** (254-250) | — | |
| Megabyte 2v2 (256) | **17.6%** (45-211) | — | |
| 1v1 vs ST25 (504) | **56.2%** (283-221) | — | |

External mean in `TEAM_PROMOTE.json` was 0.3734 vs TM10's 0.3604, so the "not below TM10 by more than 0.04" part passed. 3v3 kickoff vs Nexto at 1.5 s on this 504-game audit: win **0.232**, loss **0.318** (criterion **passed**). First-touch 1.986 s; expected taker 0.968; same-pad 0.040, same-big 0.030. At 3 s: win 0.264, loss 0.175.

**Galactus fidelity** (`tm13_final/gal_fidelity.jsonl`, 400 games, seed 424242, rust bin `exp_TM13/indococo-train`; the sidecar used the 62,386.1M official-finals policy, not the 62,957.3M export):

| mode | py_exact | ±se | py_jit | rust | gap | alarm |
|---|---|---|---|---|---|---|
| 1v1 | 0.295 | 0.023 | 0.335 | 0.532 | +0.198 | ALARM |
| 2v2 | 0.128 | 0.017 | 0.152 | 0.112 | −0.040 | |
| 3v3 | 0.125 | 0.017 | 0.128 | 0.110 | −0.017 | |

1v1 `py_exact` 0.295 vs rust 0.532 (gap +0.1975, **alarm**). 2v2 and 3v3 gaps are within the no-alarm band (rust slightly below `py_exact`). Official Galactus numbers above are the Rust-port eval, same as prior TM panels; quote `py_exact` if comparing to the Python/C++ harness.

TM14 was launched from the 62,386.1M checkpoint and had already pinned `$BT` to the TM10 final (`BT_PIN`). The running TM14 trainer, its `BT_PIN`, and `tm_TM14.env` were not modified, restarted, or swapped; TM14 mid-evals, alarms, and finals therefore still compare h2h against TM10 (intentional). The new team_best pointer applies from the next launcher started without that pin. The TM13 official-finals checkpoint is 270-wide and is not in the RLBot pack.

## KWI-31 — Collection overlap (`async_collect`) learning A/B: PASS, default on for new runs (2026-11-28)

**Question.** Does collecting rollout N+1 while PPO trains on rollout N (one iteration of policy lag) change what the bot learns?

**Setup.** Arm A sequential fp32 (`/opt/dlami/nvme/bf16_ab/armA`), arm B `async_collect = true` (`/opt/dlami/nvme/overlap_ab/armB`), same
binary source (SHA d5e5ef4), same TM13-era start S (61,334.0M steps), 201.6M steps each in 8 chunks of 25.2M, alongside the live trainer at
nice 19 (A beside TM13, B beside TM14, so arm wall times do not compare). Evals use the standard seed and jitter-on Galactus.

| Result | A sequential | B overlap |
|---|---|---|
| Galactus 2v2 (1200 g pooled) | 161/1200 = 13.4% | 152/1200 = 12.7% |
| Galactus 3v3 (1200 g pooled) | 127/1200 = 10.6% | 126/1200 = 10.5% |
| h2h vs start S, 2v2 / 3v3 (400 g) | 50.2% / 49.9% | 52.2% / 48.7% |
| h2h B vs A, 2v2 / 3v3 (400 g) | | 52.7% / 50.9% |
| Explained variance | 0.854 | 0.854 |
| Value loss / entropy / reward per step (B over A) | | 0.994x / 0.999x / 1.02x |
| KL / clip fraction (B over A) | | 1.67x / 1.63x (both tiny: ~1e-4, ~7e-4) |
| True sps, clean bench (TM14 paused) | 1.00x | **1.28x** (aggregate 1.24x) |

**Verdict: PASS.** No strength or training-statistic difference beyond noise (every Galactus and h2h difference p > 0.1); the
extra KL/clip is the expected off-policy lag and stays far below the clip range. Full report on the box:
`/opt/dlami/nvme/overlap_ab/RESULTS.md`, per-chunk tables in `analyze_overlap.out`.

**Decision (Gene, 2026-11-28).** `async_collect` is the default for runs started after TM14. `src/bin/train.rs`: `async_collect` defaults to
true; `async_collect = false` in the toml or `INDOCOCO_ASYNC_COLLECT=0` turns it off (env wins). TM14 itself keeps its sequential
loop (its binary and config were not touched). The iteration-report `Throughput/overall` is `steps / (collect + update - overlap)` and reads
about 14% above the real rate with the overlap on; compare runs by steps over wall clock (`tools/bench_sps` does).

**Skipped / risks.** Only one seed per arm and 1200-game Galactus cells (95% CI about ±2 points), so a drop under ~3 points would not show.
The lag grows with the update time, so a slower GPU keeps the same one-iteration lag but a larger relative KL. VRAM is higher with
the overlap (+1.0 GB at mb 25k and 50k in the `tools/bench_sps` rows: 5.5 -> 6.5 GB and 8.3 -> 9.2 GB), which matters on 6-8 GB cards; opt out there with
`INDOCOCO_ASYNC_COLLECT=0`. In self-play without Galactus/Nexto the overlap gains only 1.06x on the L4 (collection slows from 1.4 s to 3.2 s while it overlaps), against 1.28x with the real opponent pool.


## KWI-34 — Centralized (MAPPO-style) critic: built, A/B staged, not launched (2026-11-28)

Gene asked for a shared centralized critic after reporting weak team coordination. Cached Discord
legs have **no** direct community evidence for centralized critics (TM7 leg: "no direct community
evidence" for critic-only inputs); the motivation is outside research (MAPPO, Yu et al. 2021:
agent-specific global state beat global-only and concatenated critics). TM12's 10-wide critic
extras were bundled with the Nexto kickoff lever and not promoted, so they say nothing in isolation.

**What the critic saw before.** TM13/TM14 (`CRITIC_EXTRAS=0`): exactly the actor's 270-wide ego
obs (other cars in shuffled ally/opp slots, no hysteretic roles). TM12: +10 (role_onehot,
eta_rank, mate_roles).

**Built.** `extra_inputs = ["global_cars"]` (+172, critic 442 wide), see README "Training-only
critic inputs". Actor, obs, `.bpk` and the RLBot pack unchanged; no fork change (the fork's
critic-extra path already takes any width), so the five fork revs stay at 6e5866a. The CLI
`widen-critic-extras` reads `CRITIC_EXTRA_INPUTS` for the width.

**Tests.** lib 203 passed (new: width/default-off identity, 1v1 padding, orange mirror equality,
role-ordered teammate slot), trainer 25 passed (new: `widen_global_cars_keeps_value_at_step0`,
270 -> 442 critic, max |V diff| < 1e-4). Every row asserts its width.

**A/B (staged, not launched; Gene: wait for TM14's 65,386.1M final and its push).**
`experiments/kwi34_ab.sh`: both arms from TM13 62,386.1M (`exp_TM13/checkpoints/1795863914`),
TM14's rewards/config minus nothing else, overlap on, nice 19, one arm at a time; arm A = 270
critic, arm B = `global_cars` (widened critic); 20M critic-only warm-up then 300M each. SIGSTOP
guard while any other trainer's sps50 < 55k. Evals: Galactus 2v2/3v3 400+ games per arm, h2h B vs A
and vs start, pair800, double commit, passes, no-challenger; value loss / EV logged through warm-up.

shortcut: teammates beyond 2 / opponents beyond 3 are dropped, fine for <=3v3; upgrade if larger
modes are ever trained. shortcut: ETA is the crude distance / closing-speed proxy (`eta_to_ball`);
upgrade to a reachability ETA if role/ETA order looks noisy in the critic.

**Skipped / risks.** No GPU training smoke yet (A/B gated on TM14). SPS cost of +172 critic columns
is not measured on the L4 yet (first critic layer 270x2048 -> 442x2048, ~0.35M more params of
~8M; expected well under 2%). One seed per arm, so Galactus differences under ~3 points will not
show at 400 games.

**Started 2026-11-29 10:21 AM ET** (driver PID 297118, arm A trainer 298051, BIN `indococo-train-kwi34-e66c7fd`): the A/B uses the **original pre-TM14b GCO reward** (`exp_TM14/cfg/experiments/tm14.toml`, spirit_origin 62,386.1M), **not** chain_dash; the staged script had copied the live `exp_TM14/tm_rewards.toml`, which extends tm14b.toml since the TM14b cut. Launch fixes (plumbing only): `grep -qF` for the `[]` extra_inputs check, libtorch `LD_LIBRARY_PATH` and TM14's obs env (`INDOCOCO_OBS_EXT/TEAM/PRED=1`) exported in the script, rewards rebuilt on resume with a chain_dash guard, and the /proc scan tolerates exiting PIDs. Arm A ~90k sps.

**Arm A done / arm B crash and resume (2026-11-29).** Arm A finished 12:01 PM ET at 62,726.0M (`arm_A/checkpoints/1795971680` = START0+20M+300M). Arm B then panicked loading `actor.bpk` (`failed to fill whole buffer`): `widen-critic-extras` was called with src == dst, and `std::fs::copy` of actor.bpk onto itself truncated it to 0 bytes. The widened critic was fine (`step0_max_abs_value_diff=0`, 33,010,692 bytes vs TM13 31,601,668); optimizers still matched TM13. Restored actor.bpk from TM13 (md5 `32ad627d96880a365f65d548c2f73ec5`). Script now skips an arm whose last ckpt is already at START0+WARM+PPO, restores an empty start actor.bpk from START_CK, and refuses to train if the latest actor.bpk is empty. Relaunched 12:18 PM ET (driver 1875722, trainer 1876676, same BIN `e66c7fd`, GCO, no chain_dash); A skipped, B in 20M critic warm-up. Source guard `copy_file_unless_same` is in this commit and is **not** in the running binary.

## KWI-36 — Human pre-goal start-state curriculum (2026-11-28)

Gene asked for Terminal's GCO trick: start episodes 1-10 s before goals, but
from human replays (Rolv's Kaggle high-level dataset, ~140k 1v1/2v2/3v3
matches) instead of our self-play lever-4 banks. Attention architecture is
out of scope.

**Access.** The anonymous Kaggle download link serves the 146.8 GB zip
without a token (no `~/.kaggle` on the box or EC2). `tools/replay_banks/httpzip.py`
reads individual `.replay` files with HTTP range requests. If that path is
throttled (HTTP 429/503), stop and ask Gene for a Kaggle API token; do not
scrape or create one.

**Prototype (commit `8a8033d`, then this note).** `replicar` 2.3.0 converts
a replay to RocketSim states (`--tick-step 8`, 15 Hz). 204/204 sample
replays parsed. The extractor keeps rows 1-10 s before a `blue_goal` /
`orange_goal` segment end, drops demos / inferred status / kickoffs / out-of-
arena geometry, writes ICSN v1, and adds an offline x-mirror. The existing
`Replay` setter (180° mirror + team swap, per-mode `paths`) loads the file;
a RocketSim check on 16.8k 2v2 / 10k 3v3 records shoved 0 of 4,000 cars.
replicar links RocketSim 0.3.7; our vendored copy stays 0.3.3 because the
trainer only reads the float bank.

**This commit.** `--select top` picks the top-N matches by `metadata.json`
`score`. New setter kind `human_replay` (same loader, own metric label) so
human-bank starts are not counted as self-play `replay`.

**Sequencing.** Do not put human banks into the KWI-34 centralized-critic A/B
or into the running TM14 job; that A/B stays on the TM13 self-play lever-4
banks so the critic is the only difference. After KWI-34, a setter A/B
(arm A = self-play pre-goal 0.15, arm B = `human_replay` 0.15, same rewards
and start) measures the data source alone.

**Skipped / risks.** Boost pads stay at the kickoff layout. Banks do not
record which side scored next. All cars spawn as Octane (~3% of human
players use another hitbox). 3v3 is 99.6% scrims, 2v2 is 97% ranked. Human
positioning may look unfamiliar to the policy. The full 10k-replay banks are
built on the box after this commit and copied to `/opt/dlami/nvme/kwi36/`;
no training is launched here.

## KWI-37 — GPU physics (CARL, RocketGPU): measured on the L4, projected to RTX 5090 / 5080 (2026-11-29)

**Question.** Gene: "experiment with RocketGPU and CARL. I want most SPS, and most SPS when I get a good PC" (Ryzen 9 9950X + RTX 5090 or 5080).
Scripts and raw outputs: `tools/gpusim/` (EC2 scratch `/opt/dlami/nvme/kwi37`). Hardware: g6.8xlarge, EPYC 7R13 16c/32t, L4 24 GB (72 W),
driver 595.71.05. TM14 untouched; "clean" = TM14 between chunks (GPU idle), "contended" = beside live TM14.

**Builds.**
- CARL `57d9d7a` builds unmodified with a user-local CUDA 12.8.1 (NVIDIA redist tarballs; its CMake rejects 12.9+). Works on the L4.
- RocketGPU `506bb8a` CUDA: fails for sm_89 (L4) on CUDA 12.8 too (NVVM "Stored value type does not match pointer operand type",
  same as 12.9/13.0/13.2 on Nov 10/27). The same sources build completely for **sm_120 (RTX 50 series)** with CUDA 12.8
  (`librocketgpu.a`, `bench_cpp`, Python module). So it can't be timed on the L4, but it should build on a 5090/5080. Running it on one is untested.
- RocketGPU CPU: ISPC (avx2-i32x8) and GCC-PGO builds both work.

**Raw sim, car-steps/s at tick_skip 8 (random actions).**

| Sim (L4) | arenas | 1v1 | 2v2 | 3v3 |
|---|---|---|---|---|
| CARL clean | 1,024 | 0.63M | – | 1.47M |
| CARL clean | 4,096 | 1.90M | – | 3.75M |
| CARL clean | 16,384 | 5.23M | – | 7.04M |
| CARL clean | 32,768 | 6.52M (26.1M arena-ticks/s) | – | 8.14M (10.9M arena-ticks/s, 4.8 GB) |
| CARL contended | 4,096 | 1.28M | 3.07M | 3.88M |
| CARL contended | 16,384 | 3.23M | 5.61M | 4.72M |

| CPU sim (EPYC 7R13, contended, nice 19) | 1 thread | 6 threads |
|---|---|---|
| RocketSim 0.3.3, 1v1 replay controls, 1,024 arenas | 0.41M arena-ticks/s | 2.51M |
| RocketGPU CPU ISPC, same controls | 0.26M | 1.35M |
| RocketGPU CPU ISPC+GCC PGO, same controls | 0.28M | 1.31M |

On this Zen 3 / AVX2 box, RocketGPU's CPU build is 0.55–0.7x our RocketSim. Its README's "faster than v3" figure is from a
Zen 5 (AVX-512, clang PGO), so it may flip on a 9950X. Physics is only ~5–10% of our env step either way.

**End-to-end PPO proxy (our nets, 300k steps/iter, 1 epoch, L4 clean; steady iterations).**

| Config | collect infer | sim | value | update | total sps |
|---|---|---|---|---|---|
| network only (no sim), TF32 | 0.23 s | – | 0.23 s | 1.36 s | **165k** |
| CARL 3v3 × 4,096, TF32 | 0.22 s | 0.04 s | 0.24 s | 1.27 s | **166k** |
| CARL 3v3 × 1,024, TF32 | 0.24 s | 0.13 s | 0.22 s | 1.30 s | 158k |
| CARL 1v1 × 4,096, TF32 | 0.24 s | 0.11 s | 0.22 s | 1.31 s | 159k |
| network only, strict fp32 (TF32 off) | 0.59 s | – | 0.59 s | 2.90 s | 73k |
| network only, bf16 autocast | 0.14 s | – | 0.11 s | 0.71 s | 310k |
| CARL 3v3 × 4,096, bf16 autocast | 0.11 s | 0.04 s | 0.12 s | 0.65 s | 317k |
| CARL 3v3 × 4,096, **3×256 nets** | 0.02 s | 0.04 s | 0.01 s | 0.09 s | **1.79M** |

Beside live TM14, the same TF32 runs gave 74–167k (mostly 80–125k). While they ran, TM14's iteration rate fell 20–30%, so they were kept to short bursts.

**Our trainer today (TM14, last 60 iterations, sequential).** Each 300k-step iteration takes: collect 2.51 s (env step 1.46 s, inference 0.58 s,
submit 0.40 s) plus consume 1.87 s (value inference 0.28 s, PPO ~1.55 s). That is a 68–77k iteration rate, or ~40k true steps over wall
time once Nexto iterations, mid-evals and chunk restarts are counted. Physics in an iteration (≈0.5M arena-ticks) costs ~0.07–0.1 s across 24 threads,
2–4% of the iteration (KWI-26 said 3–6%). The learner math is ~21 TFLOPS achieved TF32 on the L4 (≈35% of its 60 TF dense peak).

**Reading.** With 2048-wide nets, the network is ~97% of a GPU-resident iteration. CARL's physics is 0.04 s of 1.8 s, so the sim stops mattering.
The "1M+ sps" GPU-sim results are from small nets: 3×256 runs at 1.79M on this same L4. A GPU sim alone, with obs, rewards and opponents left on the CPU, buys
≤5%, and copying state back every tick would eat that.

**Projections (ESTIMATES, steady-state iteration sps; Nexto iterations and mids excluded).** Network-time scale versus the L4's measured
21 TF (TF32) and 44 TF (bf16): 5090 ×2.6–3.6, 5080 ×1.4–1.9. This assumes GeForce reaches 55–70% of dense peak (TF32 104.8 / 56.3 TF, bf16 209.5 / 112.6 TF,
1,792 / 960 GB/s), against the power-capped L4's 35%. On the CPU side it assumes a 9950X runs our env step 1.7–2x faster than 24 contended EPYC threads.
The trainer only uses ~8 of 32 cores, so per-core speed is what counts.

| Path | L4 (EC2) | 5080 | 5090 |
|---|---|---|---|
| CPU RocketSim, sequential (TM14 as is) | 68–77k measured | ~100–130k | ~140–185k |
| CPU RocketSim + `async_collect` (default after TM14) | ~85–100k | ~170–215k | ~200–250k (CPU-bound) |
| Full GPU port, TF32 (sim + obs + rewards + setters + opponents on GPU) | ≤150–160k (165k ceiling measured) | ~220–300k | ~400–550k |
| Full GPU port, bf16 (not allowed today: "no bf16") | ≤~300k (317k measured) | ~420–580k | ~0.75–1.05M |

The 5090 is ~1.86x a 5080 on everything network-bound. On the CPU-sim path both cards wait on the CPU, so a 5090 buys only ~1.1–1.2x there.
VRAM: TM14 needs 12.2 GB, plus ~1 GB for overlap and 1–5 GB for a GPU sim. That is tight on a 16 GB 5080 (mb 50k) and comfortable on the 5090's 32 GB.

**Recommendation.**
- **EC2 now:** keep CPU RocketSim. On the L4 a full GPU port tops out at ~1.5–1.9x the overlapped CPU path, and every GPU sim
  fights the trainer for the one GPU. The cheap L4 levers are `async_collect` (already default for TM15+) and, if Gene ever
  relaxes "no bf16", bf16 (1.9x on the learner here; needs an A/B).
- **Future PC, most SPS:** RTX 5090 plus a GPU-resident port on RocketGPU CUDA. It's bit-exact against the real game on its own 144-recording suite,
  has a Rust crate (`--features cuda`, zero-copy device views) and builds for sm_120 here. That's ~400–550k TF32, ~2x the 5090's CPU path.
  If no port is planned, a 5080 gets ~85–90% of the 5090's sps (CPU-bound) for less money.
- **CARL** is the quickest way to try GPU-resident training in Python today: it works on the L4, has its own obs, reward hooks and reset
  provider. It has no published parity numbers against the real game, so check engine fidelity before training on it (see the Nov 23 Rust-vs-C++ engine note).

**Integration effort (GPU port into the Rust trainer), rough: 6–8 weeks, on a Blackwell card.**
1. RocketGPU CUDA via its Rust crate: batched step and resets (~1 week).
2. 270-wide obs on the GPU, including the 35 ball-prediction columns as batched ball-only rollouts (~1–2 weeks).
3. ~60 reward terms, RoleTracker and team metrics as tensor ops (~2 weeks).
4. State setters, including the replay and human banks (~1 week).
5. Nexto, Megabyte and Galactus team-port inference from GPU obs (~1 week).
6. CPU-vs-GPU parity tests (~1 week).

**Skipped / caveats.** RocketGPU CUDA was not timed (no Blackwell GPU here). The README's 5090 figure is 19.0M arena-ticks/s at 16,384 mixed arenas.
No perf profile of the live trainer (rule: don't touch it), so the env-step split comes from logged timings plus KWI-26/Nov 24 notes.
The proxy's obs, rewards and actions are approximations. All CPU numbers are contended. 5090/5080 numbers are spec-scaled, not measured.

## TM14b — TM14 resumed in place as GCO + `chain_dash` (2026-11-28, Gene's OK)

**Why.** Gene, 2026-11-28 ~9:50 PM ET (America/New_York): "since the big thing we need is chain dashes, should we have a chain
dash reward? please make one and put it in TM14 tonight. Just GCO and chain dash reward lol lets see what happens". Titan's
boostless speed and instant direction changes come from chained wavedashes (Titan research note, Nov 28). This is a quick test
on the live run, not a cross-examined experiment: no Discord / outside / code legs, by Gene's call.

**Reward (`experiments/tm14b.toml` = `tm14.toml` + one term).** TM14 was already pure GCO (every non-goal term ramped to 0 by
TM14 start + 500M; TM14 was ~1.4B past that), so "just GCO" needed no other change: `goal` (1200) stays the only other live term.
`chain_dash` (`src/rewards/chain_dash.rs`), weight **40**, in `team.individual` (pays the dasher only; no team-spirit mix),
not zero-sum, no ramp:
- dodge = `has_flipped` turns on, or `flip_time` drops (RocketSim zeroes `flip_time` on a dodge and clears `has_flipped` on
  landing, so a dodge that lands inside one 8-tick step shows only as the drop); start speed = horizontal speed of the step before;
- landing = not on the ground last step, 3+ wheels on a world surface now (not the ball), within 0.5 s of the dodge;
- pay = `min(1, max(0, |v_xy| - start) / 2300) x min(3, 1 + 0.5 x chain)`, `chain` = earlier landings each within 0.5 s of the
  last (reset on a longer gap or a demo); 0 unless forward speed or speed toward the ball is positive (no backward farming).
- Scale: a typical 460 uu/s dash pays 8, the 3x full-gain cap 120 (10% of one goal). TM14's goal signal is ~2450 per car-min
  (`RewardAbs/goal` 2.72 x 900 steps/min). Smoke (below): ~1% of that today; ~20% only if every car chained constantly.
- Metrics (from `EventTracker`, whatever the weight): `Events/Wavedashes per min`, `Events/Chain dashes per min` (landing with
  chain >= 1), `Events/Chain length` (mean dashes in the chain at a landing), plus the automatic `Reward*/chain_dash`.
- Test: `rewards::chain_dash::tests` (gain pays, no gain 0, chain x1.5, long gap resets, plain landing 0, same-step dodge+land
  pays, backward dash 0) and `config::extends_tests::tm14b_is_gco_plus_chain_dash`. EC2 lib suite 228/228 (torch,ripple).
- shortcut: windows (0.5 s / 0.5 s) are reasoned from a ts8 jump-release-dodge cycle (~24 ticks + fall), not fit to replays.

**Smoke** (`/opt/dlami/nvme/tm14b/smoke`, new binary, copy of TM14's 63,809.0M checkpoint, 64 games, 3 x 100k steps):
loads model + optimizer + 6 policy versions, `async_collect=true`, no NaN; 5.5–6.0 wavedash landings per car-min, chains
0.05–0.06/min, chain length 1.01, `Reward/chain_dash` 0.012–0.015 per car-step at weight 20 (RewardNonzero 0.0044).
(`Reward/` vs `RewardAbs/` differ by a few % on a non-negative term in async rows: aggregation across overlapping
collections, not negative values.)

**Cut-over (`experiments/tm14b_cutover.sh`).** Same `RUN=TM14`, `exp_TM14`, START/END (62,386.1M + 3B = 65,386.1M), guard state,
mids, finals and `tm14_final/DONE` (the KWI-34 A/B gate still works: its "TM14 trainer alive" check matches
`exp_TM14/indococo-train*`). New pieces are new paths only: binary `exp_TM14/indococo-train-tm14b/indococo-train` (from
`ippo_bins/indococo-train-tm14b-<sha>`, features torch,ripple), launcher copy `code_tm14b` (code_tm14 + `team_launch_tm13.sh` with
the optional `B_RUN` knob, `tm_TM14b.env`, `tm14b.toml`), `exp_TM14/cfg/experiments/tm14b.toml`, tmux `tm14b`. The script waits for
TM14's next checkpoint save, stops the TM14 launcher and trainer by exact PID (if the save was a chunk end, after the mids, as the
next chunk starts and before its first save), checks the latest checkpoint is complete and relaunches; the launcher resumes from
it. `ASYNC=1` (overlap is the default for new trainer processes after TM14; KWI-31 passed). The old binary
`exp_TM14/indococo-train`, tmux `tm14`, `indococo`, `ippo_1v1` are untouched; `team_best` is not touched.

**Risks.** Mid-run reward change: TM14 mids after the cut mix GCO and chain_dash effects (label rows after the cut TM14b). Async
plus the reward change land together (one confound; KWI-31 says overlap alone is learning-neutral). Dash farming away from
play is bounded by the gain and the forward/toward-ball gate, not removed. Ball-wheel landings never pay.

## TM14 results: finals pass the TM10 gate; team_best stays TM13 (2026-11-29)

Training ended 2026-11-29 at 8:51 AM ET (America/New_York; `exp_TM14/TRAIN_DONE` 13:51 UTC) at **65,386.1M** steps
(START 62,386.1M = the TM13 official-finals checkpoint, + 3B). Finals `tm14_final/DONE` at 9:23 AM ET (14:23 UTC).
`FINAL_CKPT` = `exp_TM14/checkpoints/1795959693` (`cumulative_timesteps = 65386100000`, the last checkpoint). BT stayed pinned
to the TM10 final (`exp_TM10/checkpoints/1795503212`) for the whole run, so `*_best` columns below are **TM10**, not the
current team_best (TM13 62,386.1M). Exported as `checkpoints_to_test/tm14_65386M.bpk` (the checkpoint's `actor.bpk`, same
export as earlier `tm*_*.bpk`; md5 `92ac08d422d4319de1a528b3217a52c2`, sha256 `411613f0c2fe1d319bbb66d91ee68ec2d9a528496dfac3f2c7fbda14bca07ad4`).
**team_best is not changed** (Gene was told; no promotion requested).

Run history: 62,386.1M–62,886.1M GCO anneal (all non-goal terms → 0), then pure GCO; **TM14b cut-over at 63,909.2M**
(2026-11-28 10:39 PM ET, `exp_TM14/checkpoints/1795922944`): GCO + `chain_dash` weight 40, collection overlap
(`async_collect`) on, code c04a547, binary `exp_TM14/indococo-train-tm14b/indococo-train`. Mid rows after 63,909.2M are TM14b.
Passive alarms (2 mids in a row): `passes2` at 64,009.4M; `touch2` at 64,510.4M and 64,811.0M–65,011.4M (`PASSIVE_ALARM` log).

**Official finals panel** (`tm14_final/TEAM_PROMOTE.json`: `promote_team` **true**, score **0.4795**, ext **0.384** vs
best_ext (TM10) **0.345**; recommendation only).

| Eval | TM14 65386.1M | TM10 (BT, same panel) | TM13 for reference |
|---|---|---|---|
| h2h 2v2 vs TM10 (504) | **59.3%** (299-205) | — | official 55.6% |
| h2h 3v3 vs TM10 (504) | **55.7%** (279-222) | — | official 56.0% |
| Galactus 2v2 (256) | **13.7%** (35-221) | 9.8% | last-ckpt mid 17.0%; official 20.3% |
| Galactus 3v3 (256) | **9.8%** (25-231) | 7.8% | last-ckpt mid 14.5%; official 8.20% |
| Galactus 1v1 (504) | **61.3%** (309-195) | — | official 50.4% |
| Megabyte 2v2 (256) | **16.0%** (41-215) | — | official 17.6% |
| 1v1 vs ST25 (504) | **58.1%** | — | official 56.2% |
| Nexto 2v2 (504) | **68.8%** (347-157) | 66.7% | last-ckpt mid 70.5%; official 65.1% |
| Nexto 3v3 (504) | **61.3%** (309-195) | 53.8% | last-ckpt mid 62.0%; official 55.8% |
| Necto 2v2 / 3v3 (504) | **94.8% / 96.6%** | 94.2% / 95.0% | |
| h2h vs TM9 2v2 / 3v3 (400, report only) | **60.3% / 56.3%** | — | |

Galactus fidelity
(`tm14_final/gal_fidelity.jsonl`, 400 g, seed 424242, TM14b binary): 1v1 py_exact **0.3225** ±0.023 vs rust 0.5625 (gap +0.23,
**alarm**, as in every run); 2v2 **0.145** ±0.018 vs rust 0.1175; 3v3 **0.1225** ±0.016 vs rust 0.1025 (no alarm).
vs TM13's fidelity (0.295 / 0.1275 / 0.125): 1v1 +2.8 pts, 2v2 +1.7, 3v3 −0.3 — all within about 1 se.

**Read.** GCO (then GCO + chain_dash) beats TM10 on h2h and Nexto and passes the gate, but the primary metric did not move:
Rust Galactus 2v2/3v3 13.7% / 9.8% is below TM13's last-ckpt mid (17.0% / 14.5%) and its official 2v2 (20.3%), and the C++
fidelity numbers are flat vs TM13. With TM14b starting at 63,909.2M, the GCO-only and chain_dash effects are confounded.

## V2 (RocketGPU sim, BC/DAgger from Ripple, short reward set) — launched 2026-12-01

Branch `indococo-ppo-V2` (off `indococo-ppo` 7480da5). README "V2 architecture" has the pipeline and the simulator table.

**Setup.** One policy for 1v1/2v2/3v3, obs270, 90 actions, tick skip 8, the TM13 MLP, plain critic, fp32 (f16 upload).
Simulator: RocketGPU KWI-47 optimized CUDA batch (`RLGYMPPO_SIM_BACKEND=rocketgpu_cuda` + KWI-47 flags), obs and rewards on
the CPU. KWI-48 full-GPU is behind `V2_SIM=rocketgpu_cuda_fullgpu`, off: its reward kernels are TM13's 53 terms, not
`v2.toml`. Touch is retuned for RocketGPU's ~13% lower touch ratio (`touch` 6 → 7.0 = 6/0.87).

**Rewards (`experiments/v2.toml`).** Always on: goal 1200, vel_ball_to_goal 12, touch 7.0, possession 68. Team spirit ramps
0.3 → 1.0 over 1B steps from the run start. Faded to 0 over the first 1B steps (`term_ramp`, before GCO): first-man approach
(speed_to_ball 1, face_ball 1), boost_keep 5, demo 50, last_man_goalside 0.3, concede_role 120, kickoff_outcome 120.
`chain_dash` is **off** (deferred: TM14b's payout needs the ts8 dash macro, wheel obs and Opti setters, and obs270 is locked).
Logged per term: `RewardWeight/` (weight × ramp), `RewardRawAbs/`, `RewardShare/` (share of summed |weighted|).

**Phase 1: BC + DAgger from Ripple v1.1** (`experiments/v2_phase1.sh`, data in `/home/ubuntu/v2/p1`).
Init TM13 (`exp_TM13/checkpoints/1795863914`). Labels = Ripple's two ts4 decisions quantized to the 90 table (kwi41
quantizer). Rounds: beta 1.0 (2M steps, 4.0M rows), 0.5 (1M), 0.2 (1M); BC on all rounds so far, init = previous round,
CE (smoothing 0.1) + 1.0 × KL(TM13 ‖ student) on TM13's own 2v2 (0.60M) / 3v3 (0.90M) states.

| round | val top-1 vs Ripple label | TM13's top-1 on the same rows | team KL to TM13 | team argmax agree |
|---|---|---|---|---|
| r0 (beta 1.0) | 0.630 | 0.131 | 0.058 | 0.46 |
| r1 (beta 0.5) | 0.615 (Ripple-driven 0.644, student states 0.586) | 0.126 | 0.048 | 0.48 |
| r2 (beta 0.2) | 0.600 (0.654 / 0.546) | 0.121 | 0.045 | 0.49 |

The v2-dagger "student_wins" counts are not student strength: at beta 1.0 every student car executes Ripple (Ripple vs Ripple,
2740/5485); at 0.5 / 0.2 they are per-car-step mixtures vs Ripple (118/5114, 39/6594).

Gate (216 games each, Rust harness, `p1/gate.jsonl`, `p1/rounds_eval.jsonl`):

| eval | r2 (final) | r0 | TM13 |
|---|---|---|---|
| vs Ripple 1v1 | **2–214 (0.9%)** | 3–213 (1.4%) | **170–46 (78.7%)** |
| vs TM13 1v1 | 0–216 | 0–216 | — |
| vs TM13 2v2 | 98–118 (45.4%) | 100–116 (46.3%) | — |
| vs TM13 3v3 | 88–128 (40.7%) | (not run) | — |

**Read / decision.** BC itself (already r0) breaks 1v1 even at 63% top-1 on Ripple's labels; the team KL anchor kept 2v2 /
3v3 near TM13 but below it. TM13 already beats Ripple 78.7% here, so distilling Ripple has little upside. **PPO V2 starts
from TM13** (actor + critic), KL anchor = TM13's actor; the phase-1 result stays opt-in (`START_CK=/home/ubuntu/v2/p1/final`).
No bounded BC retry tonight for that reason. Suspected causes, unverified: ts4 → ts8 quantization loses Ripple's timing
(flip / jump release inside one tick-skip-8 step); the student plays from Ripple-driven states with Ripple's action queue;
label/obs prev-action mismatch (labels use the held controls). A sanity check for next time: replay the quantized labels
open-loop (execute the label, not Ripple's raw controls) and measure Ripple-label-bot vs Ripple.

**Phase 2: PPO** (`experiments/v2_launch.sh`, `experiments/train_v2.toml`, run dir `/home/ubuntu/ippo_runs/exp_V2`, tmux `v2`).
TM13 trainer settings (LR 5e-5, entropy 0.008, gamma 0.995, mode_mix 0.15/0.35/0.50, TM13 setter mix), 1 epoch, no bf16,
async_collect, CHUNK 100M, keep 3, critic warm-up 20M. Opponents: 50% vs a frozen team = past V2 selves + TM13 (0.30) +
TM3_final (0.20). **No Galactus / Nexto / Ripple** (the rgpu batch backend asserts no external opponents). KL anchor
`RLGYMPPO_KL_ANCHOR` coef 0.1, halving every 200M steps. Per chunk: h2h vs TM13 2v2/3v3 (100 g) → `logs/mid.jsonl`; env +
toml hashes → `logs/run_config.jsonl`.

Launch (2026-12-01 3:06 AM ET; tmux `v2`, launcher copy `exp_V2/v2_launch.sh`, trainer binary `exp_V2/indococo-train` =
`build_v2.sh cuda` md5 `a3c349bb`): START 62,386.1M, first chunk = 67 critic-only iterations (20M) + 334 PPO iterations.
First 72 iterations: no non-finite metric, SPS median ~56.8k (40–67k; KWI-47's bench config had no opponents or setters),
explained variance 0.81–0.87, `PPO/kl_anchor` 2–4e-4 at coef 0.093. Reward shares (iteration 72): vel_ball_to_goal 0.57,
face_ball 0.22, boost_keep 0.07, speed_to_ball 0.07, touch 0.03, possession 0.02, last_man_goalside 0.01, demo 0.006,
goal 0.002; kickoff_outcome / concede_role ~0 per step (sparse). Smoke run (3 PPO iterations, same code) is in
`ippo_runs/v2_smoke`.

## V2b (chain dashing + vel_ball_to_goal, staged 2026-12-01)

Gene (2026-12-01 8:43 AM ET): "Add chaindashing thats important also why is vel ball to goal 57%".

**Why vel_ball_to_goal reads 57%.** `RewardShare/<t>` is the per-step mean of |w_t| / sum |w| over car-steps, so a dense
term wins it almost every step and a sparse one (goal: non-zero on ~0.2% of steps) reads ~0 even when it carries the most
signal. The weight is TM13's (12, zero-sum 1.0); nothing was double-counted by accident. Mass share (RewardAbs_t / sum
RewardAbs) is the fairer view:

| term | weight | RawAbs / step | RewardAbs | non-zero steps | per-step share | mass share |
|---|---|---|---|---|---|---|
| vel_ball_to_goal | 12 | 0.175 | 2.10 | ~90% | 0.94 | 40% |
| goal | 1200 | 0.002 | 2.41 | ~0.2% | 0.002 | 46% |
| possession | 68 | | 0.35 | | 0.03 | 7% |
| touch | 7 | | 0.26 | | 0.04 | 5% |

(V2 at ~1.02B steps, after the 7 shaping terms faded to 0.) At the run start the mass split was goal 41%, vel_ball_to_goal
32%, face_ball 9%, possession 5.7%, touch 3.8%, speed_to_ball 2.7%, boost_keep 2.5%, concede_role 1.3%. TM13 (latest row):
goal 29%, vel_ball_to_goal 22%, goal_dist 14%, goal_prob 7%, energy 6%, spirit shift 4%, possession 3.7%, touch 2.7%.
face_ball / speed_to_ball were on by design (V2's "first-man approach", role_first_gate, fading 1 -> 0 over 1B steps) and are
now 0; face_ball was a judgment call. Once the shaping faded, vel_ball_to_goal is the only dense term left: zero-sum, mean ~0,
high variance, correlated with goals. The 2v2 dip in chunks 8-9 lines up with the fade reaching 0.
**Proposal (flagged separately in `v2b.toml`): vel_ball_to_goal 12 -> 6** (~25% mass, near TM13's 22%).

**Chain dashing.** README "Chain dashing (V2b)" has the parts. The macro is needed because at tick skip 8 "jump" then
"jump + forward" is one long hold (RocketSim dodges on a press edge only), so a wavedash took 3 steps (jump, release,
dodge). The macro releases jump for tick 1 when the car already held it, so jump -> dodge takes 2 steps; it never fires for
nose-up / backward inputs (aerial take-offs), above 150 uu, on the ground or without a flip. Obs270 stays: the wheel count
reuses the on_ground column (changes only partial-contact steps). The reward is TM14b's chain_dash (40, individual, no ramp).
Setter: `chain_dash` 0.08 of the mix (from random 2 x 0.02, team_play 0.04).

Costs / limits: on a decision where any game triggers the macro, every RocketGPU group runs two batch steps (1 + 7 ticks);
with `KWI47_NOEVENTS` events are state diffs per batch step, so a touch / bump that starts and ends inside tick 1 is
missed. RLBot deploy (`src/bin/rlbot.rs`) and the Nexto / Necto / Galactus / Ripple harnesses do not apply the macro, so
a V2b policy would dash differently there until that is ported.

Cut-over (staged, not run): `experiments/v2_cutover.sh LAUNCHER_PID TRAINER_PID` waits for the current chunk's trainer to
exit and its h2h line, stops the V2 launcher and the next chunk's trainer before any save, smoke-tests the V2b CUDA
binary for 2 iterations on a scratch copy of the checkpoint, then resumes the same run dir in tmux `v2b` with
`CFG=exp_V2/cfg_v2b TRAIN_TMPL=train_v2b.toml REWARD_TMPL=v2b.toml B_RUN=exp_V2/indococo-train-v2b`.

Tests (EC2, `/home/ubuntu/v2b` source copy, RocketGPU CPU build): 14 lib tests pass, among them
`env::tests::dash_macro_turns_held_jump_into_a_dodge` (real arena: jump held 8 ticks, then jump + forward: no dodge
without the macro, a front flip with it), `dash_rules::dash_macro_trigger_rules`, `chain_dash_cars_fall_toward_the_ball_with_their_flip`,
`wheel_fraction_keeps_full_contact_at_one`, `v2b_is_v2_plus_chain_dash`, and the bin test `v2b_train_template_parses`.
CPU smoke (`backend = "torch_cpu"`, RocketSim CPU arenas, 16 games, 3 x 20k steps from TM13, chain_dash setter weight 1.0):
both macro on and off run clean (`dash_macro=true obs_wheels=true` logged); wavedashes 6.1-7.1 / car-min on vs 5.5-6.9 off,
chain_dash RewardAbs ~0.02 at weight 40, chains ~0.04 / min. TM13 never learned to use the macro, so 3 iterations show no
change; that the macro dodges is shown by the arena test. The RocketGPU CUDA batch path (1 + 7 ticks) is first run by
`v2_cutover.sh`'s GPU smoke, because the GPU was busy with V2.

Cut-over ran 2026-12-01 10:27 AM ET (Gene-approved): tmux `v2b`, binary `exp_V2/indococo-train-v2b`, resume 63,708.8M.

**1v1 mid-evals** (Gene, 2026-12-01 4:31 PM ET: "Yeah lets add 1v1 evals"). `experiments/v2_launch.sh` now plays 1v1, 2v2 and 3v3 vs TM13 after each 100M chunk (same `MID_GAMES` / `EV_THREADS`, CPU, while the trainer is down). `logs/mid.jsonl` gains `vs_tm13_1v1`; older rows without the key stay valid. The running launcher is not edited in place: `exp_V2/v2b_launch_1v1.sh` is swapped in at a chunk boundary, so the first 1v1 mid-eval is the chunk that finishes after the swap. `/workspace/dash/render.py` (via `snap.sh`) plots the 1v1 line next to 2v2/3v3.

**V2b finished** 2026-12-02 6:39 AM ET (America/New_York) at the planned 5B cap, 67,386.2M
(`exp_V2/checkpoints/1796211465`, `TRAIN_DONE`). No further training was started. Last mid-eval vs
TM13 (104 games, dash macro + wheel obs on): 1v1 **73–31 (70.2%)**, 2v2 **71–33 (68.3%)**, 3v3
**70–34 (67.3%)**. V2b-era mid means: 2v2 61.2%, 3v3 59.8%, 1v1 59.9% (1v1 from 65,011.4M). Actor
exported as `checkpoints_to_test/v2b_67386M.bpk` (not promoted; team_best stays TM13). In-game pack
with the macro and wheel obs: `rlbot_indococo_ppo/`. Testing notes: `checkpoints_to_test/v2b_67386M.md`.


## V2c — Gene's decisions and the CPU checks (steps 0–3), 2026-12-02

Still V2 (no new branch); "V2c" = the next run on `indococo-ppo-V2`, resuming from V2b final 67,386.2M. Design write-up:
`/workspace/v3_design/DESIGN.md` on the box (folder name kept).

**Gene's decisions** (2026-12-02 11:44 AM ET, America/New_York):
1. Break V2's reward lock: add the team-role terms back (double_commit, teammate_spacing, support_role, playmaking).
2. Titan-style demos: flat `demo` +120.
3. Relax tick skip only if chain dashing is impossible at ts8.
4. Run the CPU checks now, while he tests V2b.

No GPU job and no training ran for these checks. Everything below is CPU only (`nice -n 19`) on the EC2 build copy
`/home/ubuntu/v2b/src` (RocketGPU CPU build, `target_cpu`).

### Step 0: the "700x fewer demos on RocketGPU" bug: the physics was right; the demoer was never credited

Repro: `src/sim_parity.rs`. A supersonic hitter drives into a parked victim. It runs on the compat `Arena` tick by tick
(the CPU path) and through `GpuBatch` (the exact `rocketgpu_cuda` trainer path: `set_env`, `step(8)`, `write_back`), with and
without `KWI47_NOEVENTS`. The tick trace (`SIM_PARITY_TRACE=1`, with `--features kwi45_cpu_pred` also on the RocketSim CPU build)
matched to 0.1 uu on both sims: the demo lands on the same tick, at the same speed and position.

| | victim demoed | `CarHitCar{is_demo}` | hitter `bump_cooldown_victim` after the demo | `StepEvents.demo` (hitter credit) | `StepEvents.demoed` |
|---|---|---|---|---|---|
| RocketSim CPU (TM era) | yes | 1 | `Some(victim)`, 0.242 s | 1 | 1 |
| RocketGPU arena, before | yes | 1 | **None, 0.0** | **0** | 1 |
| RocketGPU batch (CUDA path code), before | yes | 1 | **None, 0.0** | **0** | 1 |
| RocketGPU arena / batch, after the fix | yes | 1 | `Some(victim)`, 0.242 s (same as RocketSim) | 1 | 1 |

**Root cause.** The trainer credits a demo to the hitter only when the hitter's `bump_cooldown_victim` newly points at a car
that got demoed in the same step (`events.rs` `StepEvents::between`). RocketSim sets the attacker's bump cooldown on every
car-car hit, demos included. RocketGPU 1.4.1's demo branch in `ResolveCarCarDirectionalContact`
(`include/rocketgpu/detail/step/triangle_and_carcar.hpp`, both the swept and the static path) called `DemolishCar` and
returned before setting `hitter.car_contact`. So on RocketGPU every demo counted for the victim (`Events/Demoed per min`
0.10 in V2b, close to TM-era 0.13–0.16) and never for the hitter: `Events/Demos per min` 0.0, the `demo` reward never paid,
and mid-eval `demos_a` / `demos_b` stayed 0 while `demos_against_*` did not. The ~700x figure compared that dead counter with
RocketSim runs. Demos happened at normal rates.

**Fix** (in `v2/patches/rocketgpu.patch`, 2 x 2 lines): set `hitter.car_contact.{other_car_id, cooldown_timer =
bump_cooldown_time}` in both demo branches. This is the shared `ROCKETGPU_HD` code, so the CUDA kernel gets it on the next
CUDA build. The cooldown value matches RocketSim tick for tick (0.242, 0.233, 0.225 ...). Test:
`sim_parity::tests::sim_parity_supersonic_demo` asserts hitter credit, victim count and cooldown victim on both paths. It
passes with and without `KWI47_NOEVENTS` after the fix and fails before it.

Not done: no CUDA build and no GPU smoke test (both are needed before V2c starts: build with `v2/build_v2.sh cuda`, then run
`sim_parity` on the CUDA build, which takes a few seconds on the GPU). Existing third-party trees need the new hunk applied by hand
(`setup_third_party.sh` skips trees it already patched). The EC2 build copy already has it.

### Step 1: mid-eval counters

`demos_a` / `demos_b` were 0 for the same reason (same `StepEvents` path), so the step-0 fix makes them count. The eval
binary (`build_v2.sh cpu`) must be rebuilt with the patched RocketGPU. New keys in every `h2h` line, for all modes, 1v1
included (`N_H2H` 59 -> 69, `h2h_counters.rs`):
`demos_per_car_min_{a,b}`, `wavedashes_per_car_min_{a,b}`, `chain_dashes_per_car_min_{a,b}` (the trainer's
`ChainDashTracker`), and `time_to_possession_s_{a,b}`. The last one is the mean seconds from losing the ball (an opponent
touch, or the kickoff) to the side's next touch; it uses `PossessionClock` and its test `possession_clock_times_regains`.
The double-commit and attacker-switch rates were already there (`team.double_commit_ratio`, `double_commit_wide_ratio`,
`role_swaps_per_min`).

Smoke run (CPU eval build with the patch, `nice -n 19`, 48 games per mode, V2b final 1796211465 vs TM13, V2b eval flags):

| | demos_a / against_b | demos_b / against_a | demos/car-min a / b | wavedashes/car-min a / b | chains/car-min a / b | time to possession s a / b | win (decisive) |
|---|---|---|---|---|---|---|---|
| last V2b mid 1v1 (old binary, 104 games) | **0** / 8 | **0** / 2 | — | — | — | — | 70.2% |
| 1v1 smoke (patched) | 6 / 6 | 5 / 5 | 0.39 / 0.33 | 9.6 / 10.9 | 0.13 / 0.07 | 2.73 / 3.07 | 56.3% |
| 3v3 smoke (patched) | 7 / 7 | 3 / 3 | 0.073 / 0.031 | 9.1 / 9.9 | 0.02 / 0.00 | 2.80 / 2.76 | 64.6% |

Credited demos now equal the other side's `demos_against`. The team block is unchanged (`team.demos_per_min` 0.22 / 0.09
in 3v3). Wavedash counts use the 0.5 s window (see step 2).

### Step 2: our wavedash / chain detector vs subtr-actor

subtr-actor only parses `.replay` files, so the two detectors were compared on Gene's 1v1 replay vs GalactusV2. Our
detector rule was ported to `/workspace/v3_design/detector_compare.py`. Every subtr-actor wavedash is also one of ours
(recall 3/3 for us and 9/9 for Galactus). Ours is looser: 9 vs 3 for us and 12 vs 9 for Galactus. subtr-actor's
wavedashes land 0.07–0.23 s after the dodge, while ours accept up to 0.5 s (`max_dodge_to_land_s`). That explains part of the
sim-vs-game gap (7.9 vs 1.3 per min). Neither detector found a chain. Suggestion for V2c: `max_dodge_to_land_s = 0.25`.

### Step 3: scripted chain-dash feasibility

`src/chain_feasibility.rs` (`CHAIN_FEAS=1`, 30 s per script, boostless, V2 dash macro). It drives only table actions: jump,
then a bang-bang pitch controller to a nose-up target, then a forward dodge (timed, or when the predicted time to land is
under r ticks). It grid-searches hold x tilt x ground x wait x react scripts per tick skip on the RocketGPU arena and counts with the trainer's own
`ChainDashTracker`. Plain throttle holds 1410 uu/s.

| tick skip | best sustained dash cycle (dashes/min, mean speed) | chain landings/min, best script | max chain | min land-to-land |
|---|---|---|---|---|
| 8 | 44, **2258 uu/s (+60%)** | 2–4 | 1 | 0.20 s |
| 6 | 46, 2256 | 4–6 | 1 | 0.25 s |
| 4 | 24, 2248 | 6–8 | 1 | 0.23 s |
| 2 (reference) | — | 8 | 3 | 0.12 s |

A dash every ~1.3 s pays at ts8/ts6 (at ts4 the fastest script found was a slower 2.3 s cycle) (+60% boostless speed). This scripted controller sustains no chain at any tick
skip, ts2 included. Single landings under 0.5 s apart do happen at ts8 (min 0.20 s), so it is not physically impossible.
ts4 only roughly doubles the occasional chain landings. Recommendation: **keep ts8 for V2c**. Gene's condition
("impossible at 8") is not met. Pay the single-dash speed gain, and don't spend the lock change until a stronger search
(a per-tick optimizer) shows chains that ts8 can't reach. Full grid:
`/workspace/v3_design/chain_feasibility_grid.txt`.

### Recent-plays viewer (Gene t445u)

Neither RocketGPU nor the vendor tree ships a viewer (`vendor/rocketsim` has only a `Vis` debug hook). RLViser (VirxEC,
v0.9.3 Linux binary) driven by rlviser-py 0.6.14 renders headless on EC2, **CPU only**: Xvfb, Mesa lavapipe Vulkan with the
NVIDIA ICD hidden, and ffmpeg x11grab. It runs at 12–22 fps. Mesa on the box has no usable adapter for it.
A 35 s clip takes 47 s wall time (12 s start-up), ~23 CPU-s and 0.33 MB, and the reward/event payouts are burned in with
ffmpeg `drawtext` (they also stay in the episode JSON as a sidecar). Sample: `/workspace/v3_design/viewer/rlviser/`.
Per 100M chunk (6 clips x 30 s): ~5 min wall time at ~0.5 core and ~2 MB, with no GPU and no SPS cost. The custom three.js
arena is dropped.

**Viewer rotation fix (Gene t446u, 2026-12-02):** the first clip had every car facing backward. The replay
export flipped world X and applied the usual quaternion map `(x,-y,-z,w)`, which is the similarity `S R S`
and points the RocketSim forward axis at `-S f` (180° from the flipped velocity). Kickoff blue (y = −3840)
faced −Y (own goal). Fix: after that map, compose 180° about the car's up axis (`q * (0,0,1,0)`), so forward
is `S f` and the basis stays a proper rotation. Re-exported from the replay's own quaternions. Alignment on
the 35 s segment, on-ground and speed > 500 uu/s (n=270): mean 7.8°, p50 3.8°, p90 14.2°, 90.4% within 15°
(the tail is sharp powerslides, not a leftover 180°). Sim episodes skip this conversion: `TRAJ_DUMP` now
dumps the sim forward and up. Clip: `/workspace/v3_design/viewer/rlviser/rlviser_replay_clip.mp4`.

## V2c launch, 2026-12-02

Gene said go at 2:34 PM ET ("Go. Lets train v2c"). Launched at 3:05 PM ET in tmux `v2c` (`~/v2c_work/launch_v2c.sh` on EC2 ->
`experiments/v2_launch.sh` under `nice -n 19`). It is the only GPU job.

**Run.** `X=/home/ubuntu/ippo_runs/exp_V2c` -> `/opt/dlami/nvme/v2/exp_V2c` (root has ~21G free; the run dir is on nvme).
Init and KL anchor = **V2b final `exp_V2/checkpoints/1796211465` (67,386.2M)**. It is in the TM13 lineage (V2 started from TM13),
it has already adapted to the dash macro and wheel obs that V2c keeps, and it beats TM13 (last mid 73/71/70 of 104 in 1v1/2v2/3v3).
TM13 would have to relearn the macro and wheels. **STEPS = 5B** (to 72,386.2M), CHUNK 100M, KEEP 3, critic warmup 20M
(policy lr 0 for the first 67 iterations: the critic is V2b's, the rewards changed), KL 0.1 halving every 200M, 1 epoch, no bf16,
ts8, obs270 + `obs_wheels`, `dash_macro`, MLP, no centralized critic. Mid-evals every chunk: vs TM13 (100 games per mode) and
vs V2b final (`V2B=…`, 50 games per mode; keys `vs_v2b_1v1/2v2/3v3`). Binaries: CUDA `e625b236…`, CPU eval `88573628…`
(built from this commit's tree in `/home/ubuntu/v2b`, demo-credit patch in).

**Reward (`experiments/v2c.toml`, standalone, nothing fades, spirit 1.0).**

| term | weight | notes |
|---|---|---|
| goal | 1200 | spirit-full |
| vel_ball_to_goal | 6 | zero-sum |
| touch | 7 | zero-sum; no-second-commit gate |
| possession | 68 | spirit-full; no-second-commit gate |
| speed_to_ball | 0.5 | individual, first man only (attacker) |
| last_man_goalside | 0.3 | individual |
| demo | 120 | individual: attacker +120, victim −60; bumps 0.15 × impact (V2's absolute size: ~18, aerial +96, ground +72); demoing a teammate −120 and teammate bumps negative; demo by our last man in our own half ×0.3 |
| chain_dash | 40 | wavedash (dodge→land ≤ 0.25 s) × speed gain; chain bonus ×1.25 per link, cap 1.5 |
| double_commit | 2 | −2/step for the second committer (commit order); a team whose goal faces a real save (ball deep in our third, toward our line > 500 uu/s, < 1.5 s out) is exempt |
| teammate_spacing | 1.0 | individual |
| support_role | 0.3 | role-aware Second / Last band |
| face_ball, boost_keep, concede_role, kickoff_outcome | 0 | as V2b ended |

Roles: `touch_mode = "eta"`, margin 300, hold 8, obs tie-break.

**Start states (`experiments/train_v2c.toml`, sum 1.0).** kickoff 0.14 (3v3 0.20), **angled_slow_start 0.16** (ball 600–2200
away, car 0–500 uu/s, bearing 90°/60°/120°/180° at 25/30/25/20%, 70% a second car racing), **recovery 0.06** (tumbling
50–600 up near the ball), **demo_chase 0.05** (slow chaser, 1000–1800 uu/s target, 50% target carrying), demo_threat 0.04,
chain_dash 0.04, random 0.03, team_play 0.07, fr7 replay 0.06 (1v1 only), pre-goal replay 0.10, defend_carry 0.07,
aerial_defense 0.05, breakaway 0.03, goalie_shot 0.03, mechanics 0.07 in total. No human replay (KWI-36 not started).

**Metric change.** `Events/Wavedashes per min` and h2h `wavedashes_per_car_min` now count dodge→landing ≤ 0.25 s
(`WAVEDASH_MAX_DODGE_TO_LAND_S`); the reward default stays 0.5 for older configs, and v2c.toml sets 0.25.

**Checks before launch (EC2).**
- CUDA build (`TGT_ROOT=/home/ubuntu/v2b v2/build_v2.sh cuda`, 396 s) with the RocketGPU demo hunk in (`triangle_and_carcar.hpp`
  md5 `6c11892d…`). `indococo-train sim-parity` (new subcommand: `sim_parity::supersonic_demo_check`, Arena and `GpuBatch`
  on the CUDA kernel) passes in 2.6 s with `KWI47_NOEVENTS` unset and set: both scenarios give demo 1 / demoed 1 and the
  hitter's victim id set. The CPU eval binary passes it too.
- Lib tests (CPU build): 243/244 pass, including the new `v2c_roles_demos_chain`, `v2c_demo_tests`, `v2c_setter_tests`,
  `metric_detector_window_is_quarter_second` and `double_commit_save_exempt`. The 1 failure is
  `ripple::tests::test_forecast_skips_quantize_and_game_arena_does_not` (Ripple forecast quantize, untouched here). The bin test
  `v2c_train_template_parses` was not built (it needs another ~400 MB test binary on a root disk at 21G); the smoke train parsed
  and ran the same template.
- Smoke train (5.1M steps, own dir `/opt/dlami/nvme/v2/v2c_smoke`, stopped by PID): every V2c term fires. Last 4 iterations:
  demos 0.11–0.14 per min (V2/V2b: 0, the credit bug), `RewardAbs/demo` 0.046–0.058, double_commit 0.012–0.014,
  teammate_spacing 0.061–0.067, support_role 0.032–0.033, speed_to_ball 0.085–0.086, last_man_goalside 0.030–0.031,
  chain_dash 0.028–0.039; wavedashes 4.4–6.1 per min at 0.25 s; demo_chase share 3–8%.

**Not done yet.** The per-chunk CPU recorder + RLViser clips are not wired in (added at a chunk boundary later, without
touching the live binary); no V2b clip yet. Risks: root at ~21G (the launcher stops under 20G; the run writes to nvme,
26G free); the mid-eval now runs 6 h2h jobs per chunk (CPU, trainer down), ~+50% eval time.

## V2c mid-checkpoint 70712.9M, pushed for Gene's test (2026-12-03)

Gene (t454u, 10:29 AM ET): "Nice. Push that ill test it," after the 70,712.9M mid-eval. Actor-only export
of live ckpt `exp_V2c/checkpoints/1796310396` (`cumulative_timesteps = 70712900000`) as
`checkpoints_to_test/v2c_70712M.bpk` (31,966,568 bytes, md5 `31a1d040ec330726dea486a8327f5a1a`).
**Not promoted**; team_best stays TM13. The RLBot pack is unchanged; testing notes:
`checkpoints_to_test/v2c_70712M.md`. Mid-eval (CPU, dash macro + wheels on): vs TM13 (104 g)
1v1 72-32 (69.2%), 2v2 73-31 (70.2%), 3v3 66-38 (63.5%); vs V2b final (56 g) 28-28 in 1v1, 2v2
and 3v3. The V2c trainer was not touched (read-only copy to a scratch dir first, KEEP 3).

## V2d: chain-dash pay, boost_waste, low-air / low-boost starts, demo support; V2c stopped at 71,013.5M (2026-12-03)

Gene t456u / t457u (his 2v2 vs Nexto and 1v1 vs Galactus replays) and t458u ("nah just start it from current checkpoint").
Design, 1v1 replay numbers and kill switches: `DESIGN.md` "V2d as built".

**V2c final.** Stopped at 11:56 AM ET by exact PID (launcher 2183574; its trainer 2604107 had restarted at 11:52 AM ET from
71,013.5M and exited with it, so only ~4 min of unsaved collection was lost). Final checkpoint
**`exp_V2c/checkpoints/1796316536` = 71,013,500,000 steps** (3,627.3M V2c steps; the run's 72,386.2M target was not reached). Last
mid-eval (71,013.5M): vs TM13 (104 g) 71-33 / 67-37 / 72-32 in 1v1 / 2v2 / 3v3; vs V2b final (56 g) 25-31 / 26-30 / 29-27.
Not promoted; team_best stays TM13.

**V2d run.** tmux `v2d` -> `~/v2d_work/launch_v2d.sh` -> `experiments/v2_launch.sh` under `nice -n 19`, started 11:56 AM ET.
`X=/home/ubuntu/ippo_runs/exp_V2d` -> `/opt/dlami/nvme/v2/exp_V2d`. Init and KL anchor = **V2c `1796316536` (71,013.5M)**;
STEPS 5B (to 76,013.5M), CHUNK 100M, KEEP 3, critic-only warmup 20M (67 iterations, policy lr 0), KL 0.1 halving every
200M, 1 epoch, no bf16, ts8, obs270 + wheels, dash macro, MLP, no centralized critic, RocketGPU CUDA. Mid-evals per chunk:
vs TM13 (100 games per mode) and vs V2c at launch (`OPP2_NAME=V2c`, 50 per mode, keys `vs_v2c_*`). Binaries (staged on nvme,
`/opt/dlami/nvme/v2/v2d_bin`, copied into the run dir): CUDA `44f184e3…`, CPU eval `5202611b…`. Built in the existing
`/home/ubuntu/v2b` target dirs, because fresh target dirs (~8 GB) would take root below the 20 GB floor; V2c ran its own
copies in `exp_V2c`, so no binary changed under a running trainer.

**Changes** (`experiments/v2d.toml`, `train_v2d.toml`): `[chain_dash] chain_bonus 1.0, chain_cap 4.0, chain_window_s 0.6
(reward only), min_gain 100, monotone_tol 50, low_boost_below 15, low_boost_mult 1.5`; new `boost_waste = 6` (`max_speed 1800,
ball_exempt 900`); `demo.victim_punishment 0.75`; `playmaking_demo 60`, `playmaking_bump 10` (TM10 params); setters
`low_air_turn 0.12`, `low_boost_live 0.05` (new), `demo_threat 0.06`, `chain_dash 0.05`, others trimmed (sum 1.0);
`mode_mix 0.20 / 0.35 / 0.45`. Code: `rewards/chain_dash.rs` (gates, defaults off), `rewards/boost_waste.rs` (new),
`rewards/config.rs`, `team_setters.rs` (`LowAirTurn`, `LowBoostLive`), `setters.rs`, `v2_launch.sh` (`OPP2_NAME`).

**Checks.**
- Lib tests (CPU build): **249/250**; new `v2d_gates_and_low_boost_bonus`, `v2d_min_gain_pays_zero_and_ends_chain`,
  `charges_only_slow_ground_boost_away_from_ball`, `v2d_chain_boost_playmaking`, `low_air_turn_low_airborne_facing_away`,
  `low_boost_live_both_cars_low_boost_and_loose_ball` pass; the 1 failure is the pre-existing Ripple forecast test. Bin tests
  28/28 (incl. `v2d_train_template_parses`: sum 1.0, `low_air_turn >= 2 x recovery`).
- `sim-parity`: SIM_PARITY OK on the CPU eval build and on the CUDA build (GPU, after V2c stopped).
- CPU smoke (4 x 20k steps from V2c 71,013.5M, new setters forced to 0.6 each, `/opt/dlami/nvme/v2/v2d_smoke`): no non-finite
  metric; `RewardAbs/chain_dash` 0.046-0.068 (1.0-1.5% of |reward|), `boost_waste` 0.007-0.009 (~0.2%), `playmaking_bump`
  0.0005 once, `playmaking_demo` 0 (rare by design); setter shares low_air_turn 0.25, low_boost_live 0.20; EV 0.84-0.87.
- First V2d iterations (warmup): SPS 45-72k (same dip-and-recover as V2c's start), EV 0.82-0.85, `kl_anchor` 0 (policy lr 0
  during warmup), `RewardAbs/chain_dash` 0.041-0.065, `boost_waste` 0.008-0.009, `playmaking_demo` 0.0001-0.0004,
  `playmaking_bump` 0.0002, wavedashes 4.9-7.6 / chain 0.046-0.065 per car-min.

**Watch / kill switches** (DESIGN.md table): chain_dash share > 8% or chain length > 1.2 with goals and h2h down 2 mids;
boost_waste share > 3% or 3v3 goals against up; 1v1 vs V2c < 45% at 2 mids -> mode_mix 0.25 / 0.35 / 0.40. Disk: nvme
~22 GB free at launch and a run dir grows to ~2.4 GB (V2c), so the launcher's 20 GB stop may trigger late in the run unless
space is freed (Gene's pending deletion list).

### V2d chain / wavedash detector check (Gene t460u, 2026-12-03)

Question: is the trainer's wavedash / chain-dash detector right, given the replay counted 0.21 chain landings per car-min (3 events
in 2 cars x 7.3 min, Gene's Nexto 2v2) against 0.056 in training? **Detector** (`rewards/chain_dash.rs`, shared by the
`Events/*` metrics, the h2h `*_per_car_min` counters and the `chain_dash` reward): sampled once per decision (8 ticks); dodge =
`has_flipped` rising or a `flip_time` drop; landing = >= 3 wheels on a world surface after a step without >= 3; wavedash = landing
<= 0.25 s (30 ticks) after the dodge (metric) ; chain link = landing <= 0.5 s (60 ticks; reward 0.6 s in V2d) after the previous one,
both measured in sampled ticks. Metrics are per car-minute of game time over all steps of all cars (kickoffs and short setter
episodes included; `Chain length` is averaged over wavedash landings, so it is ~1.00x).

**Ground truth** (`src/chain_truth.rs`, `CHAIN_TRUTH=1 cargo test --release --features torch,ripple --lib chain_truth`): scripted
dash controllers (640 scripts x 30 s at ts8, 640 at ts4, 1360 at ts1), tick-exact truth from the per-tick state vs the tracker
stepped every ts ticks vs a 30 Hz replay-style counter (flag read per frame, no wheel contact).
1. **Bug (fixed): `flip_time` wraps to ~0 when the 0.65 s flip torque ends while `has_flipped` is still true.** The old rule read
   that as a new dodge, so a flip that landed 0.65-0.9 s after its dodge counted as a wavedash (start speed = speed at the wrap, so
   boosting in the air even paid `chain_dash`) and could link to a real landing. Scripted ts8: 141 false wavedashes in 1373 detected
   (10%) before, 5 after; ts1 chain links 239 detected vs 61 true before, 64 after. Fix: the `flip_time` drop only counts when the
   car was not flipping the previous step (test `flip_torque_wrap_is_not_a_dodge`). On real policy play the bug is small (below).
2. After the fix the tracker matches the truth on scripted dashes: ts8 wavedash TP 1232 / FN 10 / FP 5; ts1 3052 / 13 / 13.

**Policy rollouts** (V2c final 1796316536, dash macro on, kickoff starts, first goal wins, CPU, `nexto-h2h` with `TICK_TAP`, per-tick
tap in `train.rs`; 400 games per mode; `tools/chain_tap.py`): 2v2 419 candidate car-min, 1v1 95 car-min.
| 2v2 vs Nexto | wavedash/min | chain links/min (count) |
|---|---|---|
| tick-exact truth | 7.19 | 0.041 (17) |
| trainer, old rule | 7.24 | 0.024 (10) |
| trainer, fixed | 7.21 | 0.024 (10) |
| replay-style 30 Hz counter | 5.37 | 0.027 |
The trainer finds 99.3% of true wavedashes (FN 21, FP 30 fixed, 42 old) and flags no false chain links, but misses ~40% of true
chain links (a missed first landing, or 64 sampled ticks where the truth gap is <= 60). 1v1: truth 4.44 wd/min and 7 links,
trainer 4.44 and 6. The replay counter undercounts wavedashes by ~25% (dodge and landing inside one 33 ms frame).
The sim's chain rate (0.04-0.06 per car-min) is therefore not a detector artefact: the replay's 3 landings (2 chains, in a replay
chosen because Gene saw chain dashes in it) are about 6% likely under a 0.04 rate, and the Galactus replay had 0.
`nexto-h2h` now applies the V2 dash macro to the candidate's cars (it ignored it before, so earlier Nexto evals of macro policies
played without it).

## V2d mid-checkpoint 74841.2M, pushed for Gene's test (2026-12-04)

Gene (t468u, 10:41 AM ET): "Ok please push it as is now. I will test in game." Actor-only export
of live ckpt `exp_V2d/checkpoints/1796398174` (`cumulative_timesteps = 74841200000`) as
`checkpoints_to_test/v2d_74841M.bpk` (31,966,568 bytes, md5 `65974c93c3adc5eabc09fc9526bdff52`).
**Not promoted**; team_best stays TM13. The RLBot pack is unchanged; testing notes:
`checkpoints_to_test/v2d_74841M.md`. Mid-eval (CPU, dash macro + wheels on): vs TM13 (104 g)
1v1 79-25 (76.0%), 2v2 63-41 (60.6%), 3v3 68-36 (65.4%); vs V2c at launch (56 g) 30-26 (53.6%),
29-27 (51.8%), 24-31 (43.6%, 1 draw). The V2d trainer was not touched (actor.bpk copied off
the box; no file written on the tight EC2 disks).

## V2e build (2026-12-04): link trigger, net-chain pay, chain setters, roles

Built on `indococo-ppo-V2` on top of bc6e57e (V2e staged). Not launched yet in this note.
- In-step link trigger (`INDOCOCO_V2E_LINK_TRIGGER=1`): per-tick jump override in the RocketGPU tick and in the RLBot
  agent. Test `v2e_link_trigger_multi_link_burst_at_ts8`: scripted entry (jump @0, backward dodge @106, short jump @110,
  forward dodge @121; RocketGPU's version of the stock burst, whose short jump @108 lands flat here), then the ts8 policy
  holds "jump + forward": trigger on adds a low link at tick 133 (z 29.5, 739 -> 1239 uu/s), trigger off adds none.
  Limit: the backward entry has `has_jumped = true`, so the written `has_jumped = false` condition never places it.
- Chain reward: net high-water link pay above the entry speed, links x2, lone wavedash x0.5, no-dodge cost 0.01,
  regulator cap-only. Test `v2e_net_chain_backward_entry_must_earn_back`.
- Setters: chain_dash ground 0.05 / mixed 0.03 / mid_chain 0.02 / air 0.02, two_v_one 0.05; low_air_turn 0.12 -> 0.06,
  angled_slow_start 0.09 -> 0.06, defend_carry 0.06 -> 0.04, recovery 0.04 -> 0.03; sum 1.0.
- Roles: playmaking_bump 10 -> 660 (clearing credit, 55% of goal), `team.v2e_two_v_one_mult = 2.0`. Team spirit 1.0 -> 1.0.

## V2e + air dribble, resumed at 75,863.3M (2026-12-04)

Still the V2e run (`exp_V2e`, same obs width 348, same policy shape), resumed in place; no separate V2f.
Why: Emmett Johnson's 4:30 PM ET recommendation (restore aerial_defense and pre-goal replay to V2c levels, add an
air-dribble roof setter and a gated, goalward air-dribble carry term, keep `air_dribble_bump` off); Gene t482u ("yeah
lets do that"), t483u (air dribbling is our bread and butter: keep V2c-level capability, not Titan/Pulsar style; do not
over-tighten the cap or gate, keep the anti-farm gates) and t484u ("stop e, add that air dribble stuff, and resume e").

**Goal.** Get back to V2c's air-dribble rate. Aerial chain = the same car re-touching within 1 s, car z > 60, ball
> 300 uu (Chiefs' replay metric): V2c 1.12 per car-min (1v1 vs Galactus 2.09), V2d 0.68 (1v1 0.71). Chains are ~9-10
touches over ~2 s, ~55% end in a shot. **Target ~1.1 aerial chains per car-min.**

**Cutover.** A watcher waited for the V2e trainer to exit after saving its chunk checkpoint, then stopped only launcher
3176573 (exact PID). Stopped at ckpt `1796422160` = 75,863,300,000 steps (no steps lost). The mid-eval h2h for that
chunk (vs TM13) was cut off and is skipped. Relaunched 22:09:24 UTC (5:09 PM ET) in tmux `v2e2` with the same launcher
(`experiments/v2e_launch.sh`, same START_CK/V2B/OPP2_NAME) plus `TRAIN_TMPL=train_v2e_ad.toml REWARD_TMPL=v2e_ad.toml
B_RUN/BE_RUN=v2e2_bin/indococo-train` (CUDA build, md5 3f0c43d2..., also used for evals because the CPU build fails as
it did for V2e). KL anchor and spirit origin are unchanged (V2d 75,542.6M).

**Setters** (`train_v2e_ad.toml` vs `train_v2e.toml`, sum 1.0): aerial_defense 0.03 -> 0.05 and pre-goal replay
0.08 -> 0.10 (V2c values; +0.04 taken from low_air_turn 0.06 -> 0.02); new `air_dribble_roof` 0.04 (taken from
angled_slow_start 0.06 -> 0.02). Everything else is unchanged. `air_dribble_roof`: ball on or just above the roof
(z 132-175, -25..45 uu along the nose), car grounded (half) or rising (30-250 uu, vz 100-500, flip kept),
300-1100 uu/s within 25 deg of the nose, boost 40-100, x +-2600 / y +-3200, any yaw; the other team's car grounded and
goal-side 1500-3500 uu away.

**Reward** (`v2e_ad.toml`, individual, weight 1.0; off/not built in `v2.toml`/`v2e.toml`): `air_dribble_carry`
pays 1.5 x clamp(goalward ball speed / 800, 0, 1) per same-car aerial re-touch with the ball above 300 uu (first aerial
touch 0); breaks on landing, ball <= 300, contested or other-car touch; cap 15 per car per possession (a 10-touch V2c
chain = 13.5 fits; reset on an opponent touch or a goal); 0 within 250 uu of a side/back wall or the ceiling.
`air_dribble_bump` stays 0.

**Tests.** 6 unit tests in `air_dribble_carry.rs`, setter test `air_dribble_roof_ball_on_roof_grounded_or_rising`,
template test `v2e_ad_templates`; full lib suite 219 passed / 0 failed (default features). CPU h2h smoke with the new
binary + `v2e_ad.toml` (2v2, 4 games) rc 0.

**First metrics** (75,864-75,892M, ~10 min after relaunch): 59.9k steps/s, EV 0.85-0.88, no NaN/FATAL/panic;
`RewardShare/air_dribble_carry` 0.07% (nonzero on 0.4% of car-steps), `Setters/air_dribble_roof share` 2.5-4.9%.
Reward magnitude shares unchanged (goal 50%, playmaking_bump 17%, vel_ball_to_goal 15%, possession 6%).

**Risks / skipped.** Touch events are one per contact start per 8-tick step (fast re-touches within a step undercount).
The term may be too small to move behaviour (0.07%); judge by the aerial-chain rate on the next replay eval before
raising it. Root disk on EC2 is at the 20 GB guard. Torch-feature bin tests not run.

## V2e mid-checkpoint 79470.5M, pushed for Gene's test (2026-12-05)

Gene (t496u): "push the current model I wanna test it. Keep training it tho." Actor-only
export of live ckpt `exp_V2e/checkpoints/1796528061` (`cumulative_timesteps = 79470500000`)
as `checkpoints_to_test/v2e_79470M.bpk` (32,605,544 bytes, md5 `9512a355b4e2e805fcc07312e4d0c1b8`,
sha256 `82989503e3a387ca03145080994cd96a286da252dda0ac480d54fe905a047a46`). **Not promoted**;
team_best stays TM13. Testing notes: `checkpoints_to_test/v2e_79470M.md`. The pack already
auto-detects a 348-wide actor (V2e obs + link trigger, no flags). Linux `indococo-rlbot`
was already rebuilt for 348; the Windows `.exe` is rebuilt in the same commit so a
Windows RLBot GUI load works. Mid-eval (CPU, dash macro + wheels on): vs TM13 (104 g)
1v1 95-9 (91.3%), 2v2 94-10 (90.4%), 3v3 84-20 (80.8%); vs V2d (104 g) 73-31 (70.2%),
87-17 (83.7%), 72-32 (69.2%). Linux `--selftest` 1/2/3 on this file: actor input 348,
finite V2e-shaped obs, forward pass OK. The V2e trainer was not touched (actor.bpk
copied off the box; no file written on the tight EC2 disks).

## V2f: windowed link trigger, smoke then full run from V2d 75,542.6M (2026-12-06)

Emmett Johnson's V2f plan; the group reviewed the smoke result before the long run, then Gene approved the full run
once every gate passed. Code: d0841de (trigger, flip metrics, configs, launcher), d9e96b9 (Galactus 1v1 mid-eval),
3aa3a65 (deploy-r4), b260aa4 (Linux + Windows `indococo-rlbot` rebuilt at 3aa3a65).

**Trigger.** Armed only for 36 ticks (0.3 s) after a dash landing (RocketGPU `StepEnvPreTickCar`, mirrored in
`dash_macro::link_jump` and the RLBot agent's `LinkWindow`). Outside the window the policy's raw controls go through.
Inside it, a press with `has_jumped` and the flip still available goes through as is; otherwise the old link rule
applies; a press whose window never opens before the step ends is dropped. The trigger only changes the jump bit
(pitch/yaw/roll are never touched; the smoke trace shows 0 rows where they differ).

**Config vs V2e (`v2e_ad.toml` / `train_v2e_ad.toml`).** Reward: `chain_dash` 40 -> 80, `v2e_wavedash_scale` 0.375
(75% of V2d's base), flat link bonus 0.5 per 2nd+ link, cap 6 per chain, min gain +50 uu/s, start < 1600, < 2200 at the
link, clawback when the chain ends > 200 uu/s below entry, no-dodge cost only inside an armed window. `air_dribble_carry`
(weight 1.0, 1.5 per re-touch, ball > 300, cap 15, wall margin 250) unchanged. Setters: mid_chain 0.02 -> 0.10 (chain
total 0.12 -> 0.20), low_air_turn 0.02 -> 0 and low_boost_live 0.05 -> 0; everything else unchanged. Raw weights sum to
1.01 (only 0.07 was available in those two setters), so effective shares are weight / 1.01. Opponents unchanged:
chance 0.50, past versions weight 1.0, TM3_final 0.20, TM13 0.30. KL anchor (V2d actor) 0.1 held until +0.5B steps,
then half-life 200M. Warm start: `widen-v2e` 270 -> 348, new columns zero (actor and critic first layers exact, logit and
value diff 0.0), same obs dropout / noise as V2e (0.05 / 0.05 defaults). Critic-only warm-up for the first 20M steps.

**Smoke (`exp_V2f_smoke`, 75,542.6M -> 75,612.8M, 70.2M steps).** kl_anchor 0 during the warm-up, 0.0013-0.0035 after;
~60k steps/s. V2d flip baseline (V2d vs TM13, normal controls, 104 games) vs V2f smoke (vs TM13):
dodges/car-min 1v1 16.09 / 17.50, 2v2 14.48 / 14.76, 3v3 14.95 / 14.62 (gate ratio 1.03, need >= 0.70);
kickoff flip rate 1.00 / 1.00, 0.51 / 0.54, 0.47 / 0.47; half-flips 0.09 / 0.00, 0.11 / 0.24, 0.26 / 0.15;
chain dashes 0.12 / 0.13, 0.06 / 0.01, 0.03 / 0.03. Win rate vs TM13 83.7 / 57.7 / 49.0% (V2d 73.1 / 56.7 / 58.7%);
vs V2d 62.5 / 52.9 / 50.0%. Galactus (Rust port, sim, 104 games 1v1): V2f smoke 27-77 (26.0%), dodges 15.4/min,
kickoff flips 104/104; V2d 30-74 (28.8%), 16.2/min, 104/104. Trace: `/workspace/replay-analysis/v2f_smoke/`.

**Full run.** `exp_V2f` (nvme, symlinked), tmux `v2f`, `v2f_bin/full.sh`, started 07:50 UTC from V2d 75,542.6M,
5B steps; the V2d flip baseline was copied from the smoke run (same binary and checkpoint).
Stopped at ~08:02 UTC (2026-12-06 ~3:02 AM ET; last train.log write 08:01) after Chiefs' review of the smoke trace: inside the window, on flat ground
with 4 wheels down and a flip available, the trigger zeroed the jump press (53 ticks, always 1 -> 0, never a dodge),
so V2d's follow-up dashes after a landing were eaten. Killed by PID (launcher, `full.sh`; the trainer exited with
them), GPU idle; `exp_V2f` is kept but not resumed.

## V2f2: "delay, never drop" link trigger, smoke from V2d 75,542.6M (2026-12-06)

**Trigger change.** Inside the armed window a jump + direction press (no `has_jumped`-with-flip pass-through) waits at
most 2 physics ticks (`kV2fPressHoldTicks`, counted from the raw 0 -> 1 edge, `v2f_raw_age`) for the car to be
link-ready (< 3 wheels, `has_jumped = false`, flip available, z < 150). Link-ready -> link dodge; still not ready after
2 ticks -> the raw press goes out (normal jump, or dodge, as in V2d). A press held from before the window stays held.
Host presses start on tick 0 or 1 of the 8-tick step (1-tick release), so a wait ends by tick 3 and never at a step's
end. The no-dodge cost now needs the raw press to fail too (`V2eStep::armed_press_failed`: an armed press in the step
and no armed rising edge reached the physics). Same rule in `dash_macro::link_jump(.., press_age)` (h2h / parity) and
the RLBot agent (`PressAge`), deploy-r5. Everything else (rewards, setters, opponents, KL anchor, launcher, gates) is
V2f's.

**Smoke (`exp_V2f2_smoke`, 75,542.6M -> 75,612.8M, 70.2M steps, dodge gate ratio 1.027).** vs TM13 1v1 / 2v2 / 3v3: win
rate 77.9 / 66.3 / 76.9%, dodges/car-min 16.64 / 15.44 / 14.68, kickoff flip rate 1.00 / 0.54 / 0.46, half-flips 0.09 /
0.15 / 0.16, chain dashes 0.117 / 0.044 / 0.039. vs V2d: 48.1 / 49.0 / 43.3%, dodges 16.13 / 14.91 / 14.94. Galactus
1v1 (old, unseeded eval; see below): 28-76. Trace (`/workspace/replay-analysis/v2f2_smoke/`, 1800 decisions vs V2d,
`window_stats.py`): armed jump 1 -> 0 ticks 4 (V2f: 53), at a step's end 0 (V2f: 12), steps ending zeroed 0 (V2f: 12);
both presses were fresh ticks 0 / 1 that waited 2 ticks, then jumped. Follow-up dodges inside 36 ticks of a dash
landing: V2f2 2 (both a jump then an air dodge at age 30, 0 wheels; 25 landings), V2d side 1 (32 landings); the first V2f smoke
had 0 for the trained side and 4 for its V2d side.

**Link metric (eval only).** `links_trigger_per_car_min_{a,b}` / `links_raw_per_car_min_{a,b}` in h2h and galactus-h2h
(README "V2f windowed link trigger"). A link is a jump + direction press that reaches the physics as a rising edge from a
link-ready pose (< 3 wheels, no jump used, z < 150) within 36 ticks of a dash landing. Trigger = the link rule released
a press that had waited >= 1 tick; raw = it went straight through (armed or not). Not links: the 2-tick fallback jump from
4 wheels, and a dodge after a jump (t=2648: 0 wheels, `has_jumped`) even while armed. The chain reward's link needs the
dodge to start in floor pose (`is_link = v.active && s.floor_pose && gap <= link_window`, `floor_pose` = >= 1 floor wheel at the
dodge tick); it never reads the armed flag (test `v2f2_air_dodge_after_a_jump_inside_the_window_is_not_a_link`).

**Eval seeding.** h2h games (vs TM13 / V2d, 104 games, 3% random actions per decision from the worker seed) are
all distinct: 104 / 104 unique full trajectories in both. `galactus-h2h` was not: both sides greedy, no noise, spawn
OS-random, jitter off. Measured with `TRAJ_DUMP` (104 games, 8 workers, smoke checkpoint): old eval = 10 distinct kickoff
states, 51 distinct first-30-step prefixes (games later diverge through engine noise, so full trajectories were unique),
34-70 W-L, 16.0 dodges/car-min; seeded eval = 104 distinct kickoff states and 104 distinct first-30-step prefixes, 20-84
W-L, 19.3 dodges/car-min (the jitter and 3% noise cost the candidate wins against a greedy Galactus). The seeded eval is
reproducible: two runs gave 104 / 104 identical trajectories. Galactus numbers from the old eval (V2f / V2f2 smoke, V2d
baseline) are not comparable with the seeded ones; the V2f2 full run computes its own V2d baseline with the new eval.
Link metric on that Galactus eval (candidate, per car-minute): trigger 0.00, raw 0.22 (old eval: 0.00 / 0.14).

**Full run.** `exp_V2f2` (nvme, symlinked), tmux `v2f2`, `v2f2_bin/full.sh` (same launcher and settings as V2f), started
10:36 UTC (5:36 AM ET) from V2d 75,542.6M, 5B steps; first the launcher computes the V2d baseline with the new eval.

## V2f2 mid-checkpoint 77065.7M, pushed for Gene's test (2026-12-06)

Gene (t510u): "push most recent model. IM going to check it runs correctly before I go to sleep tonight."
Actor-only export of live ckpt `exp_V2f2/checkpoints/1796611148` (`cumulative_timesteps = 77065700000`)
as `checkpoints_to_test/v2f2_77065M.bpk` (32,605,544 bytes, md5 `b637ee5a94d675f9b56a77fe43907496`,
sha256 `a91c2579c693c8fad2de11d89c43be743fb00c8995f2a7764da543e3ab675a37`). **Not promoted**;
team_best stays TM13. Testing notes: `checkpoints_to_test/v2f2_77065M.md`. The pack binaries
already on this branch are deploy-r5 (source `15ac93b`, binaries `9fe5217`): a 348-wide actor
auto-detects V2e obs and the V2f2 2-tick never-drop link trigger, with no flags. Mid-eval
(CPU, dash macro + wheels on): vs TM13 (104 g) 1v1 78-26 (75.0%), 2v2 70-34 (67.3%),
3v3 61-43 (58.7%); vs V2d (104 g) 54-50 (51.9%), 51-53 (49.0%), 52-51 with 1 draw
(50.5% decisive); vs Galactus (sim, 104 g 1v1) 31-73 (29.8%), V2d baseline 22-82.
Dodges vs TM13: 18.3 / 14.7 / 14.4 per car-min. Linux `--selftest` 1/2/3 on this file:
`actor input 348`, `dash_macro true`, `obs_wheels true`, `build 15ac93b@20261206T0824Z deploy-r5`,
forward pass OK. The V2f2 trainer was not touched (actor.bpk copied off the box; no file
written on the tight EC2 disks).

### 2026-12-07: V2f2 in-game dash audit, replay-proxy h2h counter

V2f2 77065.7M (348 wide) barely wavedashes vs GalactusV2 in Rocket League (replay proxy 0.73 floor dashes/min, 0 links).
Audit (box, `/workspace/replay-analysis/v2f2_ingame/findings.md`): the deploy V2e columns (shadow RocketSim wheel
contacts, suspension, normal, flip_time) match RocketGPU on the same states (wheel bits mean|d| <= 0.0015, suspension
0.008) and read Chiefs' 7 replay landings with <= 1 tick lag. `--parity 600` (vendor RocketSim, now prints the proxy):
replay-proxy floor dashes/min, trainer-driven vs RLBot agent (1 pkt / 2 pkts per frame): V2d 5.0 / 4.1 / 3.4,
V2f2 4.7 / 3.0 / 3.8; links 0.2-0.9/min for both. The deploy path does not suppress V2f2's dashes in sim. h2h
`wavedashes` / `chain_dashes` now count the replay proxy (`ReplayProxyDash`), so earlier mid.jsonl values (old,
looser detector) are not comparable. Next run: V2d inputs (270 wide), from V2d.

## V2g: Galactus defence drills, chain_seed, Stage 0 (built 2026-12-07, NOT launched)

Plan: Emmett Johnson (drills, Stage 0 gate, guardrails); start V2d `v2d_74841M` (270 wide), V2e obs and the link trigger
off, as deploy runs 270-wide models. Code / configs: README "V2g", `experiments/{train_v2g,v2g}.toml`,
`experiments/v2g_launch.sh` (refuses to start without `STAGE0_OK=1`).

**Config vs V2f2.** Setters: ground 0.03, mixed 0.01, mid_chain 0.04, air chain 0.02, new `chain_seed` 0.10 (chain
total 0.20); `galactus_drill` musty and double_tap, weight 0 in self-play, 0.07 each vs past / TM13 / TM3_final.
Reward: `chain_dash` 80, link bonus 1.0, cap 6, clawback 200, `setter_scale.galactus_drill.chain_dash = 0` (no dash pay
in drills); drill bonus: touch before the attack hit, goal-side at the hit. Launcher guardrails every 0.5B: dodges
>= 0.70x and kickoff flips >= 0.8x the V2d baseline, h2h vs V2d >= 45%, `RewardShare/chain_dash` <= 3%; two failures
halve the chain setter weights. Mid-eval adds the drill evals and proxy links per dash / per car-min.

**Stage 0 (RocketGPU compat arena, deploy macro: 1-tick release, trigger off; 1500 Titan seeds, 1400 uu/s+).** Links
per armed landing: Alternate 0.000 (3027 landings, landing -> dodge p50 30 ticks), Cycle3 0.000 (proxy dashes 95,
proxy links 95), Hold 0.000 (landing -> dodge 6-7 ticks, but the next dodge is not a wavedash), Oracle 0.000. Trigger
on: all 0.000. Per-tick greedy controller (24 configs x 100 seeds): best 0.015 links per armed landing, longest chain 1.
A held-press re-edge (jump plan 1-3 ticks) gave 0.000-0.008 and was dropped (no macro or deploy change).
**G0 (>= 0.7, median gap <= 24 ticks, >= 4 links from 1400) fails everywhere.** Two seed bugs found on the way and
fixed in `chain_seed` / `galactus_drill`: RocketGPU's `refresh_car_contacts` is a no-op and `CarState::DEFAULT` reads
as on the ground (a seeded press became a ground jump); `has_flipped = true` turned the press into a double jump.

**V2d 74841M baseline vs TM13 (ReplayProxyDash counter, f7ae752; 112 games each, V2E off).**

| | 1v1 | 2v2 | 3v3 |
|---|---|---|---|
| wins-losses | 85-27 | 64-48 | 68-44 |
| dodges / car-min | 18.58 | 15.22 | 15.37 |
| kickoff flip rate | 0.991 | 0.522 | 0.435 |
| proxy dashes / car-min | 3.42 | 7.34 | 9.05 |
| proxy chains / car-min | 0.287 | 0.355 | 0.287 |
| half-flips / car-min | 0.032 | 0.112 | 0.176 |

**Drill smoke (`indococo-train galactus-drill`, 400 episodes per set, Galactus port after 1 s).**

| | concede | touch first | save | timeout | goal-side at hit | jump/aerial before hit | attacker hit |
|---|---|---|---|---|---|---|---|
| musty, V2f2 1796619237 | 0.463 | 0.010 | 0.120 | 0.417 | 0.830 | 0.635 | 0.948 |
| musty, V2d 74841M | 0.463 | 0.022 | 0.128 | 0.410 | 0.787 | 0.637 | 0.927 |
| double tap, V2f2 | 0.575 | 0.115 | 0.193 | 0.233 | 0.403 | 0.542 | 0.655 |
| double tap, V2d | 0.555 | 0.100 | 0.217 | 0.228 | 0.403 | 0.515 | 0.637 |

Clears: 0 in every run. Port validation (passive defender, 304 episodes): concede port / full playback, musty 0.592 /
0.526, double tap 0.697 / 0.589; attack hit minus recorded hit p50 +0.10 s (musty, 60% within 0.15 s) and +0.03 s
(double tap, 78%) for the port, +0.03 / 0.00 s for the playback. Throughput (CPU, 8 envs): 2.9k env steps/s with the
port, 3.2k with playback (port ~10-15% per drill step; drills are ~6% of episode starts: 0.14 of 1.15 setter weight in the 50% frozen-opponent games, ~4 s each).

## V2g Stage 0 redo: scorer fix, dodge-only Titan link seeds (2026-12-07, ~02:00-03:00 ET)

**What was wrong with the first Stage 0 (all 0.000).**
1. *Scorer.* It armed the link window on ANY landing after a dodge (including 0.6 s floats) and counted a link only if
   the next dodge itself landed within 30 ticks. Chiefs' `ReplayProxyDash` (the h2h counter) arms only on a dash
   (dodge -> floor <= 0.25 s) and counts any dodge within 0.3 s of it. Cycle3's 95 proxy links were proxy dashes followed
   by a ground hop + dodge (jump held 8 ticks, dodge at z ~45, then a 0.5 s float): links by the proxy, not by the
   strict rule. Fixed: `Truth` + `score` arm on dash landings and count proxy-rule links, and report "wavedash links"
   (the link also lands as a dash) separately.
2. *Seeds.* The `titan_land` seeds were nose-down only (the replay roll was dropped) and spawned on the floor with
   `has_flipped`; RocketGPU state sets read contacts from the written flags (`refresh_car_contacts` is a no-op). Fixed
   to a falling spawn first (Emmett): it lands at tick ~7 and then settles on four wheels for good, so the link pose
   (< 3 wheels, flags clear) never appears and Oracle never presses (tick trace below).
3. *Controller model.* Chiefs (`titan_link_controls.md`): a Titan link is dodge-only (no jump in 98.9% of 11,995 links),
   from a rocked two-wheel pose (z 26-30, |roll| ~17 deg). New seeds: Chiefs' link `land` / `pre` rows with the full
   orientation; after one tick 1256 / 1488 `pre` seeds and 757 / 1488 `land` seeds sit on 2 wheels, 3 / 30 on 4.

**Tick trace, one Oracle attempt** (`pre` seed 0, TickOracle; `trace3.log` on EC2): t0 z 29.3, 2 wheels, flags clear ->
t1 dodge (dodge-only link) -> t7 lands (3 wheels, flags reset) -> t11 rocks back to 2 wheels -> t12 second dodge-only
link (5 ticks after landing) -> the car does NOT skid: with 2 wheels still in contact vz climbs +7 -> +357 uu/s over
16 ticks and it flies to z 133 (dodge torque pivoting it on the front wheels), so that link is not a dash and the chain
ends. That launch is where most chains break.

**Cross-check on V2d self-play** (`chain-crosscheck`, v2d_74841M vs itself, 40 kickoff episodes per mode, per-tick
`Truth` vs per-step proxy): 1v1 proxy 7 links / 118 dashes (0.20 links/car-min), truth 13 links (0.37/car-min), 7 / 7
proxy links matched by a truth link; 2v2 proxy 36 links (0.36/car-min), truth 41 (0.41/car-min), 33 / 36 matched. Wavedash
links only 1 / 13 and 4 / 41: V2d's "chains" are single links (dash, then any dodge ~30 ticks later). Chained links
(gap counted) 1 per mode.

**Stage 0 after the fix** (1488 seeds per row set, 3 s, deploy macro, trigger off; "links" = proxy rule, "wd" = wavedash
links, per armed landing; median gap in ticks; chain = median longest chain at 1400 uu/s; G0 FAIL for all):

| seeds | schedule | links | wd | gap | chain | best |
|---|---|---|---|---|---|---|
| pre | Alternate | 1.000 | 0.422 | 16 | 2 | 4 |
| pre | Cycle3 | 0.997 | 0.247 | 33 | 1 | 4 |
| pre | Hold | 0.875 | 0.436 | 17 | 1 | 4 |
| pre | Oracle (ts8) | 0.861 | 0.451 | 16 | 2 | 3 |
| pre | TickOracle (120 Hz) | 0.878 | 0.472 | 10 | 2 | 4 |
| land | Alternate | 1.000 | 0.204 | 16 | 1 | 4 |
| land | Cycle3 | 0.998 | 0.329 | 24 | 1 | 4 |
| land | Hold | 0.937 | 0.214 | 17 | 1 | 3 |
| land | Oracle (ts8) | 0.884 | 0.362 | 16 | 1 | 3 |
| land | TickOracle (120 Hz) | 0.906 | 0.395 | 10 | 1 | 3 |

Directions are the seed's next-dodge torque (roll sign flipped each dodge). Forced directions, TickOracle pre / land:
forward wd 0.25 / 0.11, forward-diagonal 0.35 / 0.25, side 0.55 / 0.57 (links 0.67 / 0.73, best chain 4). Kernel trigger on
(V2f2 rule): identical to off within 0.01. Proxy at 8-tick sampling sees only 10-25% of the tick-truth dash landings in
these chains (short landings between 2-wheel rocks), so per-step h2h chain counts undercount Titan-style chains.

**Reading.** The ts8 deploy macro is not the limit: Oracle (press at steps that start in the link pose; a fresh press is a
tick-0 rising edge) gets 95-98% of TickOracle, and the trigger adds nothing. The limit is the RocketGPU response to a
dodge-only flip from the two-wheel pose: about half the link dodges launch the car instead of skidding into a dash, so
chains stop at 1-2. G0 (median chain >= 4) fails for every schedule including the 120 Hz bound.

**Same TickOracle on CPU RocketSim** (`chain_stage0::cpu`, `rocketsim_cpu` v3 port, same seeds / truth / scorer):
pre links 0.878, wavedash 0.472, gap 10, median chain 2 (best 4); land links 0.910, wavedash 0.389, gap 10, median chain 1
(best 3). Within 0.01 of RocketGPU, so the dodge launch from the two-wheel pose is RocketSim physics, not a RocketGPU
artifact. Whether the real game launches the same way is open (Titan chains say it does not, or Titan steers around it).

## V2g launch (2026-12-07, Emmett approved from the smoke)

**Run.** `/home/ubuntu/ippo_runs/exp_V2g` (-> `/opt/dlami/nvme/v2/exp_V2g`), tmux `v2g`, `v2g_bin/full.sh`: from the
v2d_74841M actor + exp_V2d 74750000000 critic (`v2g_init/v2d_74841M_c74750`; stats.toml from exp_V2d 1796411094 with the
timesteps reset: a timesteps-only stats.toml fails to load), 5B steps, mid-eval every 100M, guardrails + chain gates every
0.5B, STAGE0_OK=1. Binaries `v2g_bin/indococo-train` (cuda, md5 b0df944a) and `indococo-train-eval-full` (cpu, 52fc515b);
launcher / templates frozen in `v2g_full_src`. V2d baseline (`logs/v2d_flip_baseline.json`) copied from the smoke.

**Training drills use the playback attacker.** With the Rust Galactus port as attacker, collection fell to 4-6k SPS
(iterations with drill envs: 37-64 s env-step time vs 4 s; the port's CPU ball prediction + forward per step per drill
env on the rgpu batch backend). `attacker = "playback"` (Chiefs' path through the hit, then the frozen opponent) runs
27-38k on drill iterations, 51k mean over the smoke (V2f2 ~57k). The mid-eval drill eval still uses the port.

**Smoke** (`exp_V2g_smoke`, 74841.2M -> 74911.4M incl. the 20M critic-only warm-up; 235 iterations): no non-finite
metrics; policy magnitude 0 through the warm-up, then ~0.009; drills 6.0% of episodes (3% each), chain_seed 9.6%,
chain_dash 9.5%; RewardShare/chain_dash 0.014 (guard <= 0.03). Mid-eval at 74911.4M vs TM13 1v1 / 2v2 / 3v3: 81-23 /
62-42 / 64-40; vs V2d 52-52 / 56-48 / 53-51; Galactus 1v1 20-84; drills musty concede 0.66 (V2d 0.595), double tap
0.60 (0.54). Guardrail check on that row: ok (dodges 1.01x, kickoff flips 1.04x, vs V2d 0.516, chain share 0.017).

**Per-tick link counter, V2d 74841M re-baseline** (vs TM13, 104 games per mode, side A): tick links/car-min 0.283 /
0.401 / 0.359 (proxy 0.213 / 0.296 / 0.263), links per dash 0.105 / 0.055 / 0.041, mean chain length 1.10 / 1.06 / 1.04
dodges. Tick dashes ~= proxy dashes in real play (2.7 / 7.3 / 8.7 vs 2.5 / 7.5 / 9.1). Clean-landing rate by direction
(3v3): fwd 0.89, fwd_diag 0.26, side 0.04, back 0.01; V2d dodges mostly forward.

**Press-delay sweep** (`delay_sweep`, 400 `pre` seeds, oracle presses with handbrake / throttle 0): every mid-chain
press has 2 wheels down (never 0). Pop-off (max z > 40 in 12 ticks) 0.55 at 0 ticks after landing, 0.63-0.77 at 2-12,
0.43-0.54 at 18-24; same when timed from the first < 3-wheel tick or limited to 1-2 wheels. No clean window: vz at the
press goes from +19 (rebounding) to -18 at 24 ticks and |roll| stays 7-12 deg (Titan 17.5), roll rate 4.0 -> 1.5.

**Pop-off, policy links** (`popoff`, init policy, 60 episodes per setter, 1v1 + 2v2): seeded links 0 / 46 popped,
natural links 2 / 35; rocked-pose non-link dodges 0.5-4%. The policy's links press at z ~26, |roll| ~18 deg, vz -20 to
-50, nose-down 1-8 deg: the oracle's pop-off does not carry over to the policy. chain_seed spawn pose (cars 0 / 1) after
1-3 ticks: z 27.6, |roll| 12 deg, nose-down 10 deg, vz -9..+9, roll rate 3.4-3.9; wheels 2 for 50-86%, 3 for 12-48%.
Seeded ~= natural, so the spawns ship unchanged (Emmett's rule).

## V2g dodge split (2026-12-07, Chiefs' request after the first mid)

Offline: `indococo-train h2h` with `dodge_split.rs` (binary `/opt/dlami/nvme/v2/v2g_analysis_bin/indococo-train-ana3`, built in
`v2g_ana/`, CPU, taskset to 8 cores at nice 19; the live run, `v2g_bin` and the launcher untouched). V2g ckpt 1796633765
(74,961.5M) and V2d v2d_74841M vs TM13, side A, same env as the mid-eval; 1000 / 600 / 400 games for 1v1 / 2v2 / 3v3 per
checkpoint. Tables and raw h2h JSON: `docs/dodge_split/`. A = pose before the press is floor pose (>= 2 wheels or z < 40,
up.z > 0.7) and a floor landing <= 72 ticks earlier; B = every other dodge below z 150.

Findings (V2g; V2d is within noise of it):
- 1v1: A is only 108 of 4414 dodges (2.4%); B is 97.6%, 89% of it airborne jump flips (z ~75, vz +240, 0 wheels), and the 58-60%
  forward-diagonal share with ~6% landed lives in B (60% fwd-diag, 6.3% landed). A fwd-diag is 39%, landed 76%.
- Of V2g's 98 counter links, 28 are A (two-wheel, dodge-only, Titan-like) and
  70 are B jump-dodges (z 58, vz +257, 0 wheels, pop-off 100%). In 2v2 / 3v3: 34 of 268 / 54 of 312 links are A.
- A links pop off (max z > 40 before landing) 32% / 53% / 54% in 1v1 / 2v2 / 3v3 (n 28 / 34 / 54), vs Titan 5.5% (all links), 0.27% mid-chain.
- Press |roll| p50 in A 4-6.5 deg (Titan 17.5), V2d 4-10.
Caveat: pop12 is 12 physics ticks (0.1 s); Titan's numbers use 12 frames at 30 Hz (= 48 ticks, `pop48`).

## V2g A links, hop pay, V2g2 staging (2026-12-07, Emmett's next steps)

**A-link counter** (`dodge_split.rs`, analysis / V2g2 eval binaries; old tick-link counter kept beside it). A link = a
bucket-A dodge (floor pose within 0.60 s of a floor landing) with no jump since that landing. Bug found and fixed while
building it: RocketSim raises `has_jumped` together with `has_flipped` on the press tick of a rock (2-wheel, no jump)
dodge, so a jump is a `has_jumped` edge on a tick without a dodge start (421a7ac). A chain = armed landing of a non-A-link
dodge, extended by each A link whose landing re-arms; mean length = (starts + links) / starts.

V2d v2d_74841M re-baseline vs TM13 (side A, 1000 / 600 / 400 games, `v2g_ana/out5/`, first row of
`exp_V2g/logs/alinks.jsonl`):

| mode | games | win | A links | A links / car-min | A-chain starts | mean A-chain len | hist 1,2,3,4,5 | old tick links / car-min |
|---|---|---|---|---|---|---|---|---|
| 1v1 | 1000 | 0.769 | 36 | 0.125 | 875 | 1.033 | 850, 21, 4, 0, 0 | 0.322 |
| 2v2 | 600 | 0.662 | 76 | 0.108 | 5217 | 1.010 | 5177, 33, 4, 2, 1 | 0.381 |
| 3v3 | 400 | 0.605 | 107 | 0.120 | 7778 | 1.009 | 7714, 55, 9, 0, 0 | 0.373 |
| pooled | | | 219 | **0.116** | 13870 | 1.011 | | |

Gates (watcher, pooled over modes): +0.5B A links/car-min >= 2x = 0.232; +1B >= 3x = 0.349 and mean A-chain >= 1.5.
V2g 75,161.9M (watcher, 8 threads): pooled 0.083 (0.72x V2d), mean A-chain 1.008; a 4-thread rerun of the same
checkpoint gave 0.096 / 0.119 / 0.101 per mode (noise at these counts is ~±20%).

**Hop pay** (`INDOCOCO_HOP_PAY=1`: the run's chain_dash tracker per tick on the trace; a link "jumped" if a ground jump
came after its floor landing). Tracker links (V2g chain_dash, 0.3 s window) and how many had a jump since the landing:

| ckpt | mode | tracker links | jumped | jumped paid | pay jumped | no-jump paid | pay no-jump |
|---|---|---|---|---|---|---|---|
| V2d 74841M | 1v1 / 2v2 / 3v3 | 88 / 306 / 521 | 1 / 1 / 2 | 1 / 1 / 2 | 1.00 / 1.00 / 1.18 | 47 / 123 / 181 | 36.5 / 78.3 / 113.7 |
| V2g 75161.9M | 1v1 / 2v2 / 3v3 | 78 / 258 / 585 | 0 / 0 / 2 | 0 / 0 / 2 | 0 / 0 / 1.58 | 44 / 99 / 204 | 31.8 / 64.0 / 121.1 |

So jump-then-dodge hops get ~1% of chain link pay (0.4% of links). Real-sim test `chain_stage0::hop_physics`
(`INDOCOCO_V2E_CHAIN=1 cargo test --release --features train,ripple --lib chain_stage0::hop_physics -- --nocapture`):
a car at 1000 uu/s jumps and presses jump + forward 2-8 ticks later (1-7 release ticks), three hops in a row, 6 ticks
after each floor landing: the 1- and 2-release-tick presses do not dodge at all (>= 3 wheels still down for 5 ticks after
the jump); every dodge that does start is airborne (0 floor wheels): 0 tracker links, 0 pay, 0 bonus in every case.
Control: Titan `land` seeds re-dodged from 2 wheels, no jump: 1341 links, pay 369.3 (V2g) / 300.3 (V2g2 with the z-40
hold). **Decision: no (3a)**. The first (3a) draft read decision-end `has_jumped` and was dropped: rock dodges set it, so
it refused real links (1341 -> 352 links in the control; 6-18 of the real tracker links per mode had it set at the end).

**V2g2 staged** (`experiments/v2g2.toml`, `train_v2g2.toml`, `v2g2_launch.sh`; `v2g_launch.sh` gains `ORIGIN`,
`ANCHOR_CK`, `BASE_SRC`, defaults = V2g). (3b) `v2g2_bonus_max_z = 40`: the 2nd+ link flat bonus settles only at a floor
landing / floor-pose dodge with decision-end z <= 40 since the link's dodge (unit test
`v2g2_bonus_held_until_down_without_pop`). Link pay window 0.3 s, everything else V2g. Source `/opt/dlami/nvme/v2/v2g2_src`
(= repo), binaries `/opt/dlami/nvme/v2/v2g2_bin/indococo-train` (cuda, md5 dda0453b) and `indococo-train-eval` (cpu,
fd2eeb5c).

## V2g +0.5B gate and V2g2 launch (2026-12-07, Emmett's decision rules)

V2g mid row and checkpoint at 75,362.3M (ckpt `1796644160`, +0.521B on V2g's clock, mid written 06:53 AM ET).
A-link watcher row at 07:01 AM ET. V2g stopped by exact PIDs (launcher 205747, then trainer 296003) at 07:07 AM ET;
checkpoints kept (latest `1796644160` and previous `1796641673`).

**A-link gate** (A-only 0.60 s counter, watcher vs TM13, 1000 / 600 / 400 games). V2d baseline pooled 0.116 / car-min
(per mode 0.125 / 0.108 / 0.120), mean A-chain 1.011. V2g 75,362.3M:

| mode | games | A links | A links / car-min | mean A-chain | old tick links / car-min | hop links (jumped paid) | hop pay no-jump |
|---|---|---|---|---|---|---|---|
| 1v1 | 1000 | 34 | 0.119 | 1.029 | 0.337 | 103 (0) | 27.4 |
| 2v2 | 600 | 67 | 0.111 | 1.010 | 0.448 | 240 (1) | 73.2 |
| 3v3 | 400 | 109 | 0.119 | 1.011 | 0.408 | 478 (2) | 109.1 |
| pooled | | 210 | **0.1164 (1.00x V2d)** | 1.012 | | | |

Gate (+0.5B needs >= 2x V2d = 0.232): **fail, flat**. Earlier V2g 75,161.9M was 0.72x, 75,262.1M was 0.95x. Mean A-chain
stayed 1.01 (the +1B length gate is not in play). Emmett rule 2 "if flat" additions applied (press-pose filter + roll
shift, chain_seed 0.15).

**Pooled h2h guardrail** (last three mids, 104 games/mode/mid, 312 games/mode): vs-V2d win_rate_decisive 1v1 0.561
(0.596 / 0.538 / 0.548), 2v2 0.471 (0.529 / 0.413 / 0.471), 3v3 0.526 (0.577 / 0.510 / 0.490). Fails only under 45%:
**pass**. Launcher log at 75,362.3M: ok dodges 0.962 (per mode 0.910 / 0.973 / 1.015 vs the V2d flip baseline), kickoff
flips 1.031 (1.000 / 1.065 / 1.065), vs_v2d 0.503 (that mid only), chain_share 0.0168.

**Hop pay / (3a).** Jump-then-dodge sim (`chain_stage0::hop_physics`, 1/2/3-tick presses, three hops): 1- and 2-tick
presses never dodge (wheels still down); a dodge at 4+ ticks starts with 0 floor wheels; 0 links and 0 pay in every
case. **No (3a) no-jump-since-landing pay rule.** Empirical: at 75,262.1M, 6 of 829 tracker links had a ground jump
(3 of 483 paid in 3v3, pay 2.9 of ~187); at 75,362.3M, 3 jumped paid of 821 links. `hop_pay_nojump` (95.2 at 75,262.1M
3v3) is chain-link pay to tracker links with no ground jump — almost all of them are not A links. by_split (ana6, 75,262.1M
3v3): 530 tracker links = 32 A_link (pay 14.2) + 1 A_jumped (1.0) + 12 B (1.07) + 485 "none" (pay 97.6). "none" means
the arena saw no `has_flipped` rise within ±1 tick (usually 3-4 floor wheels at the "dodge"). Cause: the tracker's
per-tick rule "or flip_time drops while has_flipped was off" misfires when flip_time keeps running after the dodge's
landing (trace: ft 0.517 → 0.75 on 4 wheels, hf=0) and wraps ~0.65 s later, counting a phantom dodge and a phantom
link inside the window. **Fix in V2g2 (detector bug, not a new bonus): `v2g2_tick_flip_rise_only`.** Re-measure at
75,362.3M vs TM13, 200 games, v2g2 eval binary: V2g rewards 3v3 249 "none" links pay 46.7 + 11 A_link pay 4.9; with the
fix, 0 "none" and 6 A_link pay 3.52.

**Defense drills** at ckpt 1796644160 and V2d 74841M, v2g2 eval binary, 400 eps, playback and Galactus-port attackers.

Touch-bonus fire (touch-first). Training metrics on the +0.5B chunk (playback attacker, last 334 iters): musty 0.105,
double_tap 0.123, both above ~5%, so **drill offsets were not changed**. Dedicated 400-ep eval was lower for musty
(playback 0.022 / port 0.025; V2d 0.045 / 0.030) and mid-eval port musty touch-first was 0.02; double_tap 400-ep was
0.102 / 0.150 (V2d 0.098 / 0.133), mid 0.14. Flag: training musty fire disagrees with the 400-ep playback number; offsets
followed the training series. Musty mid concede 0.62 (>= V2d 0.595); 400-ep musty concede V2g 0.620 / 0.623 vs V2d
0.645 / 0.610.

Double-tap mid concede fell back to 0.515 (from 0.635 at 75,262.1M), not above V2d's 0.54. 400-ep concede: playback
V2g 0.507 vs V2d 0.482, port V2g 0.487 vs V2d 0.552. Rebound window (backboard hit → Galactus's second touch; defender
airborne if z>100) anyway, 400 eps:

| attacker | rebound window | 2nd touch | def airborne (V2g / V2d) | def touch (V2g / V2d) |
|---|---|---|---|---|
| playback | 0.672 / 0.698 | 0.522 / 0.532 | 0.290 / 0.292 | 0.102 / 0.113 |
| port | 0.640 / 0.657 | 0.435 / 0.480 | 0.263 / 0.263 | 0.105 / 0.120 |

By spot, airborne and touch stay within noise of V2d (no systematic jump-for-rebound). No pay changes.

**V2g2 changes applied.** Stay-down hold yes (`v2g2_bonus_max_z = 40`). (3a) no-jump rule no. Phantom-dodge detector
fix yes (`v2g2_tick_flip_rise_only`). Press-pose filter + 8° roll shift yes (`press_roll = [12, 26]`, `roll_shift_deg = 8`;
post-warm-up press |roll| p50 17.6, z p50 27.8, |rr| p50 3.37, 597/604 pressed). chain_seed 0.15 yes (airborne 0.01,
ground 0.015, mixed 0.005, mid_chain 0.02, total 0.20). Drill offsets no (defaults kept). One GPU run: V2g2 replaces V2g.

**Smoke** (`tmux v2g2_smoke`, 07:07-07:12 AM ET, 20 iters / 6M steps 75,362.3M → 75,368.3M, exit 0). No non-finite
metrics. chain_seed share 0.143 (target 0.15), generic chain_dash 0.047 (target 0.05), Reward/chain_dash 0.042 (V2g last
60 0.056; expected drop from dropping phantom links). Timing/collection 6.53 s (~46k SPS; V2g last-60 7.02 s). KL 2e-4.
The mid row was written (~178 KB with per-spot keys) but the launcher's gate / proxy / split helpers failed with
"Argument list too long" (128 KB argv limit); `v2g_launch.sh` now passes mid rows by file (`d63a0f6`). Recovered smoke
mid (16 games/mode, noisy): vs-V2d 0.438 / 0.312 / 0.438.

**Launch.** 07:17:40 AM ET, `tmux v2g2`: `bash /opt/dlami/nvme/v2/v2g2_bin/full.sh /home/ubuntu/ippo_runs/exp_V2g/checkpoints/1796644160`.
Run dir `/home/ubuntu/ippo_runs/exp_V2g2`. Logs: `logs/train.log`, `logs/metrics.jsonl`, `logs/mid.jsonl` (first mid
at 75,462.3M), `logs/run_config.jsonl`; launcher `/opt/dlami/nvme/v2/v2g2_bin/full_tmux.log`. PIDs: tmux wrapper 306977,
launcher 306979 (`v2g_launch.sh` via v2g2_src), trainer 307069. Init: V2g ckpt 1796644160 at 75,362.3M, copied to
`exp_V2g2/checkpoints/1796645800` (same timesteps / updates). `critic_warmup_steps = 75362300000` (already at the start
step; critic loaded from that ckpt, no extra critic-only phase). Chunk / mid cadence same as V2g (`CHUNK=100M`,
`MID_GAMES=100`, `STEPS=5B` to 79,841.2M, `GUARD_EVERY=0.5B`; `guard_last=1` so the next guard is at +1.0B on V2g's
clock). First 26 iters healthy: no NaNs, collection 6.49 s (~46k SPS), chain_seed share 0.146, chain_dash 0.049,
galactus_drill firing, Reward/chain_dash 0.041, Loss/entropy 3.62, KL 3.8e-4, GPU ~16 GB / ~68%. A-link watcher
restarted (PID 308951, tmux `v2g_alinks`, cores 24-31 nice 19) on exp_V2g2 with the V2d baseline copied to
`exp_V2g2/logs/alinks.jsonl`.
