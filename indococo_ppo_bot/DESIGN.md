# Design notes (proposals; "as built" sections say what was wired in)

## V2e staged (2026-12-03, ET): new obs columns + per-tick floor-only chain dash, all behind toggles

Status: **staged, not launched.** V2e = V2d + two independent, env-toggled changes, both **off by default**; with both
off the code paths are V2d's (the RocketGPU additions only append fields / record into them). Launcher:
`experiments/v2e_launch.sh` (not run). Reward / train templates: `experiments/v2e.toml`, `experiments/train_v2e.toml`.

### Kill switches

| switch | default | effect |
|---|---|---|
| `INDOCOCO_V2E_OBS=1` | off | append 78 obs columns (270 -> 348); needs `INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1`; refused with the KWI-48 full-GPU obs kernel |
| `INDOCOCO_V2E_CHAIN=1` | off | tick-by-tick floor-only chain links, supersonic headroom, `v2e_pay_scale`, reward-share regulator |
| `INDOCOCO_V2E_OBS_AUG=0` | aug on | turn off dropout / noise on the new columns (h2h evals set this) |
| `INDOCOCO_V2E_OBS_DROP` / `INDOCOCO_V2E_OBS_NOISE` | 0.05 / 0.05 | fraction of rows whose new columns become the mask value -1 / Gaussian noise std |
| `INDOCOCO_V2E_REG_TARGET` / `INDOCOCO_V2E_REG_HARD` | `[chain_dash] v2e_reg_target` 0.015 / `v2e_reg_hard` 0.03 | regulator target share and hard stop |
| `V2E_PATCH=0` (setup) | apply | skip `v2/patches/rocketgpu-v2e.patch` in `v2/setup_third_party.sh` |

### 1. New obs columns (per car, 13; 6 slots = 78, appended after the 270 prediction block)

Slot order = own car, 2 ally slots, 3 opponent slots, the same order and per-episode shuffle as the team-ext slots.

| col | value | scale |
|---|---|---|
| 0-3 | per-wheel contact bit (v3 wheel order) | 0/1 |
| 4-7 | per-wheel suspension compression (uu) | / 20 uu, clamp 0..1.5 (octane rest ~26.75 uu, max travel 14.5 uu) |
| 8-10 | world contact normal (x, y, z) | unit vector; 0 when nothing touches |
| 11 | flip_time (s) | as `air_time_since_jump`: min(t, 1.25) |
| 12 | auto_flip_timer (s) | as `air_time_since_jump`: min(t, 1.25) |

Source: RocketGPU `detail::WheelRuntimeState`, appended fields (existing offsets unchanged): per-wheel compression
= rest length - suspension length (a ray miss leaves the length stale, so compression is forced to 0 without contact),
contact normal = mean world wheel normals, else body world contact, and a ring of the last 8 ticks (section 3).
`v2/patches/rocketgpu-v2e.patch` (applies on the EC2 V2d RocketGPU tree; keeps the V2c demo-credit fix) + shim
`rg_v2e_cars`, which downloads the wheel runtime into a side buffer once per batch step only when a V2e toggle is on.
Wheel bits and timers come from the public car state.

Warm start: `indococo-train widen-v2e <V2d ckpt> <dst>` appends 78 zero rows to actor and critic `linear_layers.0.weight`
and checks the first-layer rows bit for bit plus logit / value parity on real env obs, with the new columns zero and
nonzero. `load_net_any` also widens a 270-wide net on load (h2h opponents, KL anchor fallback).

Robustness: on a configurable fraction of rows (5%) the new columns are replaced by -1 (outside every valid range),
otherwise Gaussian noise (std 0.05) is added. -1 is the RLBot-side fallback when shadow-sim drift is high; the RLBot
bot itself is **not** changed (needs Gene's approval).

### 2. Chain-dash reward (V2e chain)

- Detection per physics tick from the ring (8 ticks per ts8 decision, dash-macro split 1 + 7 included), so links that
  fall between two 8-tick samples are counted (KWI-60 / e2a7e6b: ~40% missed at ts8).
- Floor-only: a landing needs >= 3 wheels on a world surface with normal z > 0.5 (walls / ceiling / ball rejected).
- Pay = V2d pay x clamp((2200 - landing speed) / 2200, 0, 1) x `v2e_pay_scale` x regulator multiplier; 4x link cap kept.
- Regulator (process-wide): multiplicative update of the multiplier toward a 1.5% share of the step's summed
  |weighted| reward, x0.9 per step while the EMA is above 3%, clamped [0.05, 4].
- `v2e_pay_scale` default 1.0: **not yet calibrated** to V2d's chain_dash RewardAbs ~0.066 (needs a short V2e-toggle
  rollout; disk / GPU limits below).

### 3. Logging

`RewardShare/<term> @1v1|@2v2|@3v3`, `V2e/Chain regulator mult`, `Events/Wavedashes (tick) per min @nvn`,
`Events/Chain dashes (tick) per min @nvn`, `Events/Chain length (tick) @nvn`, `Player/Boost @nvn`,
`Player/Speed @nvn`, `V2eObs/<kk> <name> mean|var` (own-car block, unaugmented).

### Shortcuts / risks

- shortcut: no-trace fallback in `step_ticks` uses `on_world_surface` (walls included) as "floor"; only when the
  RocketGPU download is unavailable. Upgrade: expose the floor mask on the CPU backend too.
- The tick ring is not cleared on episode reset; a decision after a reset could include ticks of the previous episode
  only if it runs fewer than 8 ticks.
- ISPC mirror of `WheelRuntimeState` updated by hand; no ISPC compiler on the box to verify.
- One extra host download of the wheel runtime per decision when a toggle is on (cost not measured).

## V2d as built (2026-12-03, ET): Gene's 1v1 notes folded in; supersedes the proposal below where they differ

Trigger: Gene t457u (1v1 about even with Galactus; mistakes where chain dashing would help: (1) boost burned accelerating,
then pad trips that cost possession, (2) easily demoed, (3) live balls where nobody has boost and we flip/speed-flip
instead of chaining). t458u: start V2d from V2c's current checkpoint, do not wait for V2c to finish.

### A. Gene's 1v1 replay vs GalactusV2 (`galactusToday`, 2026-12-03, Galactus won 5-3, 3:21 of game clock)

Parsed locally (boxcars 0.13.1, `/workspace/replay_v2d`, nothing uploaded). Times are game-clock m:ss (this offline match
counts up). One match, so treat the numbers as anecdotes with direction, not rates.

| | us (V2c 70712M) | GalactusV2 |
|---|---|---|
| goals | 1:56, 2:17, 2:53 | 0:30, 1:04, 1:15, 1:36, 3:22 |
| boost used | 2086 (622/min) | 2115 (631/min) |
| ... on ground < 1400 uu/s | 291 (14%) | 271 (13%) |
| ... on ground 1400-2200 | 491 (24%) | 553 (26%) |
| ... on ground supersonic | 167 (8%) | 320 (15%) |
| ... in the air | 1138 (55%) | 971 (46%) |
| pad pickups | 61 (18.2/min) | 57 (17.0/min) |
| pad pickup <= 5 s after own touch, then the opponent touched next | 9 of 16 | 5 of 16 |
| wavedashes (dodge -> land <= 0.25 s) | 10 (3.0/min, mean gain +348 uu/s) | 16 (4.8/min, +404) |
| chain dashes | 0 | 0 |
| full dodges / flips | 42 (12.5/min) | 45 (13.4/min) |
| demoed | 4 (0:24, 1:02, 1:29, 1:35) | 3 (1:55, 2:12, 2:52) |

Point 1 (boost to accelerate, pads, possession): subsonic ground boost is about the same as Galactus (38% vs 39% of all
boost); the gap is where it goes after: we spend more in the air (55% vs 46%) and less staying supersonic (8% vs 15%), and
our pad trips after our own touch handed the ball over 9/16 times vs Galactus 5/16 (0:20, 0:23, 0:34, 0:35, 1:29, 1:41,
1:58, 2:18, 2:19). So the lever is "accelerate without boost, keep the tank, skip the pad", not "boost less overall".

Point 2 (demos): all 4 demos on us happened at 880-1610 uu/s (subsonic), turning 52-126 deg in the second before,
on the ground (max z <= 240), 240-480 uu from the ball, with no dodge in the last 1.2 s; the attacker was supersonic and
boosting every time. Two were right before goals against (demo 1:02 -> goal 1:04, demo 1:35 -> goal 1:36). A slow car
turning near the ball is the demo target; a dash out of the turn changes both speed and line.

Point 3 (no-boost live balls): 8 windows where both cars had < 15 boost with the ball within 3000 uu, 32 s total (16% of
the game): 0:04, 0:32, 0:41-0:48, 1:04, 1:16, 1:37, 2:27-2:36, 2:54. Galactus got the first touch in 6 of 8. In those
windows we did 3 wavedashes and 6 full flips, Galactus 4 and 10; nobody chained. Our flips were at 1430-2130 uu/s.

### B. Changes (all in `experiments/v2d.toml` + `train_v2d.toml`; every new key defaults to the V2c behaviour)

| change | V2c | V2d | targets | guard / kill switch |
|---|---|---|---|---|
| `chain_bonus` / `chain_cap` | 0.25 / 1.5 | **1.0 / 4.0** (link k pays 1+k) | chains | `RewardAbs/chain_dash` share > 8% or `Events/Chain length` > 1.2 while goals/min and h2h vs V2c drop for 2 mids -> back to 0.25 / 1.5 |
| `chain_window_s` (reward only) | 0.5 | **0.6** | ts8 slack | metric tracker keeps 0.5 / 0.25 s (`ChainDashTracker::default`) |
| new `min_gain` | - | **100 uu/s** | no farming in place | a landing with < 100 uu/s gain pays 0, does not extend and cannot start a chain |
| new `monotone_tol` | - | **50 uu/s** | brake-and-redash | a link landing > 50 uu/s slower than the last restarts the chain at x1 |
| new `low_boost_below` / `low_boost_mult` | - | **15 / x1.5** | point 1, 3 | multiplies the landing pay only; boost is not paid for anything |
| new term `boost_waste` | - | **6** (individual): `-(boost used) / 100` per step on the ground below **1800 uu/s**, ball > **900 uu** away, no kickoff pending, not demoed | point 1 | air, >= 1800 uu/s (supersonic upkeep) and near-ball boost are free, so aerials, challenges and kickoffs are not taxed; a full tank burned slowly away from play = -6 (half a percent of a goal). Kill: share > 3% or 3v3 goals against up 2 mids -> 0 |
| `demo.victim_punishment` | 0.5 | **0.75** (victim -90) | point 2 | flat; the attacker side is unchanged |
| `playmaking_demo` / `playmaking_bump` | 0 / 0 | **60 / 10** (TM10 params, individual) | Gene t456u cooperation | team-only (1v1 no-op), cap 2 per episode, victim gate; kill: demos/min > 2x with goals/min down and h2h vs V2c < 50% for 2 mids -> 0 |
| setter `low_air_turn` (new) | - | **0.12** | Gene t452u + point 3 | `team_setters::LowAirTurn`: car 50-200 uu up, flip kept, 300-1500 uu/s along its nose, ball bearing 90 deg 35% / 135-180 deg 35% / 60 deg 30%, +-10 deg, pitch +-20, roll +-25, 60% zero boost else 10-50; ball 1200-3500 uu away, rolling 0-400, 20% bouncing; opponent races 60% (+-300 uu) else 3500-5000 uu away |
| setter `low_boost_live` (new) | - | **0.05** | point 3 | `team_setters::LowBoostLive`: both cars 0-20 boost, 300-1800 uu/s toward the ball +-60 deg, 1500-3500 uu from it (opponent within +-400 uu: a race), ball loose 0-1200 uu/s on the ground |
| setter `demo_threat` | 0.04 | **0.06** | point 2 | existing setter (supersonic attacker 1800-3000 uu away) |
| setter `chain_dash` | 0.04 | **0.05** | chains | existing (70% zero boost already); the proposal's ground variant is covered by `low_boost_live` |
| shares taken from | | angled_slow_start 0.16 -> 0.09, recovery 0.06 -> 0.04, demo_chase 0.05 -> 0.04, random 0.03 -> 0.01, team_play 0.07 -> 0.05, pre-goal replay 0.10 -> 0.08, defend_carry 0.07 -> 0.06, aerial_defense 0.05 -> 0.03, breakaway / goalie_shot 0.03 -> 0.025 | | sum stays 1.0 (`v2d_train_template_parses`); fr7 1v1 replay 0.06 and the mechanics block 0.07 unchanged |
| `mode_mix` 1/2/3 | 0.15 / 0.35 / 0.50 | **0.20 / 0.35 / 0.45** | 1v1 even with Galactus | watch 3v3 vs V2c; if 1v1 vs V2c < 45% at 2 mids -> 0.25 / 0.35 / 0.40 |

Dropped from the proposal: the `demo_support` setter (the playmaking terms plus V2c's team starts already create the
situation; one fewer new setter), and the `chain_dash` setter ground variant (replaced by `low_boost_live`, which is the
same task with an opponent racing). Unchanged locks: RocketGPU CUDA sim, obs / rewards on the CPU, ts8, one policy,
MLP obs270 + wheels, dash macro, no centralized critic, 1 epoch, no bf16, KL to the init actor 0.1 halving every 200M,
critic-only warmup 20M (`WARM_REL`, the reward shifted).

Budget check: a 3-link chain from 1250 uu/s at gains +390 / +480 / +320 with no boost pays 40 x 1.5 x (0.17 + 2 x 0.21 + 3 x 0.14)
= 61, vs 3 isolated V2c dashes ~24; one such chain per car-minute is still < 10% of the ~560 per car-minute goal mass.
`boost_waste` at the replay's rate (~100 charged units per car-minute) is ~ -6 per car-minute.

## V2d proposal: more chain dashes, low-air direction-change starts, demo support (2026-12-03, ET)

Status: **superseded by "V2d as built" above** (kept for the reasoning). At the time: design only; no config, binary, branch or GPU job was touched. The live V2c run (tmux `v2c`, `v2c.toml`,
`train_v2c.toml`) is unchanged. Every number below is a proposal for the next run, which resumes from a V2c checkpoint
via the usual `v2_launch.sh` path. Locks kept: ts8, one policy 1v1/2v2/3v3, MLP obs270 + wheels, dash macro, no default
centralized critic, branch `indococo-ppo-V2`.

Trigger: Gene (t456u, 2026-12-03 11:19 AM ET) tested `checkpoints_to_test/v2c_70712M.bpk` (V2c at 70712.9M): 1v1 a
little weaker, 2v2 / 3v3 a lot better; liked the chain dash before the first goal and the demo-while-teammate-has-the-ball
play; asked how to get more chain dashes ("increase the weight?").

### 1. Replay findings (Gene's 2v2 vs Nexto)

File `nexto2v2chaindash.replay` (ballchasing-free, parsed locally with boxcars 0.13.1 + a small Python pass; scripts on
the box in `/workspace/replay_v2d`). Two cars of ours (team 1, "Indonesian Coconut (indococo-ppo)" and "... (2)"; below
`coco1` / `coco2`) vs two Nexto bots (team 0). Match time = the in-game clock (what the player sees); replay time =
seconds from file start (includes ~12 goal replays).

**Final score: us 10, Nexto 2** (435.7 s = 7.26 min played; 12 goals). coco1: 6 goals, 1 assist, 16 shots, 8 saves.
coco2: 4 goals, 3 assists, 10 shots, 3 saves. Nexto: 1 goal each.

**Detector** (same definition as `ChainDashTracker` / `WAVEDASH_MAX_DODGE_TO_LAND_S = 0.25`): a replay has no wheel
contact flag, so a "dodge ended by a landing" is the dodge component going inactive <= 0.25 s after it fired (a free
dodge lasts 0.63 s). Chain link = next such landing <= 0.5 s after the previous one. Replay data is 30 Hz, so timing is
+-0.03 s; speed gain = horizontal speed after the landing (max of 3 samples) minus the sample before the dodge.

| car | wavedashes | per min | chain landings | per min | demos | per min |
|---|---|---|---|---|---|---|
| coco1 | 37 | 5.10 | 0 | 0.00 | 2 | 0.28 |
| coco2 | 44 | 6.06 | 3 | 0.41 | 1 | 0.14 |
| ours, per car-min | 81 | 5.58 | 3 | 0.21 | 3 | 0.21 |
| training V2c (70.6B, last chunk) | | 7.41 | | 0.063 (chain length 1.009) | | 0.125 |
| Nexto (both) | 0 | 0 | 0 | 0 | 1 | |

Mean speed gain per wavedash 437 uu/s (median 490), mean start speed 1360-1490 uu/s; only 14 of 81 start above
1800 uu/s. So our bot wavedashes at roughly the training rate (the replay rate is a bit lower: 30 Hz sampling and a 3v3-heavy
training mix), chains ~3x the training rate (3 events: tiny n), and demos ~1.7x (3 events).

**First goal of ours (match 82 s, replay 102.5 s, scored by coco2; Nexto had scored first at 78 s).** Kickoff
countdown ended ~95.9 s replay (match 78 s). coco2 took the diagonal spot (256, 3785), coco1 the opposite corner and went
for the far boost pad.
| replay t | match | event |
|---|---|---|
| 96.26-96.46 | 78 | coco2 jump + forward flip at 1100 uu/s -> 1608 (a speed flip; airborne 1.1 s, not a wavedash), supersonic 2270 by 97.5 |
| 98.10 | 80 | kickoff 50/50 at the centre: coco2 touches first (speed 2145 -> 260), wins it, dribbles toward Nexto's goal |
| 99.86-100.50 | 80 | full dodge (hv 832 -> 1273), long float |
| **101.06 -> 101.13** | 81 | **wavedash 1** (dodge 0.07 s, speed 1249 -> 1650, +401) |
| **101.26 -> 101.30** | 81 | **wavedash 2, chain link 1** (0.17 s after the first landing, 1646 -> 2135, +489) |
| 101.5-101.7 | 81 | run at 2220 uu/s, third jump |
| 102.00 | 82 | flip hits the ball at 2297 uu/s, ball 51 uu from centre at y -4140 |
| 102.5 | 82 | goal (car at y -4993) |
So the dash chain turned 1250 -> 2135 uu/s in 0.25 s after a ball win with no boost left to spare; coco1 was 4100 uu away on
the far side, so coco2 did it alone. This kickoff goal is what Gene saw.

**Other chains:** match 296-297 s (replay 410.8-411.8, coco2): 3 links, speed 1528 -> 1878 -> 2230 (gaps 0.47 s). Nothing
else; coco1 never chained (its shortest gap between two wavedashes was 1.13 s).

**Cooperation (our two cars):**
- Demos by us: match 159 s (replay 218.1, coco1, while it carried the ball, 188 uu away), 329 s (443.6, coco1, nexto2 had just
  touched, coco2 4000 uu away), 436 s (587.2, coco2, at the goal mouth, as it scored the last goal). Nexto: one, at
  match 296 s. **No completed demo happened with the other car in possession** by a "teammate touched the ball in the last
  3 s" test.
- Bump / demo *attempts* (our car within 190 uu of an opponent, closing > 500 uu/s, ball last touched by the teammate in the last 3 s), 4 plus one after a goal:

| match | replay | car -> victim | closing uu/s | mate to ball | self to ball |
|---|---|---|---|---|---|
| 195 s | 272.4 | coco2 -> nexto2 | 513 | 684 | 1311 |
| 315 s | 429.6 | coco2 -> nexto2 | 1238 | 343 | 3393 |
| 366 s | 490.8 | coco2 -> nexto2 | 740 | 810 | 1482 |
| 417 s | 567.8 | coco1 -> nexto1 | 1208 | 1639 | 1083 |
| 83 s | 103.1 | coco1 -> nexto1 | 987 | after our goal | |

  The 315 s one is the clear case (our teammate 343 uu from the ball, the bumper 3393 uu out and closing at 1238 uu/s). Gene's
  "one goes for demos while the other has the ball" is the bump/attempt behaviour above; the cleanly completed demos
  came when the demoing car was itself the ball carrier or the shooter. Treat "support demo" as real but still weak (4
  attempts, 0 completions in 7.3 min).

Caveats: 30 Hz replay, one match vs Nexto (not Galactus), n=3 chain events, no wheel-contact flag.

### 2. Why chain dashes are rare (root cause)

Numbers: training V2c `Events/Wavedashes per min` 7.41, `Events/Chain dashes per min` 0.063, `Chain length` 1.009, i.e. **0.85%
of wavedashes are chain links**. `RewardAbs/chain_dash` 0.0477 per step at weight 40 (raw 0.0012), `RewardShare/chain_dash`
1.6%, `RewardNonzero` 0.0069; `RewardAbs/demo` 0.0566.

1. **The chain bonus is tiny, the single dash is already paid.** At 15 steps/s a car pays about 0.0477 x 900 = 43 reward
   units per car-min over 7.4 dashes = 5.8 per dash (raw gain 0.145; the replay averages 0.19 raw = 7.6). Link 1 pays x1.25 (+1.5 to
   +1.9 extra), link 2 and later x1.5 (cap): about +3. A second dash 3 s later pays the same as a chained one. TM14b used
   x(1 + 0.5 per link), cap 3, and still logged 0.084 chains/min, so more multiplier alone is weak evidence; the policy has no
   reason to pay the risk of a chain (hop at low speed, re-jump inside 0.5 s) for +25%.
2. **Boost is free and does the same job.** `boost_keep`, `face_ball` and `boost_change` are 0 in V2c, so most states
   reach 2300 uu/s with boost at no cost. The dash pays by horizontal speed gain over 2300; it pays 0 above ~2200 and
   little above 1800 (only 14/81 replay dashes start above 1800, so it is used where boost is not). A chain only wins in
   boost-poor states, and V2c has just the `chain_dash` setter (0.04, 70% zero boost, falling toward the ball).
3. **Physically feasible but a narrow timing window at ts8.** `chain_feasibility.rs` (scripted, one decision = 66.7 ms):
   best scripted chain landings/min 2-4 (ts8), max chain 1; shortest land-to-land 0.20 s. The replay shows the policy does
   it (0.17 s and 0.47 s) so it is not impossible; it is a 3-4 decision cycle (jump, dodge, land, re-hop) with no slack, and
   the jump -> dodge macro only saves one step.
4. **Not a detector problem.** The reward window (dodge->land 0.25 s, link gap 0.5 s) matches subtr-actor's and the replay
   (dodge-to-landing mean 0.05 s). Relaxing the link gap to 0.6 s adds slack for one extra decision (cheap) but changes
   metrics; not the main lever. Not a speed-cap issue: dashes at v < 1800 still have 500 uu/s of room.
5. **Not enough states where chaining beats boosting or a single dash.** `angled_slow_start` (0.16) and `recovery` (0.06)
   start slow or tumbling but have the ball 600-2500 uu away and boost half the time; nothing forces a *direction change from
   low air* (Gene's t452u idea) where wavedash -> wavedash is the fastest route.

So: raising `chain_dash` from 40 only raises the single-dash payoff (7.6 -> 11 at 60) and the signal for linking stays
+25%. The change must be (a) a much steeper per-link multiplier, (b) states where linking is the best action, and (c) guards so
that farming is not profitable.

### 3. Proposed changes (V2d)

**3.1 `chain_dash` reward** (`[chain_dash]` + one small code change, `min_gain` + monotone gate in `rewards/chain_dash.rs`; no
change to `ChainDashTracker`, so the metric is untouched):
| key | V2c | V2d | why |
|---|---|---|---|
| `weights.chain_dash` | 40 | **40** | keep single-dash pay; Gene's "increase the weight" goes into the link multiplier instead |
| `chain_bonus` | 0.25 | **1.0** | link k pays `(1 + k)`: 2x, 3x, 4x |
| `chain_cap` | 1.5 | **4.0** | |
| `chain_window_s` | 0.5 | **0.6** reward only (metric stays 0.5) | one more ts8 decision of slack |
| `max_dodge_to_land_s` | 0.25 | 0.25 | unchanged |
| new `min_gain` | none | **100 uu/s** | a link that gains < 100 uu/s pays 0 *and* does not extend the chain |
| new `monotone_tol` | none | **50 uu/s** | a link counts only if landing speed >= previous link's landing speed - 50 (stops braking-then-redashing farms) |
Budget: 3-link chain from 1250 uu/s with gains 0.17 / 0.21 / 0.14 raw pays 40 x (0.17 + 2 x 0.21 + 3 x 0.14) = 40 x 1.01 = 40 units
(vs 3 isolated dashes 24). At 1 such chain per car-min that is +16 on a baseline of ~43/car-min, still < 5% of the ~560/car-min goal
mass at 0.47 goals/car-min x 1200. Worst case farm (all 7.4 dashes/min as links, gain capped at 2300 total): bounded by the
speed cap and monotone gate (total gain in one chain <= (2300 - v_start) / 2300 raw, <= 0.4 raw for a 1400 start, x4 = at most
~64 per chain), so a chain pays no more than ~64 and needs 3+ dashes of real speed gain.
Reward hacks and guards: chain in place (gain 0 above the cap, `min_gain`, `toward_play` already required); dash away from play
(`toward_play`); brake-and-redash (monotone gate); spam (the existing 0.5 s window + speed cap). Watch `RewardShare/chain_dash`
and `Events/Chain length`; kill switch: share > 8% of reward mass or `Events/Chain length` > 1.2 with goals/min and h2h
vs V2c down for 2 mids -> `chain_bonus` back to 0.25.

**3.2 Start states** (`train_v2d.toml`; sum stays 1.0). New setter `low_air_turn` (`team_setters::LowAirTurn`, ponytail rules
apply when it is written; ~100 lines modelled on `Recovery` + `AngledSlowStart`):
- Car 0 (random team; car 1 goes to a support spot): airborne **50-200 uu up**, pitch +-20 deg, roll +-25 deg, flip kept (not
  jumped), speed U(300, 1500) uu/s **along its nose**, nose **facing away from or perpendicular to where it must go**: ball
  bearing from the nose drawn 35% 90 deg (side, either sign), 35% 135-180 deg (behind), 30% 60 deg; jitter +-10 deg; ball
  distance U(1200, 3500) uu, rolling at 0-400 uu/s, 20% bouncing (z 150-400). Boost 0 for 60%, U(10, 50) for 40%.
- Opponent: 60% gets an angled ground start with ETA within +-0.3 s (a possession race), 40% sits >= 3500 uu away.
- Logged per episode: bearing bucket, time to first touch, speed after 1.5 s, `Events/Chain dashes` per setter (`Setters/low_air_turn`).
- Mix share **0.12 (2x the current recovery 0.06)**. The full V2d setter table (sum 1.0, changes vs V2c in brackets):
  kickoff 0.14, angled_slow_start 0.11 (-0.05), **low_air_turn 0.12 (new)**, recovery 0.04 (-0.02), demo_chase 0.05,
  demo_threat 0.03 (-0.01), chain_dash 0.05 (+0.01, ground variant below), **demo_support 0.03 (new, 3.3)**, random 0.01 (-0.02),
  team_play 0.05 (-0.02), replay fr7 0.06 (1v1 only) and pre-goal replay 0.10 unchanged, defend_carry 0.06 (-0.01), aerial_defense
  0.03 (-0.02), breakaway 0.025 and goalie_shot 0.025 (-0.005 each), mechanics 0.07 unchanged. Every 1v1 source is kept.
- Existing `chain_dash` setter 0.04 -> **0.05** with a ground variant (half of its episodes: on the ground at 200-900 uu/s, zero
  boost, ball 3000-4500 uu away rolling) so a boostless run is the whole task.

**3.3 Demo support (cooperation Gene liked).** No new reward code: the TM10 `playmaking_demo` / `playmaking_bump` terms exist
and were faded to 0 in TM14. Turn them back on, individual (post team-spirit), as in `tm10.toml`:
- `playmaking_demo = 60` (on top of flat `demo` 120: 180 total when the support car demos, 1.5x), `playmaking_bump = 10`.
  (TM10 used 150 / 20 against a flat 50; V2c's flat 120 is already larger, so the extra is smaller.)
- `[playmaking] max_ball_dist 4000, eta_margin_s 0.4, cap 2, support_scale_2v2 1.0, second_scale_3v3 1.0, last_scale_3v3 0.0,
  shade_width 1200, hard_target 900, hard_power 1.5, min_bump_dv 400, victim_gate true` (TM10 values).
- Qualifies only when the teammate is the first man and attacking (ball in their half, or the first man was last toucher and
  the ball is out of our defensive third), the victim is the closest opponent to the ball / within 0.4 s ETA of our first man / their
  last defender while we have the ball, never a teammate, never in our defensive third, never at kickoff, at most 2 paid events per
  car per episode. 1v1 is a no-op.
- Anti-hack (already in the term): the cap of 2 per episode, `victim_gate`, and teammate demo = -120 (V2c). Add a team-mode `demo_support`
  setter (new, code): teammate 0-300 uu from a rolling ball at midfield facing their goal, our support car 1500-3000 uu
  behind-left/right, opponent defender 800-2000 uu ahead near the ball; mix share **0.03** (table in 3.2). Log
  `Events/Playmaking demos per min` (TM10 got ~0.006 per car-min, so the first goal is "non-zero and growing", not a rate).
- Kill switch (TM10's): demos/min > 2x with goals/min down and h2h vs V2c < 50% for two mids -> `playmaking_demo` 0.

**3.4 Mode mix.** V2c `mode_mix` 1v1 0.15 / 2v2 0.35 / 3v3 0.50. V2d: **0.20 / 0.35 / 0.45** to give 1v1 more gradient (see 4).

### 4. The 1v1 regression

What we know: V2c at 70.4-70.7B vs TM13 is 67-37, 75-29, 72-32 in 1v1 (64-72%), within noise of V2b's 73-31 at its end; V2c lost a
small V2b 1v1 set (25-31, n=56) and won another (32-24 at 70512M); Gene's read is "a little weaker". Plausible cause: 1v1 is only
15% of rollouts, V2c's new gradient (role terms, double commit, spacing, spirit 1.0) is a no-op in 1v1 while shared weights
still move, and the 1v1-only replay start (fr7, 0.06) is the same share as before. Design risk: 3.1 (individual) and 3.2
`low_air_turn` / `chain_dash` setters apply in 1v1 and should help; 3.3 is team-only (no effect); 3.2 takes mix share from
`team_play`/`defend_carry` (team setters) and not from 1v1 sources. Remaining risks: chain farming during a 1v1 challenge
(costs ball control; guard: monotone gate, `toward_play`); 3.4 costs 3v3 0.05 of rollouts (small); `team_play` -0.02 and `aerial_defense` -0.02 could
show up as slightly weaker 3v3 defence, so watch 3v3 vs V2c. Check
at each mid: 1v1 vs V2c and V2b >= 45% else raise 1v1 mix to 0.25 / drop `low_air_turn` to 0.08.

### 5. Order of work and what was not done
1. Config only (no code), safe first: `playmaking_*` on, `chain_bonus 1.0 / cap 4.0`, setter shares, mode mix.
2. Code (small, test first): `min_gain` + `monotone_tol` in `chain_dash.rs`, `LowAirTurn` and `demo_support` setters, `ChainDash`
   ground variant. All behind new `train_v2d.toml` keys, defaults = V2c behaviour so the V2c config keeps working.
3. CPU checks as before: setter smoke (positions free of overlap), chain-feasibility script on the new states (scripted
   chain count with `low_air_turn` starts should be > 0 at ts8), 1-chunk smoke on the GPU box *after* V2c finishes.
4. Not done here: any code, any GPU job, any change to the V2c run or its toml, a full sweep of per-tick chain timing at ts8, a
   rerun of Gene's earlier Galactus replay with the 0.25 s detector. The replay numbers are one match vs Nexto.
