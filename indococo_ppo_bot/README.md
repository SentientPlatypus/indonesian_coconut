# indococo_ppo_bot

The indonesian_coconut 1v1 bot rebuilt on the
[indococo-ppo](https://github.com/SentientPlatypus/indococo-ppo) framework
(Rust; RocketSim + Burn PPO). The framework crates (`rlgymppo`,
`rlgymppo-model`, `-utils`, `-nexto`, `-rlbot`) are cargo git dependencies on
the fork, all pinned to the same rev (`6e5866a`) in `Cargo.toml`. Nothing is
vendored: the trainer changes that used to live in `vendor/rlgymppo`
(collect/learn overlap, PFSP and opponent-pick hooks, delay-0 external refresh,
critic extras, torch pinned upload) are in the fork's `rlgymppo` crate. To change
the trainer, commit to the fork, then bump every `rev` together (a mixed rev
duplicates the crates) and run `cargo metadata` to refresh `Cargo.lock`.

What carries over from the Python stack:

- **Observations:** RLGym v2 `DefaultObs` with the 1v1 layout (92 floats) and
  the `air_time_since_jump` clamp at 1.25 s, matching `1v1.pt`.
  FR8 adds an extended obs (106 in 1v1); see "Observation layout" below.
- **Actions:** the 90-entry `LookupTableAction` (no masks).
- **Rewards:** every term of the E8B2 experiment
  (`E8b_shell_contact_strong.json`), with the same weights, zero-sum wrapping
  and per-step semantics as `v4_env._reward_fn`.
- **PPO settings:** gamma, lambda, learning rates, epochs, batch sizes and entropy.
- **Warm start:** `1v1.pt` is imported into a Burn checkpoint. The source file is only read.

## Layout

```
indococo_ppo_bot/
  Cargo.toml              features: train (+torch | cuda | fusion), rlbot
  config/
    e8b2_1v1.toml         reward weights and parameters (keys = experiment JSON keys)
    train.toml            learner settings
  src/
    lib.rs                LAYERS = [2048, 2048, 1024, 1024] (both nets)
    consts.rs             rlgym common_values, STEPS_PER_SECOND = 15, TICK_SKIP = 8
    state.rs              StateView: f64 mirror of rlgym GameState/Car (+ derived props)
    obs.rs                V2DefaultObs (92 in 1v1; 52 + 40 x team size: 132 in 2v2, 172 in 3v3; +14 with INDOCOCO_OBS_EXT=1)
                          team_size() from INDOCOCO_TEAM_SIZE (default 1), read once per process
    action.rs             90-action lookup table (action buffer sized for up to 6 cars)
    env.rs                arena, terminals, metrics (Events/*, Setters/*), per-tick hook -> BotEnv
    setters.rs            configurable state setters, SetterMix (logs which setter started an episode)
    resets.rs             flip reset detection: per physics tick in training, step-level fallback
    curriculum.rs         reset_curriculum setter: adaptive levels shared by all envs, earned-reset tracking
    events.rs             flip reset / bump / demo / has_flip counters
    expert.rs             FR5 scripted flip reset expert in the 90-action space (lookahead reset + dodge use)
    team.rs               TM1 team helpers: closest / last-back / double commit, TouchTracker (passes, double taps), step source
    team_setters.rs       TM1 setters: team_play, aerial_pass, backboard_double_tap, support-car placement
    chain_search.rs       search-only (offline + deploy) chain-dash controller (state-copied rollouts over press delay x dodge direction x wait roll) + pre-landing air-roll search
    deploy_search.rs      rlbot feature: chain_search in indococo-rlbot (TickHook on the shadow arena, gate, entry + link plans, stats, --chain-search)
    planner.rs            1 s planner pieces: candidates, ball_term, margin, rollout_chunks (PLAN_STRIDE)
    galactus.rs           Galactus (GigaLearn) port: GalactusOBS + ball prediction, DefaultAction, frozen net; league opponent
    bc_cli.rs             FR5 `curr` / `normal-obs` subcommands (included by bin/train.rs)
    rewards/
      mod.rs              StepReward trait (reset / get_rewards on StateView)
      combined.rs         weighted sum, implements rlgym_rs Reward, logs Reward/, RewardAbs/, RewardNonzero/<term>
      config.rs           RewardConfig (TOML) -> CombinedReward, term order = v4_env
      zero_sum.rs         ZeroSumReward wrapper
      mech.rs             shared mechanic helpers (+ unit tests)
      <one file per reward>   goal.rs, goal_prob.rs, ... ang_vel.rs
      flip_reset_gated.rs, air_touch_height.rs, air_dribble_bump.rs, flip_reset_use.rs,
      reset_align.rs      (reset_align: potential-based wheels-to-ball alignment shaping)
      team_rewards.rs     TM1: pass, double_tap, air_double_touch, concede_dist, double_commit, TeamGate
                          experiment terms (built only when weighted; see EXPERIMENTS.md)
    bin/train.rs          indococo-train: train | import | export | record | rates | snapshots | curr | normal-obs | h2h | widen | widen-team
    bin/rlbot.rs          indococo-rlbot: RLBot v5 client, Burn CPU (flex) inference
  tests/
    reward_parity.rs      one test per reward term vs. Python on recorded states
    flip_reset_sim.rs     flip reset detection against RocketSim (resets, landings, setters)
    expert_sim.rs         FR5 expert: level-0 earned resets well above idle, and used
    team_obs.rs           TM1 team-ext obs layout, padding, 1v1 column map, mirror, shuffle
    fixtures/e8b2_rewards.jsonl
  experiments/            experiment reward configs, train templates, run_experiments.sh, status.py,
                          rates_mix.toml (setter mix for `indococo-train rates`)
  tools/parity.py         regenerates the fixture with the Python classes (needs master)
  tools/eval_loop.sh      pool evals + keep-best during training
  tools/galactus/         export_weights.py (.lt -> json+bin for the Rust port), parity.py (port vs the Python adapter)
  tools/team/widen_1v1.py  1v1 actor -> 2v2/3v3 actor: widen the input layer, 1v1 opponent block -> first opponent
  tools/bc/bc_pretrain.py FR5/FR6 behavior cloning: CE to expert labels + KL to the frozen (or --teacher) actor on normal play
  tools/pool_eval/        headless evals vs 1v1.pt, PPO checkpoints, Nexto, Necto, Element, Immortal;
                          pool_botpack5.toml: RLBot v5 botpack Ripple, Kira, Dice, Chronos, Galactus + v4 Seer
  config/E8b_shell_contact_strong.json  E8B2 experiment config (input to parity.py)
```

Each reward module carries a doc comment naming its Python class and
describing its behaviour. Rewards are computed on `StateView`, so training,
the parity fixtures and the tests all run the same code.

## Build

On the training box, `/opt/dlami/nvme/ic_env.sh` sets `LIBTORCH`
(torch 2.9 site-packages), `LD_LIBRARY_PATH` and `CARGO_TARGET_DIR`.

Ripple's CUDA helper (`src/ripple_tf32.cpp`) includes the CUDA runtime
headers. The training box has no CUDA toolkit and no `CUDA_HOME`; set
`RIPPLE_CUDA_INCLUDE` to the header directory (the pip torch wheel does
not ship `cuda_runtime_api.h`). Otherwise `build.rs` tries
`$CUDA_HOME/include`, `$CUDA_PATH/include`, then `/usr/local/cuda/include`
when that directory exists. torch-sys links as `tch`, so the LibTorch
library directory is `DEP_TCH_LIBTORCH_LIB`. The helper does not link
libcudart: torch 2.9's `c10::cuda::stream_synchronize` and
`at::cuda::CUDAEvent::synchronize` are inline and call cudart themselves.
A blocking LibTorch copy waits for Ripple's stream instead.

```sh
cargo build --release --features torch,cuda --bin indococo-train   # trainer
cargo build --profile dist --features rlbot --bin indococo-rlbot   # deploy binary
cargo test --release                                               # unit + parity tests
```

Run the trainer **from the repository root**: it loads
`collision_meshes/soccar` relative to the working directory. The RLBot
binary embeds the meshes.

## V2 architecture (branch `indococo-ppo-V2`)

**V2i distillation pipeline (built 2026-12-11; Emmett's V2i distillation spec + his d2500 / stride-16 update, Gene's go).**
`experiments/train_v2i.toml` = `train_v2h.toml` unchanged (rewards `v2h.toml`, chain_seed 0.164, 50/50 live Galactus port drills,
`carry_goal_side` 1.0, tandem, phantom-fixed link counter, 90 actions, ts8, dash macro) plus `[distill]`; launcher
`experiments/v2i_launch.sh` (warm start from V2h's latest checkpoint: actor + critic + stats, optimizers fresh, `WARM_REL=0`; V2h's clock
`ORIGIN` 74841.2M, KL anchor = the V2d actor, second opponent V2d); A-link watcher `experiments/v2i_alinks_watch.sh`. Mid-evals stay
plain PPO (the CPU eval binary never installs a teacher). Data path per training step:

```
rollout (collect thread, RocketGPU CUDA batch, unchanged)
  per game: Env::pre_step (policy controls) -> SharedInfo::pre_physics
     -> distill::capture(arena, state)             [src/distill.rs; off unless [distill] enabled]
          stream A (chain) : dash intent (fresh dodge press after a floor jump, or the V2 macro releasing a held jump)
                             -> Kind::Entry; armed landing (dodge in the air last step, now >= 3 wheels, z < 40, flip ready)
                             or a chain_seed episode's first step -> Kind::Link. Regular episodes pass the d2500 gate
                             (car >= 2500 uu from the ball, no opponent within 1000 closing on it, no closing-speed term);
                             chain_seed is ungated. Sampled with p_chain.
          stream B (plan)  : kickoff (ball at rest at centre), Galactus drill episodes, shots / saves (ball within 1500 of
                             the car and |y| > 2120 or |vy| > 1500). Sampled with p_planner.
          IPC mode ([distill] ipc = socket path; V2i, required on the CUDA build):
          -> distill::ipc::encode_snap: the step's full state (every car's state incl. contact flags / previous controls
             and step controls, ball, pad cooldowns) + the exact obs rows the trainer built for this state (stashed by
             V2DefaultObs::build_obs via TickResets::distill_obs) -> try_send into a bounded queue (queue x 4 frames) ->
             thread distill-ipc writes length-prefixed frames to the Unix socket (reconnects every 1 s; full queue / no
             obs rows = drop, counted). No arena clone, no extra arena call under KWI45_LOCK on the collect thread.
          in-process mode (CPU builds only; check_mode refuses it on the CUDA build):
          -> pooled Arena (copy_state_from into a free arena of that team size; a new clone only while the pool is below
             `queue`) -> try_send on a bounded channel. Empty pool / try_lock miss / full channel = drop (counted): the
             collect thread never waits.
CPU teacher process (IPC mode: tmux v2i_teacher = experiments/v2i_teacher.sh -> `indococo-train-eval distill-teacher
  <rendered train toml>`, CPU RocketGPU build, CUDA_VISIBLE_DEVICES="", taskset 16-23, nice 19; capture off in this process)
  distill::ipc::serve: bind the socket, one trainer connection at a time (survives the per-chunk trainer restarts) ->
  decode_snap (validated: magic / version / counts / finite obs of width obs_size) -> pooled CPU arena of that team size ->
  ipc::apply (state set) -> the same teacher threads below; labels go back as (stream, action, trainer obs row) frames
  -> thread distill-ipc-rx on the trainer -> Ring. DISTILL_TEACHER counters every 60 s in exp_V2i/logs/teacher.log.
CPU teachers (threads named distill-chain-* / distill-plan-*, no GPU)
  obs = the trainer's rows when the snapshot carries them (IPC), else teacher env copy_state_from + CPU obs builder.
  Teacher / planner scratch envs are marked distill_capture_off, so rollouts never re-enter capture.
  stream A: Entry ->
            chain_search::plan_entry (pose search, 13 delays x 8 dirs), label only if a candidate lands armed; Link ->
            chain_search::plan (15 delays x 8 dirs x 3 rolls, max delay 24), label only if a link is valid. Winner ->
            controls of this step (a press at delay < 4 = the press, a later press = this step's wait / drive controls, no
            winner = the policy's own controls) -> distill::nearest_action -> one of the 90 actions.
  stream B: Planner (train.rs, the planner-bench code) with the newest checkpoint's actor + critic (re-checked every 5 min), K 4, M 2, PLAN_STRIDE 16,
            mix leaf (critic + ball physics), margin 0.1, decision delay 0; keep = nearest_action(policy controls); a label
            only when the planner overrides PPO's argmax.
  -> Ring (fixed capacity ring_cap, two FIFO halves, one per stream, oldest evicted)
learner (fork patch v2/patches/indococo-ppo-v2i-distill.patch, rlgymppo::distill::Source = distill::Hub)
  per PPO mini-batch, once the ring holds min_fill rows: batch rows (half per stream when both hold rows) ->
  CE = -mean log pi(teacher action | obs); w = min(0.05, 0.10 * ref / CE) with ref = mean |clipped surrogate| of the
  mini-batch (cap_ref "magnitude"; "signed" = |PPO policy loss|) -> loss += w * CE (one 4-scalar readback / mini-batch)
  -> metrics.jsonl: Distill/loss, weight_eff, cap_hit_rate (share of mini-batches where the 10% cap, not the 0.05 base,
     set w), ipc_connected, top1_agree, buf_len, chain_frac, planner_frac, labels_per_s, aux_share
     (= w * CE / ref, <= 0.10), ppo_pl_abs, ppo_pl_mag, aux_batches, {chain,planner}_{offered,dropped,searched,labels}
```

| piece | where | config |
|---|---|---|
| capture, pools, channels, Ring, nearest_action, capped_weight, Hub (Source impl, Distill/* report) | `src/distill.rs` | `[distill]` (`DistillCfg`) |
| capture call | `src/env.rs` `SharedInfo::pre_physics` (+ `CaptureState`, `fresh` set by `record_setter`) | |
| teacher threads, teacher env / obs | `src/bin/train.rs` `distill_teachers`, `teacher_env`, `teacher_obs` (started in `train_cfg` before the learner) | `chain_threads`, `chain_pool`, `planner_threads`, `planner_pool`, `plan_*` |
| aux CE in the PPO mini-batch, `PolicyLoss::surrogate_mag`, report hook | fork: `rlgymppo/src/lib.rs` (`distill` module), `agent/mod.rs`, `agent/ppo_loss.rs` | `weight`, `cap_frac`, `cap_ref`, `batch`, `min_fill`, `ring_cap` |
| IPC wire format, socket client (trainer) and server (teacher), CUDA guard (`cuda_sim_build`, `check_mode`) | `src/distill.rs` `ipc` module | `ipc` |
| teacher process entry, shared teacher threads, chain label | `src/bin/train.rs` `distill_teacher`, `spawn_teachers`, `chain_label`; launcher `experiments/v2i_teacher.sh` | |
| trainer obs stash | `src/obs.rs` `V2DefaultObs::build_obs` -> `src/env.rs` `TickResets::distill_obs` (IPC mode only) | |
| tests | `distill::tests` (cap, ring eviction / balance, action mapping incl. the sim check that the mapped action dodges like the raw search control as entry and as link, in-process refused on CUDA, label frame codec / garbage rejection, scratch envs never capture), `train.rs` `v2i_train_template_parses` (ipc set), `v2i_ipc_round_trip` (snapshot over a real socket pair -> rebuilt CPU arena equal state and 8-tick physics -> chain label -> label frame -> ring row = trainer obs) | |

Known limits (shortcuts in the code): the planner teacher reloads the newest checkpoint every 5 min (the trainer writes one per
100M chunk); in-process mode only: teacher obs come from a fresh obs builder (IPC ships the trainer's rows); IPC snapshots omit
wheel normals, the world contact normal and RocketGPU's internal V2e/V2f link-window state (contact is re-raycast next tick;
V2i runs with the link trigger off); planner rollouts past the root use the teacher's own obs builder; the snapshot arena is the env's CPU arena after the RocketGPU write-back;
armed landings are detected at step (8-tick) resolution; the ring is in memory and refills after each chunk restart.

**V2k (Titan chain-dash mechanics on top of V2j TS4; Emmett's spec from Chiefs' Titan replay stats, Gene / Emmett / Chiefs "Agreed lets do it", 2026-12-13).**
Rewards `experiments/v2k_ts4.toml` (extends `v2j_ts4.toml`), train template `experiments/train_v2k_ts4.toml` (= `train_v2j_ts4.toml` with the V2k reward file and
no critic warm-up: gamma 0.9975 and TICK_SKIP 4 are identical), launcher `experiments/v2k_ts4_launch.sh` (run dir `/opt/dlami/nvme/v2/v2k_ts4` symlinked at
`~/ippo_runs/v2k_ts4`, tmux `v2k_ts4`, `START_CK` = newest `v2j_ts4` checkpoint, `START` read from its `stats.toml`, 4000 x 300k = 1,200M steps, `save_every` 50M).
Data flow: RocketGPU tick -> per-tick V2e ring (now also `right_z`, `roll_rate`, `yaw_slip_deg`, `is_jumping`) -> `samples_from_trace` ->
`TickSample` -> `ChainDashTracker::step_v2e` (V2j guards first) -> `V2ePay` (new `tilt`, `alt` components + counters) -> `ChainDash` reward and its `extra_metrics`.
- **Trace patch** `v2/patches/rocketgpu-v2k-roll.patch` (applied by `v2/setup_third_party.sh` after the V2j pose patch, `V2K_ROLL_PATCH=0` skips it; `rocketgpu-v2j-pose.patch` is untouched):
  `V2eTickSnap` / `RgV2eSnap` / shim / ISPC mirror gain `right_z` (= `basis_right.z`), `roll_rate` (= `ang_vel . basis_forward`, rad/s), `yaw_slip_deg` (XY angle forward vs
  velocity, 0 below 100 uu/s) and `is_jumping` (the game's jump-in-progress flag). Roll = `atan2(-right_z, up_z)` degrees (the `dodge_split` convention). The deploy
  stub (`v2e_rlbot_stub.rs StubSnap`) carries the same fields zero-filled, so the `rlbot` build is unchanged; the handbrake is deliberately not traced.
  Without the patch (V2K_ROLL_PATCH=0) the new fields read 0: no tilt / alt pay, hops are never detected (all links x1).
- **Terms** (`ChainDashParams v2k_*`, defaults = V2j: hop x1, bonuses 0), all inside the V2j guards (a failed touchdown pays and tilts nothing):
  - `v2k_hop_link_mult` 0.25: a link whose dodge came after a jump (`is_jumping` rose) since the previous floor touchdown pays x0.25 (net-gain pay and the flat 2nd+ link bonus); a dodge-only link
    (rock dodge off two wheels, no jump) x1.
  - `v2k_tilt_bonus` 0.4: a guarded touchdown with `|roll|` in [10, 28] deg, `|roll rate|` >= 2.5 rad/s and `yaw slip` <= 25 deg pays +0.4 x that touchdown's own pay (lone / entry wavedash pay
    or the settled link pay), so it is never paid without a real speed gain. No handbrake gate (Titan holds it on ~50% of chain entries / ~35% of mid-links); the slip gate rejects flat sideways skids.
  - `v2k_alt_bonus` 0.3: a dodge-only 2nd+ link whose touchdown roll has the opposite sign of the chain's previous touchdown roll, both `|roll|` >= 8 deg (`v2k_alt_min_deg`), pays +0.3 x that link's pay.
- **Metrics** (chain_dash `extra_metrics`, logged under the `V2h/` prefix next to `V2h/chain pay share link`): `V2h/chain pay share tilt` / `alt`, `V2h/tilted landing share` (qualifying / scored touchdowns),
  `V2h/alternating tilt link share` (alternating / eligible dodge-only 2nd+ links), `V2h/hop link share` (hop-interrupted / links). At the v2k_ts4 start (seed v2j_ts4 ck 1797181740, 76,062.5M): tilted ~33%, hop ~55%, alt ~20%.
- **Launch**: the launcher copies the predecessor's `policy_versions` (past-self opponents, <= START) into the new run; without them every opponent rollout is TM13 / TM3_final with
  live-Galactus drills (~6k SPS vs ~45k) until the first 250M-step version is saved (a first start without them was stopped after 10 iterations and restarted with them).
- **Tests**: `rewards::chain_dash v2k_*` (flat 2 deg / over-rolled 45 deg / slow roll / yaw slip 30 deg / inverted up.z get no tilt, 16 deg + 3.5 rad/s gets exactly 0.4 x pay, +15 -> -16 gets +30%, same side / |roll| < 8 / hop link do not,
  hop link = x0.25 incl. the flat bonus, defaults = V2j), `rewards::config v2k_ts4_reward_template`, `setters v2k_ts4_train_template_mix`.
- Known limits: roll / roll rate / slip are sampled at the touchdown tick (V2k-b reads roll / rate over +-2 ticks, below); `is_jumping` marks a hop only once the jump is in progress (a jump + dodge in the same tick is a
  rock dodge); the alternating bonus needs the previous touchdown in the same chain; the tilt bonus rides on the (small) lone-wavedash / link pay, so its absolute size is modest by design.

**V2k-d (bigger per-link pay: dodge-only link base x12.0 so one dodge-only first link pays ~3x one mean entry, chain-length ramp; Emmett's per-link spec, Gene "uh yeah lets increase payouts per link", 2026-12-13, hot restart from v2kc_ts4).**
Rewards `experiments/v2kd_ts4.toml` (extends `v2kc_ts4.toml`), train template `experiments/train_v2kd_ts4.toml` (= `train_v2kc_ts4.toml` with only the reward file changed),
launcher `experiments/v2kd_ts4_launch.sh` (run dir `/opt/dlami/nvme/v2/v2kd_ts4` symlinked at `~/ippo_runs/v2kd_ts4`, tmux `v2kd_ts4`, `START_CK` = newest numeric
`v2kc_ts4` checkpoint with actor, critic and optimizer states, its `policy_versions` copied in, binary `/opt/dlami/nvme/v2/ts4_v2kd_bin/indococo-train` from `v2kd_src` into `v2kd_tgt`).
Rollback stays `v2kb_seed/1797194517`. Why per-link pay: the chain-dash share is a per-step average, and links are rare (~0.5/min), so raising the share needs paying lone tilted
dashes more (the wrong habit); what matters for rare events is the size of each payout.
- **Link base**: `v2kc_dodge_link_mult` 2.0 -> 12.0 (dodge-only links). Sizing from v2kc_ts4's last 50 iterations: mean link pay / mean entry pay per event =
  (link share / link events per min) / (entry share / wavedash events per min) = 0.336 (shares `V2h/chain pay share link|entry`, events the mode-mix-weighted
  `Events/Chain dashes|Wavedashes (tick) per min`, mix 1v1/2v2/3v3 = 0.20/0.35/0.45). Hop links were 33.5% of links and pay 0.1 x the unscaled base vs 2.0 for dodge-only,
  so a dodge-only link pays ~1.466 x the average link = ~0.49 x a mean entry; 2.0 x 3 / 0.49 = 12.2, rounded to 12.0. shortcut: per-event pay inferred from aggregate shares and
  tick-detector event rates (no per-event pay is logged), hop and dodge-only links assumed equal unscaled base; log per-event pay if the link share disagrees.
- **Chain-length ramp** (`v2kd_link_ramp`, `v2kd_link_ramp_step` 0.5, `v2kd_link_ramp_cap` 3.0; `ChainDashParams::v2kd_ramp`): dodge-only link k (k = 1 = first link after the
  entry, `pend_idx`) multiplies its net-gain base by min(3, 1 + 0.5 (k - 1)): 1, 1.5, 2, 2.5, 3, 3... The link tilt x2.0 and alternating x1.5 multiply the ramped base.
  The flat V2f 2nd+ link bonus and V2h landing bonus are not ramped.
- **Hop links**: `v2kd_hop_of_dodge_base` = true makes a hop link pay `v2k_hop_link_mult` 0.1 x the unramped dodge base (12.0), i.e. 0.1 of a dodge-only first link and never
  ramped. Choice: "hop links x0.1" is kept as a ratio to the dodge-only link (as in V2k / V2k-b), so hop links now pay 1.2 x the unscaled base = 12 x their V2k-c pay
  (V2k-c kept them at 0.1 x unscaled). Hop links are ~1/3 of links, so this is a real increase; revisit if hop links grow.
- Unchanged from V2k-c: entry tilt 2.0, alternating 1.5, escape-hold guard, all V2j pose / gap guards. New params default off, so V2j..V2k-c configs are unchanged.
- **New metrics**: `V2h/chain pay share total` (entry + link + landing + link tilt + entry tilt + alt, share of the step's |reward|), `V2h/links per chain` (links of the chains
  that ended in the step / those chains, incl. chains with 0 links and links that later failed a guard), `V2h/link k share 1..4`, `V2h/link k share 5+` (settled links by index k),
  `V2h/mean link ramp mult` (mean ramp of settled dodge-only links). The tracker logs them in its own `ChainLog`, reset per `step_v2e` call.
- **Tests**: `rewards::chain_dash v2kd_*` (ramp schedule 1, 1.5, 2, 2.5, 3, 3; entry + 6 dodge-only links: link k pays 6 x ramp(k) x its V2k-c pay, tilt / alt likewise, entry
  unchanged; hopped 2nd and 5th links pay 12 x their V2k-c pay; chain-end / link-index logging; defaults = V2k-c), `rewards::config v2kd_ts4_reward_template`,
  `setters v2kd_ts4_train_template_mix`.
- Known limits: links per chain counts 0-link chains, so it reads lower than links per *linked* chain; the per-event sizing is an estimate (see shortcut).

**V2k-d fix (hop links pinned to V2k-c pay, hop link resets the ramp; Emmett, within the Gene-approved V2k-d spec "hop links stay 0.1x", 2026-12-14, applied at v2kd_ts4's next 50M save).**
- **Hop pay**: experiments/v2kd_ts4.toml sets v2kd_hop_of_dodge_base = false (was true). With it off, a hop-interrupted link pays v2k_hop_link_mult 0.1 x the
  unscaled base, exactly V2k-c's hop pay (the launched V2k-d paid 0.1 x 12.0 = 12 x that). The flat V2f 2nd+ link bonus on hops was always x v2k_hop_link_mult.
  No code change for hop pay. The run dir copy cfg/experiments/v2kd_ts4.toml is what rewards_v2kd_ts4.toml extends, so the swap must update that copy.
- **Ramp reset**: new V2eChain.ramp_k = dodge-only links since the entry or the last hop link. A hop link sets it to 0, a dodge-only link increments it, and the
  ramp uses ramp_k instead of the chain link index link_idx (which still counts hops and still drives the V2f 2nd+ bonus and the link k share logging).
  Before, k = link_idx, so a hop kept the ramp going (three dodge links, a hop, then a dodge paid that dodge as k = 5). Chain ends reset V2eChain (Default), so ramp_k = 0.
- Unchanged: dodge-only link base x12.0, ramp 1 + 0.5 (k - 1) capped 3x, entry tilt 2.0, alternating 1.5, escape-hold guard, all pose / gap guards.
- Tests: v2kd_fix_hop_links_pay_v2kc_hop_pay (hop pay fixed V2k-d == V2k-c at hop positions 1, 2, 3, 5, links and tilt; launched config paid x12),
  v2kd_fix_hop_link_resets_the_ramp (3 dodge links, hop, 2 dodge links: ramps 1, 1.5, 2, hop, 1, 1.5); v2kd_links_ramp_and_hops_tenth_of_dodge_base and
  rewards::config v2kd_ts4_reward_template updated to the pinned hop pay.

**Chain-dash acceleration logging + dashboard panel (Gene "Also add acceleration to dashboard gui, that will tell us whether we are chaindashing correctly", 2026-12-14).**
Logging only: no reward pay changes. The metrics show whether chain links speed the car up (real chain dashes) or keep it at top speed (farming the `v_xy >= 2000`
escape clause). They are written only by a trainer built from this commit, so the running v2kd_ts4 trainer does not log them until its next restart on a new build.
- **Pipeline**: per-tick trace -> `ChainDashTracker::step_v2e` -> on each settled link (`pend_idx >= 1`, the same set as the V2k-d link k histogram) the tracker adds
  dv_xy = v_xy at the settle tick - v_xy just before the link's dodge (`pend_start`), signed, to `ChainLog` (dodge-only and hop separately, `pend_hop`); on each chain end
  (demo, new non-link dodge, failed link guard, dirty touchdown, link-window timeout) `ChainLog::end_chain_speed` records the chain's `start_speed` (v_xy before the entry
  dodge) and `last_land_speed` (v_xy at the last clean floor touchdown) for chains with >= 1 link -> `ChainDash::extra_metrics` -> `combined.rs` reports `V2h/<key>` as the
  average over the steps that had such a link / chain -> `metrics.jsonl` -> dashboard `snap.sh` slim extract -> `render_v2.py`.
- **New metrics** (none of these existed before; the closest were `Player/Speed`, an overall average, and `Events/Chain length`):
  `V2h/link dv_xy mean`, `V2h/link dv_xy mean dodge`, `V2h/link dv_xy mean hop` (uu/s gained per settled link), `V2h/chain entry speed`, `V2h/chain exit speed` (uu/s),
  `V2h/link speed-gain frac` (share of settled links with dv_xy >= `v2j_min_gain` 200), `V2h/link fast-clause-only frac` (share with dv_xy < 200 that passed only via
  v_xy >= `v2j_escape_speed` 2000).
- **Dashboard** (`/workspace/dash/snap.sh` + `render_v2.py`, not in the repo; backups `*.bak_accel_20261214`): a new row of 3 panels appended below the V2j extra row, same
  style, canvas 2000x2380; everything above keeps its pixel position, and the hardware strip is unchanged. Panels: "Chain-dash acceleration: speed gained per link (dv_xy)"
  (all / dodge-only / hop, with 0 and +200 reference lines), "Chain-dash acceleration: chain entry vs exit speed" (twin axis: exit - entry), and "Chain-dash acceleration:
  real speed-gain vs fast-clause-only links" (%). Until the keys appear, each panel shows "pending next restart". `DASH_ACCEL=0` hides the row. `snap.sh` now also pulls the
  7 new keys.
- **Test**: `rewards::chain_dash accel_logging_link_dv_chain_speeds_and_fast_clause` (entry + 2 dodge links +250 each: dv 250, entry 600 -> exit 1350; hopped 2nd link goes to
  the hop split; supersonic +50 links at >= 2000: dv 50, gain frac 0, fast-only 2/2).
- Known limits: shortcut: like the other V2h rates, each metric is a per-step mean averaged over steps, not weighted by links per step; weight by counts if steps with many
  links matter. dv_xy is horizontal speed change (not forward speed), and a link that settles at the next dodge measures speed at that dodge tick. Chains still active at an
  episode reset are not counted as ended (same as `links per chain`).

**V2k-e (STAGED, not launched; Emmett's restart spec after V2k-d lost its H2H vs `1797194517`, 2026-12-14; Gene has not approved the restart).**
Rewards `experiments/v2ke_ts4.toml` (extends `v2kd_ts4.toml`), train template `experiments/train_v2ke_ts4.toml` (= `train_v2kd_ts4.toml` with the reward file and
`keep_checkpoints` 3 -> 10), launcher `experiments/v2ke_ts4_launch.sh` (run dir `/opt/dlami/nvme/v2/v2ke_ts4` symlinked at `~/ippo_runs/v2ke_ts4`, refuses a run dir off the
NVMe volume, tmux `v2ke_ts4`, `START_CK` pinned to `v2kc_ts4/checkpoints/1797221072` (76,763.9M, the V2k-c save V2k-d started from) with actor, critic and Adam states,
`v2kc_ts4` `policy_versions` copied in, binary `/opt/dlami/nvme/v2/ts4_v2ke_bin/indococo-train`), H2H gate `experiments/v2ke_h2h_gate.sh <checkpoint> [out]`.
- **Link pay**: `v2kc_dodge_link_mult` 12.0 -> 2.5 (Emmett rev 10:27: ~geometric midpoint of V2k-c's healthy ~1.8 effective (2.0 x ~0.89 regulator) and V2k-d's collapsed ~3.6 (12 x ~0.3)); ramp `v2kd_link_ramp_step` 0.25, `v2kd_link_ramp_cap` 2.0 (1, 1.25, 1.5, 1.75, 2, 2...). Hop links unchanged (V2k-c pay, no ramp,
  reset `ramp_k`).
- **Gain-only links** (`v2ke_link_gain_only`, `ChainDashParams::v2ke_gain_ok`): in `step_v2e`'s settle block, dv = v_xy at the settle tick - `pend_start` (the same dv as the
  acceleration logging). dv >= `v2j_min_gain` (200) -> `link_mult` 1. Otherwise the link stays in the chain (the `v2j_escape_speed` 2000 clause still passes the V2j guard)
  but `link_mult` 0: no net-gain base (so no link tilt / alternating, which multiply it), no V2f flat and no V2h landing bonus; its high-water increment is still credited, so a
  later link never pays it; a dodge-only unpaid link undoes its `ramp_k` step (the next dodge-only link keeps its k). `V2h/link fast-clause-only frac` keeps counting such links.
  The V2k-c escape-hold guard only acts on fast-clause links, so it no longer moves pay.
- **Hold tier** (off: `v2ke_hold_link_mult` 0.0 = exactly the strict rule; planned 0.25): a dodge-only link that fails the gain rule pays `link_mult` = `v2ke_hold_link_mult`
  (x its whole normal ramped pay incl. tilt / alt / flat bonuses, and it advances the ramp) when `pend_start` >= `v2ke_hold_min_speed` (2000), dv >= 0, and
  the horizontal car velocity heads toward the ball OR its own net: `v2ke_hold_cos` = max(cos(v, car -> ball), cos(v, car -> own goal center (0, -`attack_sign` x `BACK_WALL_Y`):
  blue y -5120, orange y +5120)) >= `v2ke_hold_min_cos` (0.5 = 60 deg; team decision 2026-12-14, Chiefs' Titan data: ~68.8% of Titan's 2000+ no-speed-loss non-kickoff
  links vs 44.9% for ball-only 45 deg, `/workspace/replay-analysis/chain_curriculum/titan_highspeed_link_direction/findings.md`; read from the decision-end `StateView`,
  shortcut: not the settle tick). Hops: strict.
  Metric `V2h/link hold-paid frac` (hold-paid / settled links).
- **Share limiter** (`v2ke_share_cap` 0.02, just under V2k-d's 2.0-2.4% collapse share, above V2k-c's ~1.4%; a backstop not the guard, `ShareLimiter` in chain_dash.rs, cap set by `rewards/config.rs` via `set_share_limiter_cap`, asserted in [0, 1)): pipeline
  `CombinedReward::get_rewards` (v2e chain branch) -> per step |chain_dash weighted| and the summed |weighted| of all terms -> `share_limiter_observe(team::global_step(), ..)`
  adds them as fixed-point integers to the bucket of the current learner step count (published once per iteration) -> when the step count changes, the closed bucket's raw share
  (chain sum / that bucket's scale, ratio of sums) enters an EMA (0.2 per iteration) -> next scale = 1 at or below the cap, else cap (1 - s) / ((1 - cap) s) (floor 0.01) ->
  `ChainDash::get_rewards` multiplies all chain pay and the no-dodge cost by `share_limiter_scale(global_step)`. Deterministic: integer sums commute, the scale is constant within an
  iteration. No step source (h2h, tests) = scale 1. Metrics `V2h/chain share limiter scale`, `V2h/chain share limiter raw share`.
- **Kept**: the V2e regulator (`v2e_reg_hard` 0.03, per-step EMA, `V2e/Chain regulator mult`) is inherited unchanged. In V2k-d it held `RewardShare/chain_dash` at ~2.0-2.4%
  (mult 0.23-0.39 by 77,450M), and it trims even below its cap (0.89 at V2k-c's 1.4%). `V2h/chain pay share total` spiked to 30-60% on single iterations while
  `RewardShare/chain_dash` stayed ~2%: it ignores `setter_scale` (likely the Galactus drills, where chain pay is zeroed). Read `RewardShare/chain_dash` for the real share.
- **Step-up** (every mode >= 45% vs 1797194517 at +100M and +200M), config only: base 3.0 (`v2kc_dodge_link_mult = 3.0`), then the hold tier at 0.25 (`v2ke_hold_link_mult = 0.25`; gate ball or own net within 60 deg).
- **Checkpoints**: one save is 182M on EC2 (actor 31M, critic 31M, policy / value Adam 61M each); 10 kept = ~1.8G vs 34G free on `/opt/dlami/nvme` (2026-12-14).
- **H2H gate** (rev 4 / rev 5; rev 6 below replaces it): 3v3, then 1v1, then 2v2, 216 games, 8 threads vs `v2kb_seed/1797194517`, `win_rate_decisive`, stops at the first mode below 45%; exit 0 pass, 1 below, 2 error.
  It only reads; nothing is wired to stop training.
- **Tests**: `rewards::chain_dash v2ke_*` (defaults off; base 2.5 / ramp 0.25 cap 2 vs V2k-c; fast-clause links pay 0 but are logged; an unpaid link takes no ramp step and no flat
  bonus; hold predicate and tracker: 0.25x toward the ball or (ball behind) toward the own net, 0 by default, away from both, on speed loss or as a hop;
  hold heading: own net with the ball behind passes, 55 deg off the ball passes, 65 deg off both fails, opponent goal with the ball to the side fails, blue -y / orange +y own nets; limiter closed form, no-op below the cap, holds the cap above it, order
  independent), `rewards::config v2ke_ts4_reward_template`, `setters v2ke_ts4_train_template_mix`.

**V2k-e rev 4 (still STAGED, not launched; Emmett's steers + the replay analyst's seed-timing steer, 2026-12-14).** Same files; adds to `v2ke_ts4.toml`
`v2ke_defer_entry_pay`, `v2ke_cancel_guard`, `v2ke_quick_mult` 1.5 / `v2ke_quick_full_ticks` 20 / `v2ke_quick_zero_ticks` 40 and `[setter_scale.chain_link_drill]`,
and to `train_v2ke_ts4.toml` the `chain_link_drill` setter entry. All new params default off (false / 1.0): every other config behaves exactly as before.
- **Deferred entry pay** (`v2ke_defer_entry_pay`): the whole entry pay of a chain start (its lone-wavedash pay and its entry tilt bonus) is held on the chain
  (`V2eChain.held_wd` / `held_tilt`, `entry_held`) instead of paid. Data path in `step_v2e`: the entry touchdown's wavedash block holds the pay when it opens a chain
  (or counts a drop at once when no chain opens, start >= `v2e_chain_start_max` 1600); the entry's tilt window (`TiltWindow`, +-2 ticks around the touchdown) closes a few
  ticks later and adds its bonus to the held pot only if the same chain is still open (chain serial `seq` guards a stale window; `entry_tilt_n` still counts the pose).
  The first link with `link_mult` > 0 (a paid link: gain rule or hold tier) pays the pot once on its settle step, into the usual `wavedash` / `entry_tilt` buckets. An
  unpaid escape-clause link does not release it; any chain end (link-window timeout, failed guard, dirty touchdown) drops it. So a start that never gets a paid link pays 0,
  and lone wavedashes no longer pay on their own in V2k-e. Metric `V2h/entry pay deferred-dropped frac` = dropped / (dropped + released).
- **Flip-cancel guard** (`v2ke_cancel_guard`): before rev 4 a cancelled diagonal / forward dodge could count as an entry (the impulse is applied at the press; the guards read
  only wheels, z, up.z, speed and timing; nothing read the stick). Signal: `CarView::pitch_choice` (new, from `car.controls.pitch` = the pitch input queued for the next
  decision). RocketSim (Car.cpp, flip torque) cancels a flip while `isFlipping` when the pitch input has the sign that opposes the dodge's pitch torque (torque.y = -pitch at
  the press). `v2ke_cancelled(dodge_pitch, pitch)`: |pitch at the press| >= 0.5 and a later decision's |pitch| >= 0.5 with the opposite sign, before the touchdown. A flagged dodge
  cannot settle as a clean touchdown, so it is never an entry or a link landing and its chain ends. Side dodges (pitch 0 at the press) cannot be cancelled.
  shortcut: read once per decision (TICK_SKIP ticks) and needs both |pitch| >= 0.5, so a half cancel or one reversed for under a decision is missed; upgrade to a per-tick
  trace field if replays show them.
- **Barrel roll** (re-jump off a landing, then a side dodge): no new term. Covered by the V2j guards when it pops above z 40 (pays nothing, its chain ends, the held entry pay
  drops); a low one (peak <= 40, upright) still passes as a hop link at the V2k-c hop pay (0.1 x the unscaled base) since the trace has no dodge direction.
- **Quick re-dodge** (`v2ke_quick_mult`): a PAID dodge-only link (hop links stay x1) whose dodge press comes <= 20 ticks after the previous floor touchdown (`V2eChain.link_gap`, ticks
  from `last_floor_land` to the dodge) pays x1.5, linear to x1.0 at 40 ticks, x1 after. It multiplies the chain ramp, and ramp x quick is capped at `v2kd_link_ramp_cap`
  (2.0; `v2ke_ramp_quick`). Unpaid links stay 0. It rides in `base_mult`, so the link tilt / alternating bonuses scale with it and the share limiter / regulator apply
  after it. Metric `V2h/link quick mult mean` (paid links).
- **Titan seeded link drill** (`kind = "chain_link_drill"`, `src/chain_seed.rs` `ChainSeed` with `timeout_s` > 0; label `chain_seed::LINK_DRILL`):
  - Seeds: Chiefs' `titan_link_seed_states_with_dodge_dir.csv` bundled as `assets/chain_seed/titan_link_seeds.csv` and compiled in (`include_str!`, parsed once by
    `link_seeds()`, so a missing file fails the build, not the run): 1488 `land` rows (the first floor-pose replay frame at or after the dash touchdown, ~4-tick resolution,
    rocked onto two wheels, median up_z 0.945) + 1488 `pre` rows (unused here).
  - Sampling: per episode, cars 0 / 1 each draw a `land` row with `speed_weighted_pick` (weight `slow_weight` 3 when the row's v_xy < `slow_below` 1800, else 1), from the
    env's seeded RNG (deterministic per worker seed).
  - Spawn AS-IS (no step back, no press-roll filter, no roll shift): `link_seed_car` places the car at a point 1500-3500 uu behind the ball (blue -y side, orange +y, +-30 deg),
    z = seed z; the seed's velocity, angular velocity (rad/s) and orientation are rotated about z so its velocity heads at the ball; boost 0-50. Orientation: replay quaternion
    (x, y, z, w) -> `galactus_drill::quat_mat` (columns forward / right / up). Jump / flip flags clear, contacts set on the first tick.
  - Tracker: `CombinedReward::reset` sees the setter label and calls `arm_chain_seed` on every term (forwarded by the zero-sum / team / tm8 wrappers);
    `ChainDashTracker::arm_seed` opens the chain at the spawn tick as an already-landed entry, ready for link 1 (start = high-water = seed v_xy, `last_floor_land` = spawn
    tick, even above 1600). Nothing is held, so the drill has no deferred entry pay to release (deliberate: the seed's entry was Titan's, not the policy's). The settle from the
    rocked pose onto 4 wheels does not end the chain. The first dodge within the 0.3 s link window that gains >= 200 uu/s is a paid link.
  - Reward: `[setter_scale.chain_link_drill]` zeroes every weighted term but `chain_dash`, for every car (2v2 / 3v3 support spawns included). What stays on: the whole
    chain_dash term (link base x ramp x quick, link tilt, alternating, V2f flat / V2h landing bonuses, the no-dodge cost, and entry pay of a later new chain, deferred as above).
    Drill steps are left out of the V2e regulator and the share limiter (`CombinedReward` skips `chain_share` when the setter is the drill), so the drill's ~100% chain
    share cannot cut normal-play chain pay. `V2h/chain pay share` is logged per `@chain_seed` / `@chain_link_drill` / `@other`; `RewardShare/*` still includes drill steps.
  - Episode: `SharedInfo::start_link_drill` -> `LinkDrillMon`. Truncates after `timeout_s` 3 s (90 decisions at TS4); ends early, terminal, with no reward term, for
    cars 0 / 1, on a plain re-jump (an `is_jumping` rise without a dodge start) within `REJUMP_TICKS` 24 ticks of a touchdown (spawn = touchdown; the stop fires at the
    re-jump's landing, so a jump followed by a dodge is fine) or `STALL_TICKS` 72 ticks after a touchdown with no dodge. Fed from the V2e trace ticks (decision-end state
    without one) in `DrillEnd::is_terminal` / `BotTruncate`; any other episode has no monitor, so normal play is unaffected. Metrics `LinkDrill/rejump end share`,
    `LinkDrill/stall end share`.
  - Mix: 12% of the self-play mix in every mode, 12% vs past in 1v1 / 3v3 and vs TM13 / TM3_final in 3v3 (weight 0.1405, `mode_weights` 2v2 0.1323, `opp_weights` past
    0.15, TM13 / TM3_final 0.1595), taken proportionally from every other entry (selection normalizes by the total); the other opponent contexts land at ~10.7-12.6%.
  - Launch mix fix (approved cap: Titan-seeded episodes <= 22% of self-play): the V2g `chain_seed` weight 0.164 -> 0.11 in `train_v2ke_ts4.toml` (with 0.164 the
    seeded share was ~25.3% in 1v1 / 3v3 and ~26.1% in 2v2). Now chain_seed + drill = 21.40% of 1v1 / 3v3 self-play (chain_seed ~9.4%) and 21.98% of 2v2 self-play
    (chain_seed ~10.0%; 2v2 binds, since its replay entry is off); the drill weights above were re-derived to stay at 12%. `setters v2ke_ts4_train_template_mix`
    asserts 20% < seeded share <= 22% in every self-play mode. (`train_v2ke_ts4.toml` header wording fixed: link base 2.5 via `v2kc_dodge_link_mult`, share cap 0.02.)
- **Tests**: `rewards::chain_dash v2ke_rev4_defaults_off_identical`, `v2ke_defer_*` (no link pays 0; paid once on the first paid link; unpaid fast-clause link does not
  release), `v2ke_quick_redodge_mult`, `v2ke_flip_cancelled_dodge_is_never_an_entry`, `v2ke_barrel_roll_after_rejump_pays_nothing`,
  `v2ke_drill_seed_next_dodge_is_a_paid_link`; `chain_seed speed_weighted_pick_slow_3x_deterministic`, `seed_quaternion_is_xyzw`, `link_drill_end_rules`;
  `env link_drill_rules_only_in_drill_episodes`, `link_drill_setter_spawns_seed_as_is`; `rewards::combined link_drill_setter_scale_keeps_only_chain_dash`;
  `rewards::config v2ke_ts4_reward_template` and `setters v2ke_ts4_train_template_mix` (updated).

**V2k-e rev 5 (STAGED, not launched; Emmett's review 2026-12-14 after V2k-e's first ~800M showed `RewardShare/chain_dash` ~0.0002 and ~99.7% of held entries dropped,
plus every drill episode ending at the 72-tick stall).** Same files; adds `v2ke_entry_pay_now_frac = 0.3` to `v2ke_ts4.toml`; the drill change is code only.
- **Partial immediate entry pay** (`v2ke_entry_pay_now_frac`, default 0.0 = rev 4 bit for bit; ignored when `v2ke_defer_entry_pay` is false; must be in [0, 1], asserted where
  chain_dash is built in `rewards/config.rs`). Data path in `step_v2e`: at a chain start's entry touchdown (lone-wavedash block, chain open) `frac x w` goes to `pay.wavedash`
  at once and `w - frac x w` to `V2eChain.held_wd`; when the entry's tilt window closes (`v2kb_close_tilt`, same chain still open and holding) `frac x amt` goes to
  `pay.entry_tilt` and the rest to `held_tilt`. The first PAID link releases the held part exactly as rev 4; any chain end drops only the held part. So with 0.3 a start
  pays 30% of its rev 3 entry pay at the start and 70% on its first paid link, and a start that never links pays exactly 30%. A wavedash that opens no chain
  (start >= `v2e_chain_start_max`) still pays 0. shortcut: a chain ending inside the +-2 tick tilt window also loses the tilt's now-part (rev 4 gating kept).
- **Metrics**: `V2h/entry pay deferred-dropped frac` now measures the HELD part by amount: |held dropped| / (|held dropped| + |held released|) (`ChainLog.entry_held_dropped` /
  `entry_held_released`; the now-part and no-chain wavedashes are not in it; rev 4 logged counts). New `V2h/chain starts per car-min` = entry touchdowns that open a chain
  (`ChainLog.chain_start_n`, counted with or without deferral) / cars x 30 decisions/s x 60, averaged over every step. Guardrail (Emmett): if it climbs vs V2k-c while
  `V2h/links per chain` stays flat, set the frac back to 0.0. V2k-c never logged it; compare against V2k-c's `Events/Wavedashes (tick) per min @nvn` minus
  `Events/Chain dashes (tick) per min @nvn` (non-link wavedash landings, the closest V2k-c series) or against V2k-e rev 5's own first 50M. shortcut: includes drill /
  chain_seed steps.
- **Per-car link-drill stops** (`src/chain_seed.rs` `LinkDrillMon`): each `DrillCar` now has its own sticky `stop` (re-jump within 24 ticks of a touchdown, or 72 ticks after a
  touchdown with no dodge); the episode ends only once EVERY seeded car has stopped (or at the 3 s timeout), and its recorded reason is car 0's. Rev 4 ended the episode at the
  first car's stop, so a frozen opponent / non-chaining car 1 ended every drill at ~72 ticks before car 0 could link. New `car_stops()` / `steps()` feed
  `SharedInfo::record_setter`: `LinkDrill/episode decisions` (decisions fed before the end) and `LinkDrill/car stall share` (seeded cars stopped by their own stall rule / cars),
  next to the existing end-reason shares.
- **Tests**: `rewards::chain_dash v2ke5_entry_30_now_70_on_first_paid_link`, `v2ke5_start_without_link_pays_exactly_30`, `v2ke5_frac0_is_rev4_and_ignored_without_defer`
  (the rev 4 `v2ke_defer_*` tests still pin rev 4 at the default 0.0); `chain_seed link_drill_end_rules` (+ 2-car case: car 1 parked, car 0 dodged at 50, episode ends only at
  car 0's own stall, tick 153-156); `rewards::config v2ke_ts4_reward_template` (frac 0.3, v2kd_ts4 0.0).

**V2k-e rev 6 (STAGED, not launched; Emmett 2026-12-14 after rev 5 was stopped by its 45% gate at its first save: 1v1 44.4%, while the drill's non-stall share only moved
1.9% -> 2.3%).** Same files plus the gate scripts; adds `v2ke_drill_link_mult = 2.0` to `v2ke_ts4.toml`. Run dir `/opt/dlami/nvme/v2/v2ke6_ts4` (`~/ippo_runs/v2ke6_ts4`),
tmux `v2ke6_ts4` + `v2ke6_gate`, binary `/opt/dlami/nvme/v2/ts4_v2ke6_bin/indococo-train`, seed chosen by `START=v2ke5|v2kc` in `~/ippo_runs/launch_rev6.sh` on EC2
(default `v2ke5`: rev 5's 50M save `/opt/dlami/nvme/v2/v2ke5_ts4/checkpoints/1797269846`, 76,814.0M, with v2ke5_ts4's `policy_versions` and `opponents/`; `v2kc`: the V2k-c save
`v2kc_ts4/checkpoints/1797221072` with V2k-c `policy_versions`), actor + critic + Adam states either way; `DRY_RUN=1` = checks only (both seed sets are checked every time).
- **2x link pay inside the Titan link drill only** (`[chain_dash] v2ke_drill_link_mult`, default 1.0 = rev 5 bit for bit; finite and >= 0, asserted where chain_dash is built in
  `rewards/config.rs`). Data path: the drill setter (`chain_seed.rs`, `kind = "chain_link_drill"`) starts the episode -> `CombinedReward::reset` sees
  `setter_kind() == LINK_DRILL` and calls `arm_chain_seed` -> `ChainDashTracker::arm_seed` arms the seeded cars and sets `ChainDashTracker.drill` (only the drill
  arms seeds; `reset` clears it at the next episode). In `step_v2e`, `drill_mult = v2ke_drill_link_mult` if `drill` else 1, and a settled paid link's net-gain base
  (`inc / max speed x taper x dir x v2e_link_scale x base_mult (dodge base x ramp x quick, or the hop base) x link_mult (gain / hold)`) is x `drill_mult`. The link tilt
  window and the alternating-tilt bonus are computed from that base, so they double too; entry pay, the V2f flat / V2h landing bonuses, the clawback and the no-dodge cost do
  not. In a drill episode every other weighted term is already x0 (`[setter_scale.chain_link_drill]`), and drill steps stay out of the V2e regulator and the 2% share
  limiter (`combined.rs`: `setter == LINK_DRILL` skips both), so the 2x cannot scale normal-play chain pay down. Normal play is unchanged (same 2% cap).
  shortcut: the multiplier applies to every car's paid links on drill steps (only seeded cars 0 / 1 can link there in practice).
- **Learner-only drill metric** (`env.rs`): `SharedInfo::start_link_drill` stores `link_drill_learners = drill_learners(cars, opponent team)` from
  `setters::with_current_opponent` (the trainer's pick hook sets `(name, old_team)` once per rollout; `None` = self-play). Seeded car `i` is on team `i` (cars are
  Blue, Orange, ... in `create_env_sized`): self-play -> both learn; against a frozen opponent (past / TM13 / TM3_final / Galactus) -> only the car NOT on `old_team`
  (`old_team` is random per rollout, so this is car 0 or car 1, not always car 0). At the next `record_setter` the drill's per-car stops feed
  `LinkDrill/learner stall share` (learning cars whose own stop was the 72-tick stall / learning cars) and `LinkDrill/learner nonstall share` (1 - that; re-jump or
  timeout), beside the all-car `LinkDrill/car stall share`. shortcut: assumes the two seeded cars are 0 = blue / 1 = orange; read the cars' teams if the drill ever seeds more.
- **H2H gate, rev 6 rule** (`experiments/v2ke_gate_watch.sh` + `experiments/v2ke_h2h_gate.sh`, now versioned here; Emmett, relative to the V2k-c start save's own score
  vs `1797194517`: 3v3 46.3%, 1v1 48.1%, 2v2 49.1%, +-6.7 pts at 216 games). `v2ke_h2h_gate.sh <ckpt>` only measures: every mode (3v3, 1v1, 2v2; no early stop), 216
  games, 8 threads, nice 19, one `RESULT <ckpt> <n>v<n> wins=W losses=L draws=D wr=<win_rate_decisive>` line per mode; exit 0 all modes reported, 2 an h2h failed (the other
  modes still run). `v2ke_gate_watch.sh` (tmux `v2ke6_gate`, `TRAIN_PID` = the trainer's exact PID, re-verified by exact cmdline before any kill, never a pattern kill)
  gates the newest settled save every 50M and STOPS the trainer (SIGTERM to that PID) if any mode is < 38% on that save, or < 42% on that save AND on the same mode's
  previous gated result; otherwise it logs PASS per mode with W-L (a single 38-42% is logged "low 1/2"). The last gated result per mode is kept in
  `$RUN/h2h/gate_state.txt` (`<mode> <wr> <ckpt> <step>`, written before any kill) so a watcher restart keeps the two-in-a-row memory. Errors (exit 2 / a mode without
  a result) are logged and never kill; the modes that did report are still judged, and a missing mode keeps its previous state line. Test hooks: `DRY_RUN=1`,
  `ONE_CK`, `FAKE_RESULTS="3v3=W-L 1v1=W-L 2v2=W-L"`, `TRAIN_WANT`, `KILL_WAIT`. shortcut: "previous" = the previous gated result (an errored / SKIPPED save in
  between does not reset it); a full 3-mode gate takes ~35 min, so only the newest pending save is gated.
- **Tests**: `rewards::chain_dash v2ke_drill_link_mult_only_in_drill` (armed drill seed: links, link tilt, alt exactly 2x rev 5, entry unchanged; explicit 1.0 = default =
  rev 5; a normal-play 4-dash chain is identical at 2.0; reset clears the flag); `env learner_drill_stall_share_skips_frozen_opponent`; `rewards::config
  v2ke_ts4_reward_template` (drill mult 2.0, v2kd_ts4 1.0). Gate: `experiments/v2ke_gate_dry_test.sh` scenarios (single 37% -> stop with 1v1 / 2v2 still evaluated; 41 then 41 same mode
  -> stop across a watcher restart; 41 then 44 -> no stop; 41 in 1v1 then 41 in 3v3 -> no stop; an errored mode -> no kill; DRY_RUN; wrong-cmdline PID refused).

**V2k-e rev 8 demo drills (on `indococo-ppo-V2`; Gene approved build + launch, team code review before the start; Gene 2026-12-15 "we get demoed a lot ... demo defense and demo offense with chain dashing"; team spec: Emmett = pay, Chiefs = Galactus demo seeds).**
Files: `src/demo_drill.rs` (new), `experiments/v2ke8_ts4.toml` (rewards: `extends = "v2ke_ts4.toml"`), `experiments/train_v2ke8_ts4.toml` (copy of `train_v2ke_ts4.toml` + the two entries,
`reward_config = "__RUN__/rewards_v2ke8_ts4.toml"`), `assets/demo_drill/demo_defense_seeds.csv` (Chiefs' 148 seeds, compiled in). The live `v2ke_ts4.toml` / `v2g.toml` are unchanged.
- **Where they run (data path).** `create_env_for_game(rewards, setters, Some(id))` -> `is_drill_env(id, v2ke_drill_env_frac)` (0.125 in v2ke8: ids 0, 8, 16, ...) ->
  `drill_slice_mix`: a slice game holds every drill-slice setter (`demo_drill::is_drill_setter`: `chain_link_drill` at weight 1, `demo_defense_drill` / `demo_offense_drill` at
  their own toml weight, 0.125 each; opp / mode overrides cleared); a normal game holds none of them; with no slice (frac 0) the demo drills are dropped too. `SetterMix`
  weighs a demo drill 0 whenever the rollout has no frozen opponent (`MixWeight::frozen_only` / `WeightedSetter::effective_weight`; a mix with one is drawn on the
  opponent-aware path), so a self-play slice game is link-drill only. Vs a frozen opponent: link 0.8 / defense 0.1 / offense 0.1 of slice episodes = link ~0.10 of games
  (as rev 7). With `[opponents] chance = 0.50` about half the rollouts are self-play, so the demo drills get ~0.0125 of games on average (not 0.025) and the link drill
  ~0.1125.
- **Scripted car = the frozen opponent's car, never a learner.** The setter (`apply_with(.., scripted_team())`) places our car = `1 - opp_team` and the scripted car =
  `opp_team` (cars 0 / 1, the `drill_learners` rule), then `SetterLog::start_demo_drill(DemoEp)` -> `SharedInfo.demo_drill`. Each decision the env's `pre_physics` hook
  (after `env.pre_step` set the frozen policy's controls; same hook as the V2g Galactus port; RocketGPU batch envs read the arena's controls) overwrites only that car's
  controls; it returns false (no state change, no re-upload). If the rollout's opponent changes mid-episode (or becomes self-play) the hook stops scripting at once and
  ends the episode (`End::OppChanged`, truncation, logged `DemoDrill/opponent changed share`). Cars 2.. in 2v2 / 3v3 sit the drill out
  (`park_others`, Emmett review item 5): demoed with a respawn timer past the episode's timeout (out of play, no collisions; a learning teammate's
  actions do nothing meanwhile). Only demos by the scripted car (on our car, defense: -120 + end) or by our car (on the target, offense: pay + tier
  success) count; the attacker = the nearest other car to the victim's last position (`demoed_by`). A third car's demo ends the episode unpaid
  (`End::OtherDemo`, truncation, not a tier result, `DemoDrill/third-car demo share`); our car demoing the chaser ends a defense episode unpaid
  (`End::CounterDemo`, `DemoDrill/counter-demo share`).
- **Defense** (`demo_defense_drill`, 3.5 s): starts half from Chiefs' seeds (37 Galactus demos on us x 1.0 / 1.5 / 2.0 / 3.0 s before the hit; our car as the replay had it,
  in our team's frame; attacker gap x U[0.6, 1.6], bearing +-60 deg about our car, x mirror half the time, approach direction +-25 deg, speed +-300 (<= 2300), ball xy +-300;
  replay cars may sit on walls / in the net, so placement is clamped to the arena, not the floor box), half synthetic (chaser 1600-2300 uu/s heading at us +-10 deg, gap
  speed x U[1, 3] s clamped 1500-5000, our car grounded 0-1800 uu/s any heading, boost 0-100; ball: 50% a `DemoThreat::ball_threat_state` shot at our net, 50% far and
  static). Chaser: aim = our state `max_delay` (0-3) decisions old + vel x tau (U[0, 0.6] s) + a lateral offset U[-150, 150] faded to 0 inside 1500 uu (a constant 150 uu
  offset is wider than the Octane's half width and never connects); steer = clamp(3 x heading error) changed by <= 0.5 per decision; throttle 1; boost within 20 deg;
  100 boost. Pay (drill only, `drill_bonus` channel, raw units): -120 when our car is demoed (ends: truncation); +30 once when a threat window (chaser supersonic and
  time to contact < 0.5 s) closes (gap opens or 0.5 s passes) without a demo. Nothing pays for jumping; `DemoDrill/defense jump pressed in threat window` and
  `airborne in threat window` log the share of in-window decisions with our jump pressed (arena controls at `pre_physics`) / not on the ground.
- **Offense** (`demo_offense_drill`; Emmett's reviews 2026-12-15): target = the scripted car, grounded. T0: our car at a standstill (< 50 uu/s), random yaw,
  target parked 1000-2000 uu within +-45 deg of our nose, boost U[0, 50], timeout min(6, 3 + d / 1500) (review item 6: T1's formula; the probe below
  could not make T0 demo-capable inside min(6, 2 + d / 1500) from rest, so T0's targets stay near and its timeout went to T1's). T1-T4: our car starts
  driving forward at U[1000, 1500] uu/s, boost U[0, 33]; T1 target parked 2000-3000 uu any bearing; T2 drives straight 600-1400 uu/s; T3 + random steer
  every 0.5-1.2 s; T4 + a jump when we are within 500 uu. T1-T4 timeout min(6, 3 + d / 1500). **T5 (final tier, the end target)**: our car at a true
  standstill, boost U[0, 10]; the target stays parked at the seed spot (`t5_target_moves` false: the simpler option, chosen by the team; Titan's victims
  were moving). Seeds (`assets/demo_drill/t5_seed_geometry.csv` = Chiefs' `replay-analysis/demo_drills/t5_seed_geometry.csv`, `t5_seeds()`): the
  straight line from Titan's standstill spot to the victim at the hit and its bearing off Titan's heading at the standstill end, and Titan's time:
  G1-91def663 @16.98 s 1097.5 uu / +160.5 deg / 2.60 s; G2-f03b77cb @39.89 s 6991.7 uu / -87.9 deg / 4.63 s; G4-5276fce7 @82.61 s 4983.6 uu / -154.6 deg /
  4.37 s (not path length, not Titan's own spot at the hit). Draws: `t5_seed_share` (0.5) take a seed; `t5_exact_share` (0.5) of those at its exact
  distance and bearing (mirrored left / right at random), timeout min(6, 1.2 x Titan's time) = 3.12 / 5.56 / 5.24 s; the rest at dist x (1 +- 0.2), same
  bearing, timeout min(6, max(3.5, 1.2 d / v)) with the seed's straight-line speed v = 422 / 1509 / 1142 uu/s. Non-seed draws: U[1800, 6992] uu, any
  bearing, the nearest seed's v. ~2-3% of starts (long G2 draws, up to 8.4k uu) do not fit in the field and are clamped closer. Titan reached supersonic
  in 1.7-2.8 s on < 8 boost with 5-14 links, so the probe's ~6 s from rest below is our scripted forward-flip chaining, not physics; it is not a ceiling.
  Moving targets steer back to the center near a wall. Ball far and static. Pay +150 + 100 (1 - t / T) once to our car if it demoed the target
  (ends: truncation). Tiers: one process-wide `TierState` (mutex, like the share limiter): an episode counts only at the current tier; once 1000 are in, demo rate >= 50%
  promotes, < 20% demotes (T0 .. T5), the window restarts on a change; a goal / unreported end counts as a miss; an opponent change or a third-car demo is
  not counted. Not saved in checkpoints (a resume restarts at T0).
- **Known limits (recorded, not changed; review 2026-12-15)**: defense seed variance is partial: no 400-3200 uu distance clamp, attacker speed clamped
  0-2300, the chaser always gets 100 boost, no +-400 uu/s on our speed, no +-500 uu joint shift, no ball-velocity jitter. T0's timeout base is 3.0 s
  (review item 6). The offense tier state is process-wide and not saved in checkpoints (a resume restarts at T0).
- **Rewards** (`v2ke8_ts4.toml`): `v2ke_drill_env_frac` 0.125; `[demo] victim_punishment` 0.75 -> 1.0 (Gene "equal": normal-game demo +120 / -120);
  `[setter_scale.demo_defense_drill]` / `[setter_scale.demo_offense_drill]` = the link drill's list (every weighted term x0 but chain_dash, so the normal demo term never
  pays in a demo drill). Reported as `Reward/demo_drill` (and the shared `Reward/galactus_drill` bonus line).
- **Limiter / regulator**: `combined.rs` uses `is_drill_setter(setter)` (was `== LINK_DRILL`) for the V2e regulator and `share_limiter_observe_step`, and
  `CombinedReward::reset` calls the new `StepReward::set_drill_free(is_drill_setter(kind))` (wrappers forward it) so `ChainDash::get_rewards` uses
  `drill_free_scales(tracker.drill || drill_free, ..)`: demo-drill steps are neither counted nor scaled. The 2x drill link pay stays link-drill only (`tracker.drill`).
- **Ends**: demo (either drill), timeout, opponent change -> `BotTruncate` (`SharedInfo::demo_drill_truncated`; GAE bootstraps V(next)); goals stay terminal
  (`OnGoalCondition`); the link drill's stall / re-jump ends stay terminal (unchanged).
- **Metrics** (`env.rs` per step / per episode): `DemoDrill/step share`; defense `demoed rate`, `survive rate`, `threat rate`, `seed start share`, `jump pressed in threat
  window`, `airborne in threat window`; offense `demo rate`, `demo rate @T<k>`, `tier`, `tier now`, `time-to-demo s`; `opponent changed share`.
- **Probe** (`demo_drill::probe`, ignored: `cargo test --lib demo_drill::probe -- --include-ignored --nocapture`; RocketGPU compat arena = training physics, TS4, no pad
  pickups, ball away): RocketSim demos need the attacker supersonic (`demos_need_supersonic`: 1400 / 2000 uu/s bump, 2250 demos; enter 2200, kept to 2100 with grace).
  Time from rest to supersonic (= demo-capable: supersonic and forward speed >= 2100) with throttle + boost (+ a scripted forward-flip cycle starting at the given speed):
  boost 0: throttle never; flips from rest 6.03 s / 7361 uu, from 1400 uu/s 3.67 s / 4728 uu. Boost 10: throttle never; flips from 1400 3.43 s / 4661 uu, from rest 5.83 s.
  Boost 33: throttle never; flips from 1000 2.37 s / 3190 uu, from 1400 2.23 s / 3364 uu. Boost 100: throttle 1.60 s / 2103 uu. So a straight run to a 1000-3000 uu
  target cannot be supersonic at contact on <= 33 boost with this crude script; the policy has to curve its path (or beat the script, as Titan does: median 1.71 s from
  < 1000 uu/s). T0's real starts (review item 6, `probe::t0_standstill_starts`: standstill, boost 0 / 25 / 50): throttle + boost never; flips 6.03 /
  5.80 / 5.80 s at 7.4k / 8.0k / 8.0k uu, so no T0 draw (1000-2000 uu, 2.67-3.33 s) is reachable for the script; T0 took T1's timeout (3.67-4.33 s) and
  kept its near targets (Titan's G1: 1.1k uu straight line in 2.6 s on a curved 2.05k uu path). Rerun for the reviewed T1+ starts (1000-1500 uu/s, boost 0-33; `time_to_supersonic_from_speed`): from 1000 uu/s flips 3.2 s / ~5.8k uu at every boost
  (throttle + boost never); from 1250 flips 1.43 s / 2.5k uu (boost >= 10; 3.2 s on 0), throttle + 33 boost 0.93 s / 1.6k uu; from 1500 flips 1.43 s /
  2.7-2.9k uu, throttle + 33 boost 0.73 s / 1.4k uu. Worst case 3.2 s < min(6, 3 + d / 1500) = 4.3-5.0 s at 2000-3000 uu, so that timeout is kept. These are script numbers, not physics limits (Titan: 1.7-2.8 s on < 8 boost).
- **Tests**: `demo_drill::tests` (labels, seed bank 148 rows / 37 per offset, seed variance in our frame, synthetic defense starts, offense start invariants per tier +
  timeout formulas, tier promote / demote / stale / bounds, threat window pays once, bonuses pay once through `update` (+30 / -120 / 150 + 100 (1 - t / T), never again),
  scripted car is the opponent and self-play starts no drill, the chaser demos a parked car in sim: 200 / 200 synthetic starts, mean 1.49 s), `demo_drill::probe
  demos_need_supersonic`; `env::rev7_tests v2ke8_slice_mix_self_play_is_link_drill_only`, `demo_drill_end_is_a_truncation`; `rewards::config v2ke8_ts4_reward_template`;
  `rewards::chain_dash v2ke7_limiter_ignores_drill_steps` (+ `set_drill_free`).

**V2k-e rev 8 re-press (on `indococo-ppo-V2`; `[repress] enabled = true` in `train_v2ke8_ts4.toml` (Gene approved build + launch), code default off; Emmett's conditions + the team's Titan-timing refinement + Emmett's code review, 2026-12-15).**
A Titan re-press imitation term through the V2i distill path, acting only on the dodge-or-not press after a dash landing. **This run teaches timing only**:
`train_v2ke8_ts4.toml` has no `[distill]` block, so the online planner line (the only direction source) stays off; the titan_timing line runs.
Files: `src/repress.rs` (new, train feature), `assets/repress/titan_landing_labels.csv` (Chiefs' `titan_landing_teacher_labels.csv` trimmed to the
state / gap / direction columns, 6,622 links), fork patch `v2/patches/indococo-ppo-v2ke8-repress.patch` (on top of the V2i patch; `setup_third_party.sh`
applies it, marker `.v2ke8_repress_patched`; the crate needs it to build), `src/distill.rs` (`STREAM_LINK`), `src/bin/train.rs` (`[repress]` install,
landing labels tagged, V2i weight 0 = labels only), `src/env.rs` (own-landing tracker).
```
start (train_cfg, before the V2i teachers): repress::install(cfg, checkpoint_steps)
  -> parse_titan(assets csv): skip the non-contiguous link and gaps > window_s (0.6 s); ticks = round(gap x 30 fps) x 4
     landing row: "press now" weight 1 if the next dodge came <= heavy_ticks (20) after landing, tail_weight (0.5) to
       window_ticks (32), else late_weight (0 = skipped; > 0 labels "not yet")       -> 5,282 / 1,006 / 333 links
     pre-dodge row (a separate frame with Chiefs' floor pose): "press now", weight 1  -> 5,195 rows
     state: Titan in its team's first slot, teammates / opponents in Chiefs' order, cars without a sample demoed under
       the field, quaternion via galactus_drill::quat_mat, ball as sampled
     direction: torque class (*_lr) else impulse class -> dodge control (pitch = -forward, yaw = side) -> nearest_action
  -> negatives (titan_neg = true: assets/repress/titan_landing_negatives.csv = Chiefs' 1,185 Titan dash landings with no
     floor dodge within 0.6 s; extra titan_neg_csv path optional; a press / label column 1/0 marks the class, blank = file default):
     next_action in neg_keep = jump_aerial 567 + drove_ge_0.6s 363 + dodge_after_0.6s 45 = 975 kept (dropped: resets /
     kickoffs 112, demos 11, other flips / wavedashes 87); landing state only, label = the no-dodge set (a plain jump is no-dodge)
  -> mix: TitanMix over the rows that survive the obs-width filter; neg_scale 0 = computed so
     sum(neg w) / sum(all w) = negative landings / (positive links + negative landings), printed at load (REPRESS Titan mix ...)
     all modes: 6,288 links (11,159 rows, weight 10,656) : 975 negatives -> scale 1.6947, negative weight share 13.42%
     (raw row share 8.04%); 2100+ uu/s landings: 2,786 links : 627 negatives -> 18.95%
     (review item 4: pre-dodge rows only when the press came <= window_ticks (32) after the landing: 4,871 pre rows, was 5,195)
     Titan line factor: titan_weight (1.0) with negatives, titan_weight_pos_only (0.5) if none load
  -> replay_obs: the state into a scratch BotEnv (kickoff mix, capture off), neutral controls, ONE settle tick (review item 7:
     a state set leaves RocketGPU with 0 wheel contacts, so every row read airborne; after the tick the contacts come from the
     pose: 1v1 landing rows all 2-4 wheels down, ~55% on >= 3 = obs on_ground, the rest touch down tilted on 2), fresh obs
     builder, the Titan car's row (previous-action block 0: replays have no inputs); rows whose width is not obs_size()
     are dropped (printed)                                                             -> 11,159 + 975 rows (all modes)
  -> rlgymppo::set_distill::install(hub)
collect: SharedInfo::pre_physics -> OwnLandings::observe: per learning car (not the frozen opponent's team), a dash landing
  (>= 3 wheels after <= 90 ticks of air with a dodge) opens a window; a dodge press (link_candidate) within window_ticks agrees,
  leaving the ground / passing window_ticks without one does not -> Repress/own_landings, own_landing_agree (pressed <= 32
  ticks), own_landing_press_heavy (<= 20 ticks), vs Repress/titan_landing_press_share (Titan: links / (links + negatives) =
  0.866). The fade clock is NOT counted here (review item 1: it counted every car incl. frozen opponents).
online labels: V2i stream A teacher (chain_label on a Kind::Link snapshot = an armed landing, i.e. grounded at the landing
  step; Kind::Entry labels are not used) -> push_label(STREAM_LINK) -> (IPC: label frame stream 2) -> trainer Hub::push_label
  -> V2i ring half A as before + repress::push_planner -> planner ring (ring_cap rows)
learner, every PPO mini-batch (fork patch, after the V2i term):
  for each line (k, SetBatch{obs, mask, row_w}) of Hub::batches():
     titan_timing  (titan_batch rows; mask = the dodge set or its complement)       : timing only, never direction
     planner       (planner_batch rows once planner_min_fill; a press label = that action, timing + direction;
                    a no-press label = the no-dodge set, timing only)
     titan_dir     (only when titan_dir_weight > 0; singleton = Titan's intended direction)
     ce = sum_r rw_r x -log(sum_{a in S_r} pi(a | o_r) + 1e-8) / sum_r rw_r        (set_distill::set_ce)
     w  = capped_weight(weight x fade x line factor, cap_frac / active lines, ce, mean |clipped surrogate|)
     loss += w x ce
  fade = 1 for hold_steps after fade_from, then linear to 0 over fade_steps, on the learner's global step
  (rlgymppo::cumulative_steps(), floored at the resume step); 0 = no lines, no extra forward. fade_from must be the absolute
  step of the save the run starts from (review item 2: 0 restarted the hold on every resume; install refuses 0 or a value
  after the resume step): v2ke8 = 78,131,600,000 (v2ke7_ts4 checkpoint 1797351110, the newest rev 7 gate PASS, 11:40 AM ET
  2026-12-15) -> full to 78,331.6M, zero at 79,131.6M.
metrics (metrics.jsonl): Repress/fade, own_landings, own_landing_agree, own_landing_press_heavy, titan_landing_press_share, titan_timing_rows, titan_timing_neg_rows, titan_timing_factor, titan_timing_neg_scale,
  titan_timing_neg_weight_share(_2100), planner_buf, planner_labels, planner_press_share, aux_share and per line
  Repress/{titan_timing,planner,titan_dir}_{ce,weight_eff,agree,batches,cap_hit_rate} (agree = the policy's top action is in
  the line's target set); separate from Distill/* and DemoDrill/*.
```
- **Dodge set** = actions with jump and |pitch| + |yaw| + |roll| >= 0.5 (`dash_macro::link_candidate`, the link trigger's choice).
- **Online rows need V2i teachers**: `[distill] enabled = true, weight = 0.0` (no V2i aux, labels only), `p_planner = 0`, `planner_threads = 0` and the
  IPC teacher on the CUDA build (example in the train toml comment). Without `[distill]` only the Titan lines run. The stream A d-gate still applies to
  landings in regular episodes (`gate_dist` 2500 in V2i, 1500 in V2ib).
- **V2i for reference** (EC2 `exp_V2i/logs/metrics.jsonl`, 75,462.8M -> 76,215.8M; base 0.05, cap 10%, both streams): CE 13.95 -> 3.06, cap binding on 100%
  of mini-batches, effective weight 0.005 -> 0.021, top-1 agreement 1.9% -> 14.8%, aux share pinned at 0.10. V2ib (base 0.10, cap 25%, stream A only,
  -> 75,995.9M): CE 25.1 -> 2.09, weight 0.006 -> 0.078, agreement 2.9% -> 33.5%, cap binding 100%. V2i's 76,064M export: A-links 0.0734 / car-min (V2d 0.116),
  vs TM13 1v1 60.8% / 2v2 51.7% / 3v3 43.2% (checkpoints_to_test/v2i_76064M.md); not promoted. So the 90-way CE was too hard for a capped aux term to move
  in ~0.5-0.75B steps, and the cap, not the base weight, set the weight.
- **Proposed numbers**: weight 0.05, cap_frac 0.05 (whole term, split across active lines), hold 200M, fade 800M, titan 256 + planner 256 rows per
  mini-batch, titan_dir_weight 0 (if turned on, <= 0.2). The binary timing CE starts near -ln(p_dodge) (~0.3-1.6, not 3-14), so the base weight
  binds once CE < ~0.6 and the share stays <= half of V2i's; the fade hands the timing back to PPO by +1B steps.
- **Tests**: `repress::tests` (fade, dodge set partition + direction mapping, Titan parse counts / weights / slots / absent cars / late labels, obs of
  rebuilt states, lines / masks / weights / cap split / fade-out / per-line metrics, the fork's set CE against hand math), `distill::tests
  label_frames_round_trip_and_reject_garbage` (stream 2 on the wire), `train.rs v2ke8_train_template_parses` (OFF, proposed numbers).
- shortcut: the replay has no inputs, so the obs' previous-action block is zero and wheel contacts read on-ground; Titan rows come from 30 fps
  frames (+-4 ticks). Upgrade by tick-settling the rebuilt car if Titan-row agreement and our own landings' agreement diverge.

**V2k-e rev 7 (launched 2026-12-15 from seed A v2kd465 77,465.3M; Emmett 2026-12-14: rev 6's drill was 12.3% of episodes but ~0.6% of collected decisions, ~30 vs ~578 decisions per episode).**
Same files; `v2ke_ts4.toml` adds `v2ke_drill_env_frac = 0.10` and sets `v2ke_defer_entry_pay = false`. Run dir `/opt/dlami/nvme/v2/v2ke7_ts4` (`~/ippo_runs/v2ke7_ts4`),
tmux `v2ke7_ts4` + `v2ke7_gate`, binary `/opt/dlami/nvme/v2/ts4_v2ke7_bin/indococo-train`, launch `~/ippo_runs/launch_rev7.sh` on EC2 (stops rev 6 by exact PID first;
`SEED=v2kd465` (default: the V2k-d 77,465.3M actor Gene played + V2k-d 1797264298's critic / value Adam, fresh policy and shared-head Adam) or `SEED=v2kd`
(`v2kd_ts4/checkpoints/1797264298`, 77,565.5M, clean resume) or `SEED=<checkpoint dir>`; v2kd_ts4's `policy_versions` and `opponents/`; `DRY_RUN=1` = checks only).
- **Fixed drill slice** (`[chain_dash] v2ke_drill_env_frac`, default 0.0 = rev 6 exactly; in [0, 1], asserted in `rewards/config.rs`). Data path: the trainer's env
  factory `create_env_for_game(rewards, setters, Some(game id))` (one call per game of each collector pool, ids 0 .. games_per_pool - 1; `BatchSim::new`) ->
  `env::is_drill_env(id, frac)` (an integer in (id frac - frac, id frac]: ids 0, 10, 20, ... at 0.10, ceil(n / 10) of n games, at least 1, same games every run) ->
  `env::drill_slice_mix`: a drill game's `SetterMix` holds only the `chain_link_drill` entry at weight 1 with its `opp_weights` / `mode_weights` cleared (every
  reset is a drill, back to back, against whatever opponent the rollout has: self-play, past selves, TM13 / TM3_final); every other game's mix is the train toml's minus
  `chain_link_drill` (the other entries keep their relative weights). Drill rules unchanged (3 s, chain_dash only, re-jump / 72-tick per-car stops, 2x link pay). The mode
  mix (`team_size_for_game`) is independent of the slice, so drill games get the same 1v1 / 2v2 / 3v3 spread. `None` ids (evals, h2h) keep the full mix.
- **Limiter / regulator count normal games only.** Rev 6 already kept drill steps out of what the 2% share limiter and the V2e regulator MEASURE
  (`combined.rs`: `setter == LINK_DRILL`), but `ChainDash::get_rewards` still multiplied drill pay by both scales. Rev 7: `ShareLimiter::observe_step(drill, ..)`
  (None for a drill step: neither numerator nor denominator) is the only limiter entry from `combined.rs`, and `get_rewards` uses `drill_free_scales(tracker.drill,
  reg, lim)` = (1, 1) on drill steps. Logged `ChainLimiter/normal-game chain share` (= the limiter's EMA, also still `V2h/chain share limiter raw share`).
- **Entry pay back to V2k-c**: `v2ke_defer_entry_pay = false` (the whole wavedash + entry tilt pays at the touchdown / tilt-window close); gain-only links, 2.5 base,
  flip-cancel guard, quick re-dodge and the 2x drill pay stay.
- **Metrics** (`env.rs`): `LinkDrill/step share` (per step, cars-weighted: share of collected decisions from drill episodes; ~0.6% in rev 6, ~10% expected) and
  `LinkDrill/learner link rate @land` (learning seeded cars whose drill had a dodge that touched down on the floor without a re-jump, paid or not;
  `LinkDrillMon::car_linked`).
- **Drill starts stay Titan `land` rows.** `env::rev7_tests::air_start_survey` (ignored; v2ke_ts4 params, every row): a dodge press from a `land` or `pre` row flips
  straight from the 2-wheel pose and is link 1 in 1488 / 1488 rows (paid, i.e. gain >= 200 uu/s, in 112 land / 359 pre); a scripted 3-6 tick jump from the land pose is
  an air double jump (0 valid airborne-with-flip handoffs); after settling onto 3+ wheels, 3 / 9 / 95 / 632 of 1488 handoffs are valid at 3 / 4 / 5 / 6 jump ticks, but
  their dodge is never a link (a link's dodge needs a floor wheel), so 0 paid. TODO (not in this build): a start ~1 decision before a touchdown.
- **H2H gate, rev 7 recovery rule** (`v2ke_gate_watch.sh` `RULE=recovery`, default; `RULE=floor` = rev 6): per mode vs the start save's own gate h2h
  (`$RUN/start_scores.txt`, `<n>v<n> <wr> <wins> <losses>`, from `/opt/dlami/nvme/v2/v2kd_start_h2h/run_seed.sh`), STOP if a save is more than `DROP_ONCE` (0.10) below
  start once, or more than `DROP_TWO` (0.05) below on two gated saves in a row of that mode; PASS lines log the delta vs start. At the first gated save >= resume +
  `RECOVERY_AT` (200M) it logs `RECOVERY CHECK +200M: 3v3 = X% (target Y% = start + 10 pts: MET|BELOW)` once (`RECOVERY_GAIN` 0.10; log only, never a stop). No start file -> the watcher refuses to start.
- **Live cap change (2026-12-15, team)**: `[chain_dash] v2ke_share_cap` 0.02 -> 0.05 (`v2ke_ts4.toml`; reward config, no Rust / rebuild). The live run got it as a
  `[chain_dash]` override appended to `$RUN/rewards_v2ke_ts4.toml` (merged over the `extends` chain) and a clean resume from its newest save (all Adam states);
  at 0.02 the normal-game chain share sat at ~4.5-5.7% and the limiter held chain pay at ~0.34-0.44x. The limiter EMA restarts with the process.
- **Seed A value-only warm-up** (`train_v2ke_ts4.toml` `critic_warmup_steps = 77480300000`, absolute): seed A pairs V2k-d's 77,465.3M actor with 1797264298's critic and
  value Adam state and a fresh policy Adam. The existing critic-only phase (`plan_phases`: policy LR 0 -> actor and shared-head LR 0, critic at `critic_lr`)
  runs 50 x 300k = 15M steps (77,465.3M -> 77,480.3M), then the main 4000-iteration phase. Seed B (77,565.5M) and resumes past 77,480.3M skip it. The
  train log shows `PHASE policy_lr=0 iterations=Some(50)`; there is no separate `Train/value warmup` metric (no Rust change).
- **Tests**: `env::rev7_tests drill_env_ids_are_a_fixed_tenth`, `drill_slice_mix_splits_the_train_mix` (incl. `create_env_for_game` id 0 / 20 always drill, 3 / 19 never),
  `learner_link_rate_counts_learners_and_landed_dodges`; `rewards::chain_dash v2ke7_limiter_ignores_drill_steps` (drill pay cannot move the measured share or the scale;
  control: counted it would push 1% -> ~33%), `v2ke7_entry_pay_equals_v2kc` (step-for-step entry pay = v2kc_ts4.toml); `rewards::config v2ke_ts4_reward_template` (defer off,
  frac 0.10). Gate: `experiments/v2ke_gate_dry_test.sh` (-10.8 once -> stop; -6.2 twice -> stop; -6.2 then -3.9, -6.1 1v1 then -6.2 3v3, -9.0 once -> no stop;
  recovery line once at +200M; no start file refused; rev 6 floor rule A / B; errors; DRY_RUN; wrong PID).

**V2k-c (entry tilt x2, dodge-only links x2, alternating x1.5, escape-clause hold guard; Emmett's spec after the V2k-b pay-share audit, Gene approved the swap, 2026-12-13, hot restart from v2kb_ts4).**
Rewards `experiments/v2kc_ts4.toml` (extends `v2kb_ts4.toml`), train template `experiments/train_v2kc_ts4.toml` (= `train_v2kb_ts4.toml` with only the reward file changed),
launcher `experiments/v2kc_ts4_launch.sh` (run dir `/opt/dlami/nvme/v2/v2kc_ts4` symlinked at `~/ippo_runs/v2kc_ts4`, tmux `v2kc_ts4`, `START_CK` = newest numeric
`v2kb_ts4` checkpoint with its actor, critic AND optimizer states (Adam kept across a reward-only change), its `policy_versions` copied in, binary
`/opt/dlami/nvme/v2/ts4_v2kc_bin/indococo-train` built from `v2kc_src` into `v2kc_tgt`). Rollback stays `v2kb_seed/1797194517` (76,313.0M). Guards unchanged (`up_z` > 0.7, z <= 40 per
tick, dv_xy >= 200 or v_xy >= 2000, link gap 0.08-0.60 s, 28 deg roll ceiling, touchdown |slip| <= 25 deg, +-2 tick tilt window) plus the new hold guard.
- **Numbers**: `v2kb_entry_tilt_bonus` 1.0 -> 2.0; new `v2kc_dodge_link_mult` = 2.0 multiplies a dodge-only link's net-gain base pay in `step_v2e` (`base_mult`; the link tilt
  x2.0 and alternating multiply that base). Hop links keep `v2k_hop_link_mult` 0.1 x the unscaled base (exactly their V2k-b pay); the flat V2f 2nd+ link bonus and the V2h
  landing bonus keep the old `hop_mult` and are not doubled. `v2k_alt_bonus` 1.0 -> 1.5.
- **Escape-clause hold** (new `v2kc_escape_hold`, `ChainDashParams::v2kc_hold_ok`): `V2eChain.last_land_speed` records v_xy at each clean floor touchdown (cleared on a dirty
  one, carried into a new chain like `last_floor_land`). A link touchdown (its floor landing, or the floor-pose dodge that settles it) whose gain since its dodge is < 200
  (so it passed only via v_xy >= 2000) must land at >= that previous touchdown speed - `V2KC_HOLD_TOL` (1 uu/s, float noise at the 2300 cap). A failed hold is a failed
  V2j guard: the link pays nothing (no base, tilt, alt, flat or landing bonus) and the chain ends. Gain-clause links and lone / entry wavedashes are untouched. The
  `Events/* (tick)` metric detector and `ReplayProxyDash` do NOT apply it (`tick_metric_params` copies only the V2j guards), so chain / dash counts stay comparable across V2j..V2k-c.
- **Pay estimate** (v2kb_ts4 last 50 iterations, 76,36x-76,38xM: entry 0.84%, entry tilt 0.37%, link 0.006%, link tilt 0.006%, alt 0.000% of |reward|; tilted entries 49%,
  hop links 46%): entry tilt x2 -> ~0.73% now, ~1.2% at a 70% tilted rate; link + link tilt x2 and alt x1.5 x2 add ~0.03%; so ~0.75% at launch rising toward ~1.2%. Hard ceiling
  with every entry tilted ~1.7% + ~0.05% link terms, below the 3% cap (the hold guard only removes pay).
- **Tests**: `rewards::chain_dash v2kc_*` (dodge-only link = 2x V2k-b, its tilt 2.0x and alt 1.5x the doubled link pay, entry tilt 2.0x the unchanged entry pay, hop link = its
  V2k-b pay = 0.1x the unscaled base; a supersonic link that bleeds 2100 -> 2050 pays in V2k-b and nothing with the hold, a held 2020 -> 2050 escape link and a +210 gain-clause
  link that lands below the previous touchdown pay as before, the 1 uu/s tolerance; defaults = V2k-b), `rewards::config v2kc_ts4_reward_template`, `setters v2kc_ts4_train_template_mix`.
- Known limits: the hold reference is the previous floor touchdown (not the dodge start); the tolerance is a constant; hop links are not doubled (read Emmett's "keep hop links
  at x0.1" as their absolute pay).

**V2k-b (tilt / alternating pay raised on top of V2k; Emmett's spec, Gene "yeah do that. pay more.", 2026-12-13, hot restart from v2k_ts4).**
Rewards `experiments/v2kb_ts4.toml` (extends `v2k_ts4.toml`), train template `experiments/train_v2kb_ts4.toml` (= `train_v2k_ts4.toml` with only the reward file changed;
no critic warm-up), launcher `experiments/v2kb_ts4_launch.sh` (run dir `/opt/dlami/nvme/v2/v2kb_ts4` symlinked at `~/ippo_runs/v2kb_ts4`, tmux `v2kb_ts4`, `START_CK` = newest
`v2k_ts4` checkpoint, its `policy_versions` copied in, binary `/opt/dlami/nvme/v2/ts4_v2kb_bin/indococo-train` built from `v2kb_src` into `v2kb_tgt`). Goal: the tilt + alternating
terms from ~0.1% of the step's |reward| to ~1-2% (never above 3%). Guards unchanged (`up_z` > 0.7, z <= 40 per tick, speed-gain gate, 28 deg roll ceiling, touchdown |slip| <= 25 deg).
- **Numbers**: link tilt `v2k_tilt_bonus` 0.4 -> 2.0; entry tilt (new `v2kb_entry_tilt_bonus`) 1.0 x the lone / entry wavedash pay (V2k: entries used the link bonus 0.4; 0 = still the
  link bonus); alternating `v2k_alt_bonus` 0.3 -> 1.0 (dodge-only links after the entry, sign read at the touchdown tick as in V2k); hop links `v2k_hop_link_mult` 0.25 -> 0.1.
- **Tilt window** (new `v2kb_tilt_window_ticks` = 2; 0 = V2k's touchdown tick): no RocketGPU change, the tracker already sees every tick in order, so `CarDash` keeps the last two ticks'
  (|roll|, |roll rate|) (`tilt_hist`) and a guarded touchdown opens a `TiltWindow` (`v2kb_open_tilt`) from them plus the touchdown; the next 2 ticks join it and it closes
  (`v2kb_close_tilt`) 2 ticks after the touchdown, which can be in the next decision (the bonus is paid then; a demo / episode reset drops an open window). Roll = the in-window
  tick with the largest |roll| still <= 28 deg (equivalently: some in-window tick has |roll| in [10, 28]); roll rate = the window's max |rate| (any tick); slip = the touchdown tick.
  The pay base is fixed at the touchdown (entry wavedash pay or the settled link pay), so the window cannot pay without the guarded speed gain.
- **V2ePay / metrics**: `entry_tilt` (new component, entries) and `tilt` (now links only; in V2k it held both, the reward sum is the same); counters `entry_landing_n` / `entry_tilt_n`
  (also inside `landing_n` / `tilt_n`). New keys `V2h/chain pay share entry tilt` and `V2h/tilted entry share`; `V2h/chain pay share tilt` is now the link tilt only.
  A touchdown is counted as scored (`landing_n`) when its window closes, in the same step as its qualifier count, so the per-step tilted shares are not halved by
  windows that close in the next decision (the first v2kb_ts4 binary counted it at the touchdown and logged ~23% instead of the pay-weighted ~43%).
- **Pay estimate** (v2k_ts4 last 50 iterations: entry 0.84%, link 0.0035%, tilt 0.103%, alt 0.0001% of |reward|; tilted 35%, hop links 50%): entry tilt ~0.26% at V2k's tilted rate
  (~0.36% if the window lifts it to ~50%), link tilt ~0.002%, alt ~0.0004%, so ~0.3-0.4% total, below the 1-2% goal. Hard ceiling with these numbers ~0.85% (every entry tilted), so
  it cannot pass 3%; the entry pay (0.84%) bounds it, and a ~1.5% share would need an entry multiplier of ~4-5 at a ~40-50% tilted rate.
- **Tests**: `rewards::chain_dash v2kb_*` (entry tilt = 1.0 x entry pay and link tilt = 2.0 x link pay, entry bonus 0 falls back to the link bonus; a bank 1-2 ticks before / after a flat
  touchdown pays with window 2 and not with 0, +-3 ticks does not, touchdown slip 30 deg still rejects, rate max over the window; the 28 deg ceiling rejects a 35 deg-only window and a
  30 deg touchdown while 20 deg next to 35 deg pays; hop links x0.1, alternating +1.0 x link; defaults = V2k, window 2 moves a decision-end touchdown's pay to the next decision with
  the same total), `rewards::config v2kb_ts4_reward_template`, `setters v2kb_ts4_train_template_mix`.
- Known limits: the alternating sign is still read at the touchdown tick (not the window); the window counts ticks only with the RocketGPU trace (without it, decisions); the
  tilt pay can land one decision after the touchdown.

**V2j Step 2 (launched 2026-12-13 from v2j_ts6 75,441.2M at TS4; Emmett signed off, Gene "keep it training until I wake up").**
Run dir `/opt/dlami/nvme/v2/v2j_ts4` (symlinked as `/home/ubuntu/ippo_runs/v2j_ts4`, so checkpoints land on the NVMe volume, not root `/`),
tmux `v2j_ts4`, launcher `experiments/v2j_ts4_launch.sh` (= `v2j_ts6_launch.sh` with `START_CK` = `v2j_ts6/checkpoints/1797143865`
(actor + critic, fresh optimizers), `START = 75441200000`, `train_v2j_ts4.toml` / `rewards_v2j_ts4.toml`, gamma guard 0.9975).
Binary `/opt/dlami/nvme/v2/ts4_bin/indococo-train`: `v2j_work/build4.sh` sets `consts.rs TICK_SKIP = 4` and the fork's
`rgpu_backend.rs TICKS = 4` in the `v2j_src` tree and builds into `v2j_tgt` (the older Dec 12 TS4 binary is kept as
`ts4_bin/indococo-train.pre_v2j_20261212`). Data flow is Step 1's: setters -> RocketGPU (4 ticks per step, 30 Hz decisions) -> obs (270 wide)
-> PPO; V2j guards, Events (tick) metrics and the ring replay fix (`min(seq, 8, TICK_SKIP)`) apply unchanged at TS4.
- **Config** (`experiments/v2j_ts4.toml` extends `v2j_ts6.toml`; `experiments/train_v2j_ts4.toml` = `train_v2j_ts6.toml` with): gamma
  0.99625^(4/6) = 0.9975; per-step continuous weights x2/3 of TS6 (= x0.5 of TS8): vel_ball_to_goal 3.0, speed_to_ball 0.25,
  last_man_goalside 0.15, double_commit 1.0, teammate_spacing 0.5, support_role 0.15, tandem 0.5, v2e_no_dodge_cost 0.0005, drill
  carry_goal_side 0.5; events (goal, touch, demo, chain_dash incl. wavedash / landing / link pay, playmaking, air_dribble_carry per retouch,
  double_tap), boost_waste (per boost used), possession (mixed, unscaled as at TS6), the chain regulator ratio, entropy 0.008, LR 5e-5,
  lambda 0.95 unchanged; role / commit-order holds 11 -> 16 steps (0.53 s); critic-only warm-up 20M (to 75,461.2M); 4000 iterations x
  300k = 1,200M; speedup kept (kickoff drill `play_on = false`, live-Galactus drills on TM13 / TM3_final rollouts only, `save_every` 50M).
- **Tests**: `rewards::config v2j_ts4_reward_template` (x2/3 terms, events equal, guards, holds 16) and `setters v2j_ts4_train_template_mix`
  (gamma, warm-up, iterations, entropy, no live Galactus in past rollouts, carry_goal_side 0.5); `v2j_ts6_train_template_mix` now matches the
  speedup's `play_on = false` kickoff drill.
- **Step 1 result** (`v2j_ts6`, 600M steps, final checkpoint `1797143865` at 75,441.2M, rc 0): see `/opt/dlami/nvme/v2/v2j_work/eval_ts6/`
  (`h2h` at TS6 for both sides, since `h2h` steps both teams at the binary's compiled `TICK_SKIP`).
- Known limits: as Step 1, frozen TS8 opponents (TM13, TM3_final) and the Galactus port act on the TS4 cadence; past-version selves start
  from the TS4 run's own saves; lambda is per step (GAE horizon in seconds shrinks by 2/3).

**V2j Step 1 (launched 2026-12-12 from V2d 74841.2M at TS6; Gene's "yeah launch it" in the Indonesian Coconut group chat).**
Run dir `/home/ubuntu/ippo_runs/v2j_ts6`, tmux `v2j_ts6`, launcher `experiments/v2j_ts6_launch.sh` (copied to the run dir as
`launch_v2j_ts6.sh`; single process, no chunk loop / mid-eval; first run seeds `checkpoints/<now-60>` from
`/opt/dlami/nvme/v2/v2g_init/v2d_74841M_c74750` with `cumulative_timesteps = 74841200000`, copies TM13 / TM3_final from exp_V2h and
the kickoff bank into `drill_bank/`, renders `train_v2j_ts6.toml` (`__RUN__`) and `rewards_v2j_ts6.toml` (extends
`cfg/experiments/v2j_ts6.toml` + `spirit_origin`)). Binary: `indococo-train` built from a copied tree with `consts.rs TICK_SKIP = 6` and
the fork's `rgpu_backend.rs TICKS = 6` (`/opt/dlami/nvme/v2/ts6_bin/indococo-train`). No KL anchor / CARL / ripple side buffer.
- **Trace pose** (`v2/patches/rocketgpu-v2j-pose.patch`, applied by `v2/setup_third_party.sh` after the V2e patch): the per-tick V2e ring
  (`V2eTickSnap` -> shim `RgV2eSnap` -> `ffi.rs`) carries `pos_z` and `up_z` (= `car.basis_up.z`); `v2e::TickSample` gains both
  (the CPU fallbacks fill them from the car state).
- **Ring replay fix** (`v2e.rs ticks()`): a step replays only its last `min(seq, 8, TICK_SKIP)` ticks. At TICK_SKIP < 8 the 8-slot ring
  still holds ticks of the previous step, so the old `min(seq, 8)` replayed them twice (TS4: up to 4 ticks double-counted per step);
  the TS4-scratch tick wavedash / chain rates are inflated by it. TS8 is unchanged.
- **V2j chain guards** (`ChainDashParams v2j_*`, all 0 = off = V2h): touchdown upright `up_z > v2j_min_up_z` (0.7), z <= `v2j_max_z`
  (40) on every tick from the dodge through the landing (entry wavedashes and links), `dv_xy >= v2j_min_gain` (200) or
  `v_xy >= v2j_escape_speed` (2000, supersonic maintenance links), dodge-to-dodge gap >= `v2j_min_link_gap_s` (0.08 s = 10 ticks:
  multi-tick flip chatter is no link; landing-to-press stays `v2e_link_window_s` 0.3, so a link spans <= 0.25 + 0.3 s). The reward
  (`step_v2e`): a dirty landing pays nothing, sets no link-window start and ends an active chain (a failed settle claws back as
  before). The tick metrics (`car_ticks`, Events (tick)) use the same guards: `config.rs` copies `v2g2_tick_flip_rise_only` and the
  `v2j_*` fields into a process-wide `TICK_METRIC_GUARDS` (`set_tick_metric_guards`), and `env.rs reset()` rebuilds the metric tracker
  from `tick_metric_params()`, so Events (tick) counts are what V2j pays for.
- **Setters**: a mode weight of 0 now drops an entry in that mode for every opponent too (`effective_weight`; V2h has no entry with both),
  which keeps the kickoff drill 1v1-only. `galactus_drill play_on = true`: only a goal or `timeout_s` ends the episode (no save / clear end).
- **Config** (`experiments/v2j_ts6.toml` extends `v2h.toml`, `experiments/train_v2j_ts6.toml` = exp_V2h `train_v2.toml` with): gamma
  0.995^(6/8) = 0.99625; per-step continuous weights x0.75 (vel_ball_to_goal 4.5, speed_to_ball 0.375, last_man_goalside 0.225,
  double_commit 1.5, teammate_spacing 0.75, support_role 0.225, tandem 0.75, v2e_no_dodge_cost 0.00075, drill carry_goal_side 0.75);
  events, boost_waste (per boost used), possession (mixed), entropy 0.008, LR 5e-5 unchanged; role / commit-order holds 8 -> 11 steps;
  `kickoff_exempt = ["boost_waste"]`, `kickoff_grace_s = 2.5`; 2000 iterations x 300k = 600M; V2h live-Galactus musty / double-tap drills
  and tandem kept; new low-momentum ground chain start (`chain_dash` ground, 350-1400 uu/s, boost 0-20, weight 0.06); new 1v1 kickoff
  drill (`galactus_drill set = "kickoff"`, `assets/galactus_drill/kickoff_*.csv`: 5 kickoff spawns, Galactus blue attacking +y from the
  standard spawn, us on the point reflection, ball at rest on the centre spot; `attacker = "galactus"`, `handoff_s = 0`, spot `actual`,
  no noise, no drill bonuses, 4 s timeout (8 s for the first 10 iterations); `opp_weights` 0.165 per opponent kind, `mode_weights` 2 / 3 = 0 = 11.9% of 1v1
  opponent rollouts).
- Speedup (Emmett's plan, Gene's "yeah apply it now. just save current as checkpoint and start from there.", 2026-12-12): the kickoff drill runs
  `play_on = false` (ends at the kickoff outcome: save / clear / goal, or 4 s), and the live-Galactus drills (kickoff, musty / double_tap
  `attacker = "galactus"`) drop `past` from `opp_weights`, so past-version opponent rollouts run no Galactus CPU port (playback drills unchanged);
  `save_every` 100M -> 50M. Before: ~87% of iterations ran the port (any port env holds the batch; 2 collector pools), ~4.7k SPS time-weighted.
  Resume: the trainer saved `checkpoints/1797104621` (74,861.3M) at the end of the critic warm-up; its stdin quick-save thread had died at that
  phase restart (SendError), and there is no signal save, so the speedup restart resumes from 74,861.3M.
- Known limits: the frozen TS8 opponents (TM13, TM3_final, past V2d-era selves) and the Galactus port (trained at TS8, action delay 7)
  act on the TS6 cadence; possession's per-step retain is not scaled; the kickoff drill's `setter_scale.galactus_drill.chain_dash = 0`
  also zeroes dash pay in kickoff drills.

**V2h (launched 2026-12-11 from V2d 74841.2M; Emmett's "V2h CONSOLIDATED SPEC", Gene's go 12:04 AM ET).**
Run dir `/home/ubuntu/ippo_runs/exp_V2h`, tmux `v2h`, launcher `experiments/v2h_launch.sh` (a wrapper over `v2g_launch.sh` like
`v2g2_launch.sh`: `START_CK` = the V2d checkpoint, which is also the KL anchor, `ORIGIN = 74841200000` so the end / lr hold / KL decay /
team spirit / gate ages are V2g2's, V2d flip baseline and the V2d opponent from exp_V2g, critic-only warm-up `WARM_REL` 20M).
Templates `train_v2h.toml` + `v2h.toml` (extends `v2g2.toml`: phantom-fixed link counter `v2g2_tick_flip_rise_only`, 2nd+ link bonus
1.0 held at z <= 40). Changes and where they live:
- *Chains* (`src/rewards/chain_dash.rs`): entry-dash pay halved (`v2e_wavedash_scale` 0.375 -> 0.1875); guarded two-wheel landing
  bonus (`v2h_landing_bonus` 0.3, cap `v2h_landing_cap` 1.5 per chain): `step_v2e` records whether a link's dodge started with exactly
  two floor wheels (`TickSample::floor_wheels` at the dodge tick or the tick before) and pays it at the link's settle under the same
  guards as the 2nd+ link bonus (>= +50 uu/s, start below max speed, z held <= 40, inside the 0.3 s link window); no standalone pose pay,
  never clawed back. `V2ePay.landing` is a separate component. Test `v2h_landing_bonus_needs_two_wheels_and_a_real_link`.
- *chain_seed at 15%*: V2g2 measured 14.2% of episodes with its weight 0.15, then the guard halved it (whole-run mean 9.3%). Now weight 0.164
  (=> 15.0% with the other setters) and `HALVE_KINDS=chain_dash` (a failed guard halves only the chain_dash setter).
- *Drills*: each of musty / double_tap is split into a playback entry and an `attacker = "galactus"` entry, 0.035 per opponent kind each
  (same total 0.07); new `carry_goal_side = 1.0` (`galactus_drill.rs` `on_roof` + `goal_side_in_range`: per step, a defender goal-side of
  the ball and within 2000 uu while the attacker carries the ball on its roof; metrics `Drill/<set> carry rate`, `carry goal-side share`).
- *Tandem* (`team_rewards.rs` `Tandem`, weight `tandem`, individual): -1 per step for each living car with a living teammate within
  600 uu outside kickoffs, no charge when both are within 1200 uu of the ball (`[team.spacing] tandem_near / tandem_ball`). Weight 1.0 to start;
  `tandem_tune` in `v2g_launch.sh` (`TANDEM_TUNE=1`) rescales the weight per 100M chunk from the chunk's mean `Team/Within 600 share` (`@2v2`/`@3v3`)
  to hold 5-8% (x1.5 above 8%, x0.67 below 5%, clamp 0.25..8; `logs/tandem_tune.jsonl`).
- *Logging* (metrics.jsonl): `V2h/chain pay share entry|link|landing` (summed chain_dash pay x weight / the step's |reward|; `ChainDash::extra_metrics`
  -> `CombinedReward`), `V2h/chain pay share @chain_seed|@other` (the chain_dash pay share by setter), `V2h/re-press within 0.60s share`
  (dodge starts within 0.60 s of the last floor landing / all dodge starts), `V2h/press roll rate` (dodging cars whose queued controls carry
  roll, `CarView::roll_choice`), `Team/Within 600 share` and `Team/Tandem penalised share` (`env.rs count_team`).
The A-link watcher: `experiments/v2h_alinks_watch.sh` (tmux `v2h_alinks`, `INDOCOCO_WATCH_X=exp_V2h`, tag `V2h_mid`) with `INDOCOCO_WATCH_BIN` = the V2h
CPU eval build (the old analysis binaries reject the new reward keys).

**V2g2 (launched 2026-12-07 07:17 AM ET from V2g +0.5B; EXPERIMENTS.md "V2g +0.5B gate and V2g2 launch").**
Run dir `/home/ubuntu/ippo_runs/exp_V2g2`. `experiments/v2g2_launch.sh` sets `ORIGIN` (V2g's start, so end / lr hold /
KL decay start / team spirit / gate ages stay on V2g's clock), `ANCHOR_CK` (V2g's anchor = V2d actor), `BASE_SRC`
(V2g's V2d flip baseline), `WARM_REL=0` and the templates `train_v2g2.toml` + `v2g2.toml`, then runs `v2g_launch.sh`.
V2g2 vs V2g: `chain_dash.v2g2_bonus_max_z = 40` (flat 2nd+ link bonus settles only when the car is back in floor pose
and its decision-end z never went above 40 since the link's dodge; net link pay and the 0.3 s window unchanged);
`v2g2_tick_flip_rise_only` (a per-tick dodge is a `has_flipped` rise only — V2g's flip_time-drop rule paid phantom
links); `chain_seed` 0.15 (generic chain setters halved into it, chain total still 0.20) with `press_roll = [12, 26]`
and `roll_shift_deg = 8`. Drill offsets unchanged. Mid-eval cadence is V2g's (100M-step chunks, 100 games/mode).
The A-link watcher (`experiments/v2g_alinks_watch.sh`, tmux `v2g_alinks`) follows `INDOCOCO_WATCH_X` (default exp_V2g2).

**V2g (stopped at +0.5B / 75,362.3M, checkpoints kept; EXPERIMENTS.md "V2g").** Started from V2d (270 wide), V2e obs and the V2f link trigger off
(as deploy runs 270-wide models), `experiments/train_v2g.toml` + `v2g.toml`, launcher `experiments/v2g_launch.sh`
(refuses to start without `STAGE0_OK=1`: Stage 0 failed, see below). New pieces and their data flow:
- *Galactus defence drills* (`src/galactus_drill.rs`, setter `kind = "galactus_drill"`, `set = "musty" | "double_tap"`).
  Offline: `tools/galactus_drill/build_bank.py` turns Chiefs' replay seed sets (`/workspace/replay-analysis/
  galactus_{musty,doubletap}_seeds`) into `assets/galactus_drill/<set>_seeds.csv` (start states: ball, Galactus car,
  our car; uu, uu/s, rad/s, quat, boost; per-seed weight, recorded hit / wall times, rebound spot) and `<set>_paths.csv`
  (Galactus car + ball at 30 Hz from the seed to the hit + 0.3 s). Musty: the -1.0 / -1.5 s rows, V2e#5 excluded (28
  seeds). Double tap: true double taps (offsets 0 / -0.5 + backboard hit) half the draws, reads off our backboard the
  other half (34 seeds; reads off Galactus's own back / side wall dropped). The banks are embedded (`include_str!`,
  `dir` overrides) and parsed once into a static cache with unit checks and normalized cumulative weights.
  Episode: `apply` draws seed (weighted), our spot (8 spots, default 30/40/30 actual / ready / failure), left/right
  mirror and noise, turns the frame so the defended net is ours, state-sets ball + Galactus + defender (explicit flip
  state and wheel-contact flags: RocketGPU's `refresh_car_contacts` is a no-op), and hands a `DrillEp` to `SharedInfo`
  (`SetterLog::start_drill`). Each step, after `pre_step` sets the policy controls and before physics,
  `CriticExtraProvider::pre_physics` (fork patch `v2/patches/indococo-ppo-v2g-drill-hook.patch`, called by `sim.rs`
  and the rgpu batch loop, which re-uploads a dirty env with `set_env`) plays the recorded attacker / ball for
  `handoff_s` (1 s; whole path for `full_playback` seeds or `attacker = "playback"`), then drives the attacker with the
  Rust Galactus port (`INDOCOCO_GALACTUS_DIR`, 1-step action delay). After physics `SharedInfo::update` runs
  `DrillEp::update`: attack hit, defender touch (stops the playback), touch-before-second-touch bonus (window from the
  wall hit / seed to the attack hit), goal-side bonus at the hit, jump / aerial-contact-before-hit flag, and the end
  (goal, save, clear past midfield, 6 s timeout). `CombinedReward` adds the per-car drill bonus after the reward mix
  (`Reward/galactus_drill`); saves / concedes stay on the normal terms; `setter_scale.galactus_drill.chain_dash = 0`.
  `DrillEnd` (terminal) and `BotTruncate` (timeout) end the episode; `Drill/<set> *` metrics (concede, touch-first,
  goal-side at hit, save / clear / timeout, jump-or-aerial before hit, attacker hit, port share, concede per spot)
  go to metrics.jsonl. Eval: `indococo-train galactus-drill <ckpt> <set> <episodes> <threads>` (same hook order as
  `sim.rs`; `GDRILL_PASSIVE=1` / `GDRILL_ATTACKER=playback` for the port validation). Drills run only in frozen-opponent
  rollouts (`weight = 0`, `opp_weights`). Limits: the fullgpu backend computes rewards on the GPU (no drill bonus); a
  Galactus *league* opponent is not possible on the rgpu batch backend (it asserts no external opponents).
- *chain_seed* (`src/chain_seed.rs`): cars 0 / 1 spawn in a Titan chain-link pose (Chiefs' link `land` rows,
  `assets/chain_seed/titan_link_seeds.csv`: full replay orientation rocked onto two wheels, z 26-30, speed, spin),
  turned toward the ball; jump / flip flags and timers clear; no wheel contacts written (the first tick computes them).
  A Titan link is dodge-only: a jump + direction press with < 3 wheels down flips straight from that pose.
- *Stage 0* (`src/chain_stage0.rs`; `pub` under `train` for the cross-check): the link seeds on the RocketGPU compat
  arena, stepped like the trainer (8-tick steps, the deploy macro's V2 1-tick release, optional kernel link trigger).
  Schedules Alternate / Cycle3 / Hold, `Oracle` (ts8: press on steps that start in the link pose) and `TickOracle`
  (120 Hz physics bound). `Truth` per tick: dodge = `has_flipped` rising; armed = a landing (>= 3 wheels, z < 40)
  <= 30 ticks after its dodge; link = the next dodge <= 36 ticks after an armed landing (ReplayProxyDash's rule at tick
  resolution); wavedash link = also lands as a dash. Gate G0: links per armed landing >= 0.7, median gap <= 24 ticks,
  median chain >= 4 at 1400 uu/s (reported for both link kinds). `indococo-train chain-crosscheck <ckpt> <episodes>
  [team size]` scores self-play per tick with `Truth` next to the per-step proxy.
- *Per-tick link counter* (`h2h_counters::TickLink`, h2h via `env::step_env_ticks`): Stage 0 truth per car per
  physics tick in every h2h game; keys `tick_dashes_per_car_min_*`, `tick_links_per_car_min_*`, `tick_links_per_dash_*`,
  `tick_mean_chain_len_*` (dodges per chain) and `tick_dodge_dirs_*` (dodges and clean landings by direction class from
  `flip_rel_torque`: fwd / fwd_diag / side / back / none). The V2g chain gates read it; the 8-tick proxy stays beside it.
- *Dodge split* (`dodge_split::DodgeSplit`, per car per physics tick inside the h2h worker, so `indococo-train h2h <a> <b>
  <games> <threads>` is also the offline tool; keys `dodge_split_{a,b}`): every dodge below z 150 goes to bucket A (the
  pose BEFORE the press tick is floor pose, >= 2 wheels or z < 40, up.z > 0.7, and a floor landing <= 72 ticks = 0.6 s
  earlier: link-like) or B (everything else; also B_floor_pose_not_recent, B_air, B_counter_links). Per bucket: direction
  mix with the counter's clean-landing (`landed`) and pop-off rate per direction (`pop12`, `pop48` = max z > 40 within 12 /
  48 ticks of the press, cut at the next dodge; `pop_to_landing` stops at the armed landing), press-pose |roll| / z / vz /
  wheels, counter links. `tools/dodge_split_table.py <h2h json files>` prints the markdown tables; `--row` gives the compact
  per-mode summary that `experiments/v2g_launch.sh` appends to `logs/mid.jsonl` as `dodge_split_vs_tm13`.
- *A links* (inside the dodge split, Emmett 2026-12-07): an A link = bucket A (floor pose within 0.60 s of a floor
  landing) and no jump since that landing (a `has_jumped` edge on a tick with no dodge start: RocketSim raises
  `has_jumped` together with `has_flipped` on a rock dodge's press tick). A chains: an armed landing of a non-A-link dodge
  starts a chain, each A link whose landing re-arms extends it. Keys `alinks_{a,b}`, `alinks_per_car_min_{a,b}`,
  `alink_chain_starts_*`, `alink_mean_chain_len_*` ((starts + links) / starts), `alink_chain_hist_1_to_8plus_*`; the old
  `tick_links_per_car_min_*` stays beside them. `INDOCOCO_HOP_PAY=1` (needs `INDOCOCO_V2E_CHAIN=1` and
  `HOP_PAY_CONFIG` or `H2H_REWARD_CONFIG`) also runs the run's chain_dash tracker per tick on the trace and reports
  `hop_pay_*`: tracker links split by jump since the landing, how many got paid, pay, floor wheels at the dodge.
  `experiments/v2g_alinks_watch.py` (tmux `v2g_alinks`, 8 cores, nice 19) runs this per new mid-eval row
  (1000 / 600 / 400 games) and appends `logs/alinks.jsonl` with the +0.5B / +1B A-link gates vs V2d.
- *Pop-off check* (`indococo-train popoff <ckpt> <episodes> kickoff|chain_seed [team size]`): every dodge from the
  rocked pose (1-2 wheels, z < 40) with the press-tick pose (wheels, suspension, vz, roll, roll rate) and pop-off
  (max z > 40 in 12 ticks); links split seeded (chain from a chain_seed spawn) / natural, mid-chain / last; spawn pose
  after 0-3 ticks. `chain_stage0::delay_sweep` (`STAGE0_DELAY=1`) sweeps the oracle's press delay after landing.
- *Chain search, offline* (`src/chain_search.rs`, Emmett 2026-12-10, write-up `replay-analysis/search_research/
  chain_search_offline.md` on the box): a search-only chain-dash controller on exact copies of the live arena. Data path:
  env tick loop (`indococo-train chain-search <ckpt> <kickoff|chain_seed> <episodes> <steps> <policy|search> [workers]
  [pool]`) -> per car Stage 0 `Truth` (dodge start / landing / armed) -> `chain_search::Ctl` (an armed landing or a
  chain_seed spawn opens a 36-tick window; decisions at age 0 / 8 / 16 / 24 until a press, <= 10 search links per
  chain) -> `chain_search::plan`: the live arena is state-copied (`Arena::copy_state_from`, RocketGPU
  `rg_arena_copy_state` from `v2/patches/rocketgpu-chainsearch.patch`; `Arena::clone` only builds the reusable
  `Scratch` arenas once) into one arena per (wait roll 0/-1/+1, press delay 0..28 step 2) task on a rayon pool, each
  task branches 8 dodge directions (360 link candidates) plus one don't-link rollout (the policy's current controls
  held), 48 ticks open-loop, other cars hold their last input -> hard rejects (pop-off z > 40 before the dodge lands,
  flip lost while waiting, press that does not dodge, no landing by the horizon, flip gone at the horizon) -> score =
  ground speed gained along the decision-time ground heading + 100 if re-armed (dash landing, >= 2 wheels, flip
  available, z <= 40); best wins, don't-link wins ties -> tick-level override controls (Stage 0 neutral throttle 0 +
  handbrake, wait roll, dodge-only jump edge + direction held) until the link lands -> `chain_stage0::score` (links per
  armed landing, `Run::chain_lens`, gaps, land -> link) + link pop-off, dodge directions and per-decision ms (pool and
  1 thread, the same plan asserted). `policy` mode = the checkpoint alone on the same setups. Test:
  `chain_search::tests::clone_continues_bit_exact` (clone and state copy stay bit-identical through a dodge; plan on 1
  vs 4 threads equal); `clone_and_tick_cost` (ignored) prints clone / copy / tick us.
  Variants (env, default off): `CHAIN_SEARCH_DRIVE=1` (the policy's throttle / steer / boost / handbrake held from
  the decision drive the wait and the dodge, rolled out and executed, instead of Stage 0's coast), `CHAIN_SEARCH_ZALL=1`
  (z <= 40 is a hard reject on every rollout tick, also after the landing), `CHAIN_SEARCH_ENTRY=1` (entry-dash search,
  primary landing variant: when the V2 macro releases jump for a car, i.e. the policy starts a dash,
  `plan_entry` state-copies the arena into 13 dodge press delays (1..25 ticks, jump released until then) x 8 dodge
  directions + the policy's own dash, 72-tick rollouts, scores the touchdown (`entry_score`: |roll| 15, roll rate 4 rad/s
  with the dodge torque's sign, vz 0, two wheels, flip available, landing armed = within 30 ticks of the dodge) 2 ticks
  after the landing; the best candidate's controls are executed until the landing, then the chain search takes over; the
  JSON `entry` block + `landing` block report decisions, moves and the touchdown vz / roll rate / roll), `CHAIN_SEARCH_AIR=1` (fallback, pre-landing
  air-roll search: `chain_search::air_trigger` = airborne, z < 150, falling, dodge flipped <= 0.3 s ago; every 4 ticks
  `plan_air` state-copies the arena into 150 (roll x pitch x hold) candidates + keep-policy, 64-tick rollouts, scores
  `pose_score` = Titan link pose (|roll| 17.5, pitch -8, two wheels, flip available) 8 ticks after the landing; the
  armed landing then opens the normal chain-search window; the JSON `air` block reports the pose-ok rate at every armed
  landing + 8 ticks, with or without it).
- *Entry-search gate and A/B* (`CHAIN_SEARCH_GATE=1`, write-up `replay-analysis/search_research/entry_search_ab.md`): the entry search takes a dash
  only when `chain_search::gate_block` passes: the ball is at least `CHAIN_SEARCH_GATE_DIST` (1500 uu) away and no opponent within
  `CHAIN_SEARCH_GATE_OPP` (1000 uu) is closing on the ball (Emmett's gate; the Titan-derived 900 uu gate is the same code with opp = 0, its
  closing-speed term is only a saved patch). Blocked intents are counted by reason (`ab.gate`). `indococo-train chain-search ... <a_only>`
  runs the A/B inside one game: team A (the episode's parity side) searches, team B plays the plain policy; per side touches, hard shots
  (ball >= 2300 uu/s after a touch), goals, links, chains and link pop-off by chain position (single / first / mid / last) go in the JSON
  `ab` block, summarized by `search_research/ab_summ.py`.
  Closing-speed term (Titan, `CHAIN_SEARCH_GATE_CLOSE`, default off = infinity): reason 3 blocks the dash when the car closes
  on the ball faster than the limit, closing speed = `(car_vel - ball_vel) . unit(ball - car)` (relative velocity along the line
  of sight). Titan's full gate is `CHAIN_SEARCH_GATE_DIST=900 CHAIN_SEARCH_GATE_CLOSE=1700 CHAIN_SEARCH_GATE_OPP=0`. JSON key
  `ab.gate.armed_ball_near_opp_closing_fast` (the old 3-reason key is still read by `ab_summ.py`). Test `chain_search::tests::gate_reasons`.
  Results: `replay-analysis/search_research/entry_search_ab_titan.md`.
- *Chain search in the deploy bot* (`src/deploy_search.rs`, `rlbot` feature, deploy-r6): the same `chain_search` code runs in
  `indococo-rlbot` when `--chain-search`, `INDOCOCO_CHAIN_SEARCH=1` or a `chain_search.on` file next to the exe turns it on
  (off by default; the startup line says `chain_search ON (gate ...)` or `chain_search off`). Data path: RLBot packet ->
  `GameStateEnricher` shadow arena (stock RocketSim 0.3.3) -> policy controls -> dash macro / V2f2 link trigger ->
  `TickHook::tick(frame, arena, car, decided, released, policy, &mut send)` (added to `rlgymppo-rlbot` by
  `v2/patches/indococo-ppo-rlbot-tick-hook.patch`, applied by `v2/setup_third_party.sh`, `TICK_HOOK_PATCH=0` skips it) ->
  `DeploySearch`: per frame `Truth` (dodge start / landing / armed) -> `Ctl::observe`; on a policy dash decision (a fresh
  press or one the trigger released) `gate_block` (opponents from the shadow arena, teams from `CarInfo`) -> `plan_entry`
  (13 press delays x 8 directions + no-op, 72-tick rollouts on state copies of the shadow arena) -> the chosen entry
  controls until `ENTRY_HORIZON`; after a landing `Ctl::want` -> `plan` -> `decide` (chain links), with a late press sent on
  the first frame at or after its tick if RLBot skipped a frame (a press is never dropped; test
  `deploy_search::tests::entry_press_is_never_dropped`). `chain_search::CopyState` hides the RocketGPU / stock difference
  (`copy_state_from` in training, `clone_from` in the pack). Gate default `deploy_search::DEFAULT_GATE` (applied unless
  `CHAIN_SEARCH_GATE` is set): Chiefs' Titan gate (dist 900, opp 0, close 1700), chosen because chaining is the priority
  (`replay-analysis/search_research/entry_search_ab_titan.md`); search threads `INDOCOCO_CHAIN_SEARCH_THREADS` (default min(8, cores)).
  `indococo-rlbot --chain-search --chain-search-selftest <s>` runs a 1v1 in RocketSim (car 0 plain policy, car 1 the real
  RLBot agent + search through generated packets), prints dodges / dashes / links per minute and the plan latency, and fails
  unless entry and chain plans fired and plan p99 < `INDOCOCO_CHAIN_SEARCH_BUDGET_MS` (30).
- *First-jump ground-entry interception* (deploy only, 2026-12-12): before this, entry search only fired on an
  airborne wavedash intent (`fresh_dash` / trigger release), so a normal ground jump that became a front flip was never
  converted (Chiefs' V2i real-game replays: 33 of 38 non-kickoff gated open-field dodges were plain airborne flips).
  Now `DeploySearch::tick` also checks `ground_flip_intent` when there is no air intent and no chain link is committed:
  the policy presses jump fresh (`!prev_sent_jump`), `policy.pitch <= 0.1` (not leaning back for an aerial), the car is on
  the ground, not demoed, `z < 25` and upright (`rot z_axis.z > 0.9`, flat floor), forward speed >= 350 uu/s and total
  speed < 2150 uu/s (not supersonic). On a decision frame the same `gate_block` Titan gate runs, then
  `chain_search::plan_ground_entry` instead of `plan_entry`: 50 candidates (`GROUND_DELAYS` = 10 dodge delays
  78..114 ticks x `GROUND_DIRS` = 5 forward / side directions) rolled out `GROUND_HORIZON` = 148 ticks on shadow-arena
  state copies. `ground_entry_ctl`: a 1-tick tap jump at t = 0, pitch 0.3 (gentle nose-up) on ticks 1..=40, roll
  `roll_dir * 0.45` in the 24 ticks before the press (pre-dash lean so it lands tilted ~15 deg on two wheels), the
  wavedash dodge at the chosen delay, then policy drive. A candidate is rejected if at the press the car is already
  grounded, z > 65 or still rising. The plan is used only if the best candidate lands armed with score >=
  `GROUND_MIN_SCORE` (-20); otherwise the policy's own jump runs unchanged. `ground_entry_frame` executes it (press on
  the first frame at or after its delay, late presses counted); the ground plan holds the entry for `GROUND_HORIZON`,
  and the armed landing hands to the normal `Ctl` chain-link search. Tests:
  `chain_search::tests::ground_entry_lands_armed_from_flat_drive`, `deploy_search::tests::ground_entry_frame_fires_tap_then_dash`.
  120 s 1v1 `--chain-search-selftest` on `checkpoints_to_test/v2i_76064M.bpk`: chain links 0.50 -> 7.50/min (1 -> 29),
  floor dashes 1.50 -> 10.50/min, 0 late presses, plan p50 3.3 ms / p99 6.2 ms (< 30 ms budget).
- *Live-replay fixes + low-velocity trigger* (deploy only, 2026-12-12, uncommitted; from replay-analysis/v2i_cs_ground_trigger/findings.md):
  (1) `ground_entry_ctl` forces boost off for t <= press tick (boost through the hop floated the car above z 65 and the
  dodge became a tumble: 0/8 dashes boosting vs 8/11 not); rollout and live share it, so both agree. (2) Ground entries
  (policy jump or low-velocity trigger) are skipped when `is_kickoff(ball)` (centre ball, |x|,|y| < 10, speed < 50).
  (3) `DeploySearch.last_land` (any dodge landing) + `ctl.want(t) != Policy`: no ground entry for 60 ticks after a landing or
  while a chain window is open. (4) Live press guard: while descending with z > 28.5 the press waits up to 3 ticks past its
  planned tick (pre-dash lean continues). (5) `low_vel_accel_intent`: grounded on flat floor, forward speed >= 350, speed <= 1400,
  throttle > 0.5, |steer| < 0.3, pitch <= 0.1, CarState.boost < 50 (0..100 scale) and the policy not pressing jump, at most
  one plan per 90 ticks (`last_low_vel_plan`), same Titan gate and kickoff / lockout checks, then the same
  `plan_ground_entry`. Tests: `deploy_search::tests::{ground_entry_never_boosts_through_the_hop, kickoff_lockout_and_press_wait, low_vel_accel_gate}`.
- *Planner scaffold, offline* (`src/planner.rs`, `indococo-train planner-bench`): PPO top-K + keep-current + Gumbel-tail candidates, 120-tick
  rollouts with PPO driving both sides at temperature 0.5 (common random numbers), leaf = critic + `ball_w` x `ball_term` (ball-physics
  goal-within-3 s, `tools/ball_mix.py` is the Python twin) or the goal terminal, override only above a 0.1 margin. Tests
  `ball_term_matches_python`, `candidates_and_margin`.
  Batching: every rollout step is one `actor_logits` call over all live candidates x cars, and the leaves are one critic
  pass (lockstep). `PLAN_STRIDE` (default 8) is how many physics ticks each sampled action is held after the first 8
  (`planner::rollout_chunks`, test `rollout_chunks_cover_the_horizon`): 8 = 15 actor passes per 1 s plan, 16 = 8, 24 = 6.
  The root, rollout and critic passes run inside the planner's rayon pool (`PLAN_THREADS`), which sets the burn flex GEMM
  thread count. Timing and concede check: `replay-analysis/search_research/planner_batch_stride.md`.
- *Critic gate, offline* (`indococo-train critic-gate <actor> <critic A> <critic B> <mode> <episodes> <workers> <out.csv>`,
  `tools/critic_gate.py`, write-up `replay-analysis/search_research/critic_gate.md`): is a critic good enough to score a
  state 1 s ahead? Data path: env loop (actor greedy + 3% random, deploy macro) in self-play (`selfplay-kickoff`,
  `selfplay-default`) or the Galactus drill (`drill-musty` / `drill-double_tap`, seeds from the replay banks) ->
  every Nth step both critics' values (`Net::forward` on the obs the actor sees) + ball / car state + the episode's
  goal tick and team -> one CSV row per car-step -> `critic_gate.py` labels any window (goal for / against within
  1.0 / 1.5 s, censored windows dropped), AUC with an episode bootstrap, ballistic-baseline AUC, calibration quintiles,
  value separation, the drill danger check and real-seed outcomes. Read-only: no training, no weights written.
  `critic_gate.py --selftest` checks the AUC code.
- Training drills use `attacker = "playback"` (the port as attacker cut collection to 4-6k SPS); the mid-eval drill
  eval uses the port.

**V2e (staged, not launched; DESIGN.md "V2e staged").** V2d plus, behind env toggles that default off:
`INDOCOCO_V2E_OBS=1` appends 78 obs columns after the 270 block (per car x 6 slots: 4 wheel contact bits, 4 suspension
compressions / 20 uu, world contact normal, flip_time, auto_flip_timer; width 348), and `INDOCOCO_V2E_CHAIN=1` switches
chain_dash to per-tick, floor-only links from an 8-tick RocketGPU trace, with a supersonic headroom factor and a
reward-share regulator (target 1.5%, hard stop 3%). Both read RocketGPU wheel-runtime fields added by
`v2/patches/rocketgpu-v2e.patch` (applied by `v2/setup_third_party.sh` on top of `rocketgpu.patch`, `V2E_PATCH=0` skips).
Warm start from a V2d checkpoint: `INDOCOCO_OBS_TEAM=1 INDOCOCO_OBS_PRED=1 INDOCOCO_V2E_OBS=1 indococo-train widen-v2e
<V2d ckpt> <dst>` (zero new input rows, parity printed as `WIDEN_V2E {...}`). Launcher `experiments/v2e_launch.sh`
(init + KL anchor = `START_CK`, second mid-eval opponent `V2B=<V2d ckpt> OPP2_NAME=V2d`). `src/v2e.rs` holds the
toggles and scales.

**V2e final design (built 2026-12-04, launch pending).** Third toggle `INDOCOCO_V2E_LINK_TRIGGER=1` (exported by
`v2e_launch.sh`): an in-step link trigger, no new action. For a jump + dodge-direction choice the physics holds jump
released until the first tick where the car has < 3 wheels in contact, `has_jumped = false` and its flip is available
(z < 150), then presses it, so the jump rising edge lands inside the 8-tick step; any pitch sign (backward / sideways).
It lives inside the RocketGPU per-tick car step (`StepEnvPreTickCar`, CUDA and CPU block paths;
`v2/patches/rocketgpu-v2e-link.patch`) and, per tick, in the RLBot agent (`rlgymppo-rlbot/src/agent.rs`, fork patch
`v2/patches/indococo-ppo-v2e-link.patch`). The host V2 dash macro skips its 1-tick release for those cars when the
trigger is on. Known limit: the backward entry of the reference burst is a dodge with `has_jumped = true`, so the
trigger does not place it; it places later links (test `v2e_link_trigger_multi_link_burst_at_ts8`: mid-chain at ts8,
trigger on 1 low link, off 0).
Chain reward (`INDOCOCO_V2E_CHAIN=1`, `src/rewards/chain_dash.rs` `step_v2e`): a chain starts at a dodge whose speed just
before it is < `v2e_chain_start_max` (1600); a later floor-pose dodge (>= 1 floor wheel) within `v2e_link_window_s` 0.3 s
of the last floor landing is a link (full pay <= 0.1 s, linear taper to 0.3 s). Links pay on the chain's NET speed gain
above the entry speed (running high-water mark), x2 (`v2e_link_scale`); lone wavedashes pay the V2d formula x0.5
(`v2e_wavedash_scale`); a jump + direction choice with no dodge costs `v2e_no_dodge_cost` 0.01. The regulator is cap-only
(cuts x0.9 per step above the 3% hard stop, relaxes back to 1).
Setters (`train_v2e.toml`, sum 1.0): `chain_dash` variants `ground` 0.05 (grounded 400-1600 uu/s, 0-50 boost, centred
triangular draws), `mixed` 0.03 (half grounded, speed centred 700-800), `mid_chain` 0.02 (15-45 uu, rolled 12-22 deg onto
2 wheels, flip re-armed), airborne `chain_dash` 0.02; `two_v_one` 0.05 (2 attackers vs one defender at the net).
Roles: `playmaking_bump` becomes the clearing credit (weight 660 = 55% of goal 1200): any car that bumps or demos an
opponent pays when the opponent's velocity changed by >= `v2e_clear_min_dv` 300; the victim is never paid. The
`double_commit` penalty is multiplied by `team.v2e_two_v_one_mult` 2 while the penalised team attacks into exactly one
living opponent in its half. Team spirit stays 1.0.
RLBot pack: the pack obs appends the V2e columns from the shadow sim (`vendor/rocketsim` `Arena::v2e_wheel_sample`,
side channel `rlgymppo-rlbot/src/v2e_rlbot.rs`); auto-loaded weights of width 348 turn on the V2e obs and the link
trigger; trigger fires and wheel contacts are logged to `v2e_link_trigger.log` (`INDOCOCO_V2E_LINK_LOG`).
Deploy fixes (2026-12-05, after V2e 79470M made 0 dodges vs Galactus): (1) the agent runs its per-tick logic once per
physics frame (`match_info.frame_num`). RLBot launches Rocket League with `PacketSendRate=240` on a 120 Hz sim, so a frame's
packet can arrive twice; the link trigger used to run again on the repeat, saw its own just-pressed jump as
`link_prev_sent_jump` and released it before the physics tick, so jump was never pressed for a jump + direction choice
(0 dodges, neutral double jumps only). A repeat now resends the frame's controls (fork patch
`v2/patches/indococo-ppo-rlbot-frame-dedup.patch`). (2) The pack's V2e `flip_time` column (`obs::pack_flip_time`)
follows RocketSim (keeps counting after a flip ends, so ~1.25 s clamp most of the time) instead of the enricher's 0 when
not dodging. Offline check: `indococo-rlbot --parity <seconds>` (`src/rlbot_parity.rs`) drives one car of a RocketSim
1v1 through the real agent on generated packets (1 and 2 packets per frame), diffs its obs against the trainer obs and
asserts it still dodges and agrees with the trainer argmax on >= 85% of decisions. Harness knobs:
`INDOCOCO_PARITY_LAG=<ticks>` delays the agent's controls (input lag), `INDOCOCO_PARITY_PERTURB=demo0|jumped_sticky|
no_input|frame_const` corrupts one packet field (demolished_timeout 0, has_jumped stuck true, last_input zeroed, constant
frame_num) to see which real-packet differences would change behaviour.
Deploy r3 (2026-12-05, retest of V2e 79470M on a10fcfc still showed ~no flips): start-up line now ends
`build <commit>[+dirty@time] deploy-r3, frame_dedup on, ctrl_log on|off` (`build.rs` -> `INDOCOCO_BUILD_GIT`, set by
`v2/build_rlbot.sh`). Opt-in per-frame control log (`rlgymppo-rlbot/src/ctrl_log.rs`, same fork patch): on with
`INDOCOCO_DEBUG_CTRL=1` or a file `debug_ctrl.on` next to the exe; writes `indococo_ctrl_debug.csv` next to the exe
(`INDOCOCO_DEBUG_CTRL_PATH` overrides): frame, packets the previous frame got, match phase, policy action, held and sent
controls, the packet's air_state / has_jumped / has_double_jumped / has_dodged / dodge and demo timers / z / last_input,
and the shadow sim's wheel bits. End of match (`connection to core closed`) exits 0 with one line instead of a panic.
Finding (live link log from the retest + harness): the deploy matches training. The link trigger presses jump only when
`has_jumped = false`, so for EVERY car in V2e training and in the V2e mid-evals/h2h (`INDOCOCO_V2E_LINK_TRIGGER=1` on
the eval env too) a jump + direction choice can never flip after a jump: no kickoff flips, front flips, half-flips or
aerial dodges, only low (< 3 wheels, never jumped) link dashes. The trainer-driven harness car's dodges are 100% low
(z < 60); live, the agent pressed 7 link dashes in ~5 min (z 24-50, packet `has_dodged` true right after). A flip-
capable policy needs a training change (e.g. pass jump through when `has_jumped` and the flip is still available), not
a deploy change.
**V2e + air dribble (resumed in place, 2026-12-04; EXPERIMENTS.md "V2e + air dribble").** Same run dir
(`exp_V2e`), obs width 348 and policy shape; the launcher is unchanged and is pointed at new templates with
`TRAIN_TMPL=train_v2e_ad.toml REWARD_TMPL=v2e_ad.toml` and a new binary (`B_RUN`/`BE_RUN`). Data path addition:
touch events (`KWI47_NOEVENTS` touch ticks) + car/ball state -> `src/rewards/air_dribble_carry.rs` `AirDribbleCarry`
(individual term, logged as RewardShare/RewardAbs `air_dribble_carry`): pays `pay_per_retouch` 1.5 x
clamp(goalward ball speed / `goal_speed_ref` 800, 0, 1) when the same airborne car re-touches the ball above
`min_ball_z` 300 uu (the first aerial touch pays 0); a sequence breaks on landing, ball <= 300, a contested or other-car
touch; capped at `possession_cap` 15 per car per possession (reset by an opponent touch or a goal); 0 within
`wall_margin` 250 uu of a side/back wall or the ceiling (anti wall-tap farming). Weight 0 (off, not built) in `v2.toml`
/ `v2e.toml`, 1.0 in `v2e_ad.toml`; `air_dribble_bump` stays 0. New setter `air_dribble_roof`
(`team_setters::AirDribbleRoof`, 0.04): ball on or just above the dribbler's roof (z 132-175, offset -25..45 uu along
the nose), car grounded (half) or rising (30-250 uu, vz 100-500, jump used, flip kept), 300-1100 uu/s within 25 deg of
the nose, boost 40-100, anywhere x +-2600 / y +-3200, any yaw; the other team's car grounded and goal-side 1500-3500 uu
away. `train_v2e_ad.toml` vs `train_v2e.toml`: aerial_defense 0.03 -> 0.05, pre-goal replay 0.08 -> 0.10,
low_air_turn 0.06 -> 0.02, angled_slow_start 0.06 -> 0.02, air_dribble_roof 0 -> 0.04 (sum 1.0).

V2 is one policy for 1v1 / 2v2 / 3v3 (obs270 = team-ext + prediction obs, the 90-action table, tick skip 8,
the same 2048-2048-1024-1024 MLP and plain critic as TM13), trained on the RocketGPU simulator. EXPERIMENTS.md "V2" has
the run notes and numbers.

**V2f windowed link trigger (built 2026-12-06; EXPERIMENTS.md "V2f").** V2e's trigger was on for every jump + direction
choice, so it ate kickoff flips, front flips from flat ground, half-flips and dodges after a jump (it only pressed with
`has_jumped = false` and < 3 wheels). V2f arms it only within 36 ticks (0.3 s) of a dash landing:
- RocketGPU (`v2/patches/rocketgpu-v2f-window.patch`, layered on the v2e patches): `V2eRecordTick` keeps per car
  `v2f_dodge_air` (a dodge started since the last floor contact) and `v2f_dash_land_seq` (the tick a dodging car got
  >= 3 floor wheels back). `StepEnvPreTickCar`: a jump + direction choice is armed when the car's team bit is in
  `cfg.v2e_link_trigger` and `v2e_seq - v2f_dash_land_seq < 36`; then (and records `v2f_armed_press_seq`) jump passes
  through if `has_jumped` with the flip left (aerial dodge), else (V2f2, "delay, never drop"): link-ready (< 3 wheels,
  `has_jumped = false`, flip available, z < 150) and jump not applied last tick -> press (link dodge); a fresh press
  (`v2f_raw_age` < `kV2fPressHoldTicks` = 2: ticks since the host jump went 0 -> 1) not yet applied -> wait released;
  anything else raw. So a 4-wheel press fires as a normal jump 2 ticks late, a press held from before the window stays
  held (V2d), and nothing ends a step zeroed (host presses start on tick 0 or 1). V2f (before 2026-12-06 3 AM ET)
  dropped a press whose window never opened: it ate V2d's follow-up dashes (Chiefs' smoke-trace review).
  `v2f_armed_edge_seq` records an armed press that reached the physics as a rising edge. Unarmed: raw controls.
  Eval-only link counters (`v2f_links_trig` / `v2f_links_raw`, mod-256 bytes in the old `v2f_pad`, exposed by
  `rg_v2e_cars`, never read by the physics): an applied jump rising edge with a direction press from a link-ready pose
  (< 3 wheels, no jump / flip used, z < 150, not demoed) inside the 36-tick dash-landing window. `trig` = the link rule
  released a fresh press that had waited >= 1 tick (`v2f_raw_age` >= 1); `raw` = the press went straight through (age
  0: armed or not, V2d sides count too). The 2-tick fallback jumps from 4 wheels and is no link; neither is a dodge
  after a jump (`has_jumped`) such as the smoke trace's t=2648. The armed flag is never the source of a link.
  `cfg.v2e_link_trigger` is a team mask (env -> 3; `Arena::v2f_set_link_teams(mask)` sets it for arenas created next on
  the thread); `rg_v2e_cars` exposes `v2f_dash_land_seq` / `v2f_armed_press_seq` / `v2f_applied_jump` /
  `v2f_armed_edge_seq`.
- Host: the V2 1-tick release (`dash_macro::release`) runs for every car again (V2e skipped link candidates).
  `dash_macro::link_jump(chosen, st, prev_jump, armed, press_age)` (+ `PressAge`) is the CPU mirror; RLBot `LinkWindow` (fork
  `rlgymppo-rlbot/src/dash_macro.rs`, floor = wheel hit normal z > 0.5) tracks the window per frame in `agent.rs`;
  `--parity` (`src/rlbot_parity.rs`) replays training's release + windowed trigger.
- h2h (`train.rs h2h_worker`): per arena mask = the 348-wide sides only (`h2h_link_side`), so V2d / TM13 play their
  normal controls. V2f2 adds `links_trigger_per_car_min_{a,b}` / `links_raw_per_car_min_{a,b}` (slots 77-80,
  `h2h_counters::LinkCounter` takes the per-decision deltas of the kernel counters; also in `galactus-h2h`, side a).
  `galactus-h2h` seeds every game (kickoff spawn from `gal_kickoff_seed`, spawn jitter, candidate 3% random actions,
  all from the worker seed + game index; `GAL_LEGACY_SEEDING=1` = the old unseeded eval) and `TRAJ_DUMP` writes its
  games like h2h. New h2h counters (`h2h_counters::FlipCounter`, slots 69-76): `dodges_per_car_min_{a,b}`,
  `kickoff_flip_rate_{a,b}` (car-kickoffs with a dodge before the first touch), `half_flips_per_car_min_{a,b}` (dodge
  then grounded facing reversed, dot < -0.7, within 15 steps).
- Reward (`v2f.toml`): chain_dash 80, lone wavedash x0.375 (= 75% of V2d's pay), flat link bonus `v2f_link_bonus` 0.5
  per 2nd+ link (cap 6, gain >= 50 uu/s, < 2200 at the link, chain start < 1600, clawback if the chain ends > 200 uu/s
  below entry), no-dodge cost only for an armed press that also failed raw (no jump / dodge / link edge reached the
  physics, `V2eStep::armed_press_failed`).
- Launcher `experiments/v2f_launch.sh`: KL anchor (V2d) held at 0.1 until +0.5B (T0 shifted), then halves every
  200M; V2d flip baseline once (`logs/v2d_flip_baseline.json`); after each mid-eval, dodges/min < 70% of V2d's writes
  `PAUSED` and stops.
Tests: `env::tests::v2f_unarmed_flips_are_raw` (kickoff flip, 4-wheel front flip, half-flip: one dodge each, trace
identical with the trigger off), `v2f_armed_window_aerial_dodge_and_flat_press_jumps` (4-wheel press in the window
jumps <= 2 ticks after the raw one), `v2f_link_trigger_chain_link_in_window` (press while rocked onto 2 wheels links),
`v2f2_armed_press_never_ends_a_step_zeroed`, `v2e::armed_press_failed_needs_no_edge_in_the_step`,
`chain_dash::v2f_link_bonus_guards_cap_and_clawback`, `h2h_counters::flip_counter_kickoff_front_and_half_flip`.
RLBot agent: the 1-tick release now compares against `last_sent` (the controls applied on the previous frame, =
training's `last_controls`) instead of the previous held choice. `indococo-rlbot --parity` starts with a scripted
control gate (`script_gate`: kickoff flip, ground front flip, half-flip, aerial dodge, chain entry; `Bot::set_script`
replaces the policy) that requires identical applied controls trainer vs agent (2 packets per frame) on every tick.
Per-tick trace: `indococo-train trace-v2f <ckpt A> <ckpt B> <out.csv> <decisions>` (one kickoff game at a time on the
RocketGPU CPU arena, the trainer's step split per tick; one CSV row per car per tick with raw / released / applied
controls, kernel window state and car state; columns `TRACE_V2F_COLS`).
Known limits: the kernel window is not cleared on a state reset (<= 36 ticks of stale arming); RLBot counts any upward
contact as a floor wheel.

**Sources.** On this branch the fork crates and the simulator are patched local copies under `third_party/` (git-ignored),
not cargo git deps. `v2/setup_third_party.sh` (idempotent, never deletes) builds them:

| dir | what | from |
|---|---|---|
| `third_party/indococo-ppo` | `rlgymppo*` crates | fork @ `6e5866a` + `v2/patches/indococo-ppo.patch` (KWI-45..48 batch backend, CARL stub, V2 KL anchor) |
| `third_party/RocketGPU` | the `rocketsim` crate (`[patch.crates-io]`) | thecosmicskye/RocketGPU 1.4.1 @ `506bb8a` (MIT) + `v2/patches/rocketgpu.patch` (KWI-47 shim, KWI-48 kernels, `gpu48.rs`, V2c demo credit) |
| `third_party/rocketsim_cpu` | RocketSim 0.3.3 renamed, for the per-game ball-prediction arena (`kwi45_cpu_pred`) | `vendor/rocketsim` |

`v2/build_v2.sh cuda` builds the trainer (`torch,kwi45_cpu_pred`, CUDA RocketGPU for `ARCH`); `v2/build_v2.sh cpu`
builds the eval / data binary (`torch,ripple`, CPU RocketGPU: Ripple's forecast arena and `h2h` run per game on the CPU).

**Simulator backends** (`RLGYMPPO_SIM_BACKEND`, read by `rlgymppo/src/environment/rgpu_backend.rs`):

| value | physics | obs / rewards | notes |
|---|---|---|---|
| unset / `rocketsim` | one CPU `Arena` per game (whichever `rocketsim` crate the binary links) | CPU | every eval / data command |
| `rocketgpu_cpu` | RocketGPU CPU batch | CPU | CPU build only |
| `rocketgpu_cuda` | RocketGPU CUDA batch (+ `RLGYMPPO_RGPU=1`, KWI-47 flags `KWI45_SHARE_MESH KWI47_NOLOCK KWI47_PIN KWI47_ONE_GROUP KWI47_STREAM KWI47_NOEVENTS`) | CPU, from the compat arenas | **V2 default** |
| `rocketgpu_cuda_fullgpu` | as above | GPU (KWI-48 kernels: obs270, TM13's 53 reward terms, terminals, prediction) | off for V2: its rewards are TM13's, not `v2.toml` |

The batch backends assert no external opponents (Galactus / Nexto / Ripple) and no action delay; V2 PPO trains against
past selves and fixed checkpoints only. RocketGPU's touch ratio is ~13% below RocketSim's; `experiments/v2.toml` scales
`touch` by 1/0.87.

**Data pipeline.**

```
phase 1 (experiments/v2_phase1.sh, CPU binary + one GPU BC step at a time)
  indococo-train export TM13 -> tm13.safetensors
  normal-obs TM13 (2v2, 3v3; experiments/v2_bc_setters.toml) -> team{2,3}.f32      TM13 states for the team KL anchor
  for round r (beta 1.0, 0.5, 0.2):
    v2-dagger <student> ripple 1v1 -> r<r>/data.{obs.f32,act.u8,meta.u8}            src/v2_dagger.rs
        Ripple (ONNX, ts4, 276 actions) drives one team and shadows every car; a student car executes Ripple's
        controls with prob beta, else its own sampled action; label = Ripple's two ts4 decisions -> 90 table
        (kwi41 quantizer: block mean, weighted nearest row, ties -> previous label)
    tools/v2/bc_dagger.py: CE(label, smoothing 0.1) on all rounds so far + KL(TM13 || student) on team{2,3}
        -> bc.pt -> indococo-train import -> r<r>/ck/1                               init = previous round
  final = last actor + TM13 critic/stats; gate.jsonl = ripple-h2h (final, TM13) + h2h final vs TM13 1v1/2v2/3v3
  (2026-12-01: the student lost the gate, 0.9% vs Ripple and 0% vs TM13 in 1v1, so the PPO run starts from TM13)
phase 2 (experiments/v2_launch.sh, tmux `v2`; START_CK default TM13)
  train_v2.toml (TM13 trainer settings, async_collect, 1 epoch, keep 3) + v2_rewards.toml (v2.toml, spirit origin)
  collect: RocketGPU CUDA batch step -> CPU obs270 / rewards -> GPU policy (fp32, f16 upload)
  learn: PPO + KL(phase-1 actor || pi) (RLGYMPPO_KL_ANCHOR*, coef halves every KL_HALF steps)
  every 100M: checkpoint -> h2h vs TM13 1v1/2v2/3v3 -> logs/mid.jsonl; logs/run_config.jsonl = env + toml hashes per chunk

V2f (experiments/v2f_launch.sh): the V2e pipeline with the trigger armed only 0.3 s after a dash landing (kernel
window state in WheelRuntimeState), h2h arming only 348-wide sides, flip counters in the h2h JSON -> mid.jsonl -> dodge gate.
V2e (experiments/v2e_launch.sh): same phase-2 pipeline. Differences in the data path: the RocketGPU tick applies the
in-step link trigger before each physics tick (`INDOCOCO_V2E_LINK_TRIGGER=1`); the 8-tick per-car trace (wheel contacts,
flip flags) feeds the V2e chain reward on the CPU; obs rows are 348 wide (270 + 78 V2e columns); init = a V2d checkpoint
widened 270 -> 348 (`widen-v2e`, actor + critic + KL anchor). Deploy path (RLBot pack): RLBot packet -> shadow sim
(`vendor/rocketsim` enricher; repeated packets of one `frame_num` resend the frame's controls) -> V2e wheel columns
(`flip_time` rebuilt by `obs::pack_flip_time`) + per-frame link trigger in the agent -> policy.
  metrics.jsonl: Reward/*, RewardWeight/* (weight x ramp), RewardRawAbs/*, RewardShare/*, PPO/kl_anchor, explained var
```

**Chain dashing (V2b, staged; EXPERIMENTS.md "V2b").** Four pieces, each off unless turned on:

| piece | where | switch |
|---|---|---|
| ts8 dash macro: when a car presses jump + a dodge direction (pitch <= 0) while airborne below 150 uu with its flip left but held jump on the previous tick, jump is released for tick 1 and pressed for ticks 2-8, so jump -> dodge is 2 steps, not 3. Action table / obs unchanged | fork `rlgymppo/src/environment/dash_macro.rs`, used by `sim.rs` (CPU arenas), `batch_sim.rs` (RocketGPU batch: 1 + 7 tick steps only when a game needs it) and `env::step_env` (h2h) | train toml `dash_macro = true` (sets `RLGYMPPO_DASH_MACRO=1`) |
| wheel-contact obs: the per-car on_ground column reads wheels / 4 (0 / 0.25 / 0.5) on partial contact instead of 0; 1.0 from 3 wheels, so obs270 width and TM13 compatibility hold | `obs::obs_wheels` | `obs_wheels = true` (`INDOCOCO_OBS_WHEELS=1`) |
| `chain_dash` setter: every car 50-350 uu up, 600-2000 uu/s toward the ball, flip kept, 70% 0 boost (Opti `Chaindash`) | `team_setters::ChainDash` | `[[state_setters]] kind = "chain_dash"` |
| `chain_dash` reward (TM14b: wavedash landing x speed gain, chain bonus) | `rewards/chain_dash.rs` | `[weights] chain_dash` (`experiments/v2b.toml`) |

`experiments/train_v2b.toml` + `v2b.toml` turn all four on; `v2_launch.sh` takes `CFG TRAIN_TMPL REWARD_TMPL B_RUN BE_RUN`
and exports the macro / wheel flags to its h2h evals; `experiments/v2_cutover.sh` switches a running V2 to them at a chunk
boundary. Not covered: the RLBot pack (`src/bin/rlbot.rs`), the Nexto / Necto / Galactus / Ripple eval harnesses and the
KWI-48 full-GPU obs kernel do not apply the macro / wheel obs.

**V2c checks (EXPERIMENTS.md "V2c — Gene's decisions and the CPU checks").**
- Demo credit: RocketGPU 1.4.1 returned from its car-car demo branch before setting the hitter's bump cooldown, so
  `StepEvents.demo` (which reads `bump_cooldown_victim`) never credited the demoer on any RocketGPU path. The `demo` reward,
  `Events/Demos per min` and h2h `demos_a/b` were all 0 while victims were demoed at normal rates. `v2/patches/rocketgpu.patch`
  now sets `car_contact.{other_car_id, cooldown_timer}` in both demo branches, as RocketSim does. Trees set up before
  2026-12-02 need that hunk applied by hand (`setup_third_party.sh` skips patched trees), then a rebuild of both binaries.
- Tests: `sim_parity` (`src/sim_parity.rs`, all builds) runs a supersonic demo through the compat Arena and through
  `GpuBatch` (`set_env` / `step(8)` / `write_back`, the CUDA trainer path) and asserts the trainer's demo / demoed credit.
  `SIM_PARITY_TRACE=1` prints a per-tick trace, also against RocketSim with `kwi45_cpu_pred`. `chain_feasibility`
  (`src/chain_feasibility.rs`, `train` feature, run with `CHAIN_FEAS=1`) grid-searches scripted jump / tilt / dodge
  controllers per tick skip and counts with `ChainDashTracker`.
- h2h JSON (all modes): `demos_per_car_min_{a,b}`, `wavedashes_per_car_min_{a,b}`, `chain_dashes_per_car_min_{a,b}`,
  (since 2026-12-07 wavedashes / chain_dashes use Chiefs' replay proxy, `chain_dash::ReplayProxyDash`: dodge -> 3+ wheels in
  floor pose (z <= 40, inside the walls, up.z > 0.5) within 0.25 s; link = a new dodge <= 0.3 s after that landing; walls, ceiling
  and gain gates no longer count, so the rates are 2-3x lower than the older trainer detector and compare 1:1 with replays),
  `time_to_possession_s_{a,b}` (`h2h_counters::PossessionClock`: mean seconds from losing the ball, meaning an opponent touch
  or the kickoff, to the side's next touch). `N_H2H` is 69.
- Recent-plays viewer (planned): a CPU recorder at chunk boundaries writes episodes, and RLViser renders them to MP4
  headless on EC2 (Xvfb + Mesa lavapipe Vulkan, no GPU) with a burned-in reward overlay. Car rotation comes from the
  sim (`TRAJ_DUMP` now appends each car's forward and up; `tools/rlviser/traj_to_episode.py`). Replay segments use
  `tools/rlviser/replay_rotation.py` (Unreal quat → RocketSim: X-flip, then 180° about car up — without that last step
  cars face backward).

**V2d (EXPERIMENTS.md "V2d", DESIGN.md "V2d as built").** `experiments/v2d.toml` + `train_v2d.toml`, from V2c's latest
checkpoint at the switch, via `v2_launch.sh` (`OPP2_NAME=V2c V2B=<V2c ckpt>`: the second mid-eval opponent is V2c at launch,
keys `vs_v2c_1v1/2v2/3v3`, dir `opponents/V2c_eval`). Data path per step, unchanged in shape: setter mix (`setters::build_mix`,
now with `low_air_turn` / `low_boost_live`) -> RocketGPU CUDA batch sim (ts8, dash macro) -> CPU `StateView` -> obs270 + wheels
and the reward terms below (individual terms after team spirit) -> PPO (1 epoch, KL to the init actor) -> metrics.jsonl
(`RewardAbs/boost_waste`, `RewardAbs/playmaking_*` appear by prefix; `Events/*` chain metrics still use the 0.5 s / 0.25 s
tracker, not the reward's 0.6 s window) -> per-chunk CPU h2h (`h2h_counters`). New pieces:

| piece | where | config (default = V2c behaviour) |
|---|---|---|
| chain gates: `min_gain` (uu/s; below pays 0 and does not link), `monotone_tol` (uu/s; a slower link restarts the chain), `low_boost_below` / `low_boost_mult` (landing pay multiplier at low boost); `Landing` carries `gain_uu` and `boost` | `rewards/chain_dash.rs` | `[chain_dash]` (off: 0 / 1e9 / 0 / 1.0) |
| `boost_waste`: `-(boost used)/100` per step on the ground below `max_speed` with the ball farther than `ball_exempt`, no kickoff, not demoed; individual only (asserted) | `rewards/boost_waste.rs`, `rewards/config.rs` | `[weights] boost_waste`, `[boost_waste] max_speed ball_exempt` (weight 0 = off) |
| start `low_air_turn`: car 50-200 uu up facing away from / across the ball, flip kept, mostly 0 boost; opponent races or is far | `team_setters::LowAirTurn` | `[[state_setters]] kind = "low_air_turn"` |
| start `low_boost_live`: both cars 0-20 boost racing for a loose ground ball | `team_setters::LowBoostLive` | `kind = "low_boost_live"` |
| second mid-eval opponent label | `experiments/v2_launch.sh` | `OPP2_NAME` (default `V2b`) |

**V2c (EXPERIMENTS.md "V2c launch").** `experiments/v2c.toml` + `train_v2c.toml`, from V2b final, via `v2_launch.sh`
(`START_CK`, `V2B` = extra mid-eval opponent, `V2B_GAMES`). New pieces:

| piece | where |
|---|---|
| role terms on, none fading: `double_commit` (save exemption `[team.double_commit_term] save_exempt`, `team::save_emergency`), `teammate_spacing`, `support_role`, `speed_to_ball` (first man), `last_man_goalside`; `touch_mode = "eta"` | `rewards/team_rewards.rs`, `team.rs` |
| demos: `[demo] last_man_own_half_scale` (last man in own half), `teammate_demo_negative` (teammate demo / bump pays negative) | `rewards/demo.rs` |
| start states `angled_slow_start`, `recovery`, `demo_chase` | `team_setters.rs`, `setters.rs` |
| wavedash metric window 0.25 s (`WAVEDASH_MAX_DODGE_TO_LAND_S`, metric detector only; reward default 0.5) | `rewards/chain_dash.rs` |
| `indococo-train sim-parity`: supersonic demo through Arena and `GpuBatch`, prints `SIM_PARITY OK/FAIL` (run after every CUDA rebuild, from the repo dir for `collision_meshes`, with `$CUDA/lib64` on `LD_LIBRARY_PATH`) | `sim_parity.rs` |

## Train

```sh
# 1. Warm start: import the Python policy (read-only) as checkpoint 1.
#    Prints PROBE_LOGITS, which match PyTorch's output on the same input.
#    1v1.pt lives on master (rlbot_submission/ is not on this branch):
git show master:rlbot_submission/policies/1v1.pt > 1v1.pt
indococo-train import 1v1.pt runs/e8b2/checkpoints
# 2. Train. Set paths in a copy of config/train.toml; resumes from the latest checkpoint.
TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 indococo-train train runs/e8b2/train.toml
# 3. Export the policy to safetensors for the Python eval tools (overwrites <out>).
indococo-train export runs/e8b2/checkpoints/<n> policy.safetensors
```

After an `import`, the critic is untrained. Set `critic_warmup_steps` (e.g. 30M)
to train only the critic first: the policy learning rate is 0 until the
checkpoint reaches that step count, then normal PPO continues in the same
process. A resumed run skips the finished part of the warm-up.

### Training-only critic inputs (TM12 extras, KWI-34 centralized critic)

The actor is always one shared decentralized policy on the 270-wide ego obs; the exported
`.bpk` and the RLBot pack never see critic inputs. The critic is a separate MLP with a per-car
value V_i (no team value). `[critic] extra_inputs` (train toml) appends training-only columns to
the critic's input, default empty = 270-wide critic, bit-identical rollouts:

| name | width | content (per car) |
|---|---|---|
| `role_onehot` | 3 | own hysteretic RoleTracker role (TM12) |
| `eta_rank` | 1 | own ETA rank among living teammates / 2 (TM12) |
| `mate_roles` | 6 | two teammates' role one-hots, car-index order (TM12) |
| `global_cars` | 172 | KWI-34 MAPPO-style centralized block: 6 slots x 28 (self; teammates in role order First/Second/Last/demoed; opponents by ETA, living first; zero padding), each pos/vel/ang_vel/forward/up mirrored for orange, boost, present, demoed, ego-frame relative pos/vel, role one-hot, ETA/6 s; plus kickoff-pending, self-is-taker, teammates/2, opponents/3 |

Rows come from `src/critic_extras.rs` through the fork's `CriticExtraProvider` and are stored,
used for GAE values and the truncation bootstrap, and concatenated after the (empty) shared
head. Warm start: `CRITIC_EXTRA_INPUTS=global_cars indococo-train widen-critic-extras <src> <dst>`
zero-inits the new first-layer columns and checks V is identical at step 0. Prefer `src` ≠ `dst`.
In-place (`src` == `dst`) used to `fs::copy` actor.bpk onto itself and truncate it to 0 bytes
(KWI-34 arm B, 2026-11-29); `copy_file_unless_same` now skips that copy. The running `e66c7fd`
binary does not include the guard. `kwi34_ab.sh` restores and asserts actor.bpk after widen.

### Collection overlap and league device

`async_collect` is **on by default** (KWI-31 A/B passed, see EXPERIMENTS.md "KWI-31"). Turn it off
with `async_collect = false` in the toml or `INDOCOCO_ASYNC_COLLECT=0` in the environment (the
env var wins; `1` forces it on). The trainer prints `async_collect=<bool>` at start. TM14 and
earlier runs launched with the key unset ran sequentially; a resumed or new run with the key unset
now overlaps. `league_bots_device` still defaults to the historical path.
Do not set `policy_bf16` or `critic_bf16`. bf16 raised KL and lowered strength in the KWI-30 learning A/B.

```toml
async_collect = false         # opt out of the overlap
league_bots_device = "cuda"   # or "cpu"; omit or "default" for the historical path
```

**Data pipeline.** One iteration is collect then update. With the overlap, the collectors gather
rollout N+1 while PPO trains on rollout N, so the sequence is: collect 1 (alone), then
{collect N+1 || update N}, then update N+1 once collection N+1 is joined.
The collectors use the weights from before that update, a one-iteration
policy lag (rollout N+1 was acted by the policy that N was collected with). PPO's importance ratio keeps using the log-probs stored at collection
time (the behaviour policy). It does not recompute them from the updated
net. The opponent for N+1 is chosen from the league as it stands before this
update's snapshot, and that choice is cloned before `on_iteration` runs.
Checkpoints still save the post-update weights, after the in-flight
collection has been joined. The first rollout of a run is collected with no
overlap. `transfer_learn` stays sequential.

`league_bots_device` applies to Galactus and Megabyte only. Ripple keeps
`RIPPLE_DEVICE`. The historical path (`default`, or the key omitted) already
runs both on CUDA: Galactus on the learner device, Megabyte on `Cuda(0)`,
one batched forward per collection pool per decision, on the calling
thread's stream. `"cuda"` is that same placement plus a separate CUDA stream
and TF32 off for the duration of their forward, so the matmul stays closer
to fp32 and can overlap the policy kernels. `"cpu"` forces both onto the
CPU. TF32 is process-wide, so a league or Ripple forward that turns it off
can change kernels the PPO update launches in that window when collection
and the update run at the same time.

Build on the training box from `indococo_ppo_bot`. Run from
`/home/ubuntu/indonesian_coconut` so the collision meshes resolve. The bench
reads the launcher's filled toml (the template under `experiments/` still
has `@` placeholders and will not parse). It copies the newest checkpoint
in that toml into a temp directory and writes only there. It does not
replace `exp_ST22/indococo-train` or write the live checkpoint folder. It
does use the GPU, so idle the trainer first; a bench beside the live process
contends for the L4 and the timings will not match a quiet box.

```sh
cd /home/ubuntu/ippo_runs/code_fr9/indococo_ppo_bot   # crate checkout on the box
cargo build --release --features torch,ripple
cd /home/ubuntu/indonesian_coconut
/home/ubuntu/ippo_runs/code_fr9/indococo_ppo_bot/target/release/indococo-train \
  speed-bench /home/ubuntu/ippo_runs/exp_ST22/train_st.toml 3
```

If the crate on the box is this commit checked out somewhere else, build
there and point the binary at the same filled toml. `3` is the iteration
count. Each iteration prints
`SPEED collect_s=... update_s=... overlap_s=... wall_s=... steps=... sps=...`.
`overlap_s` is how much of this rollout's collection ran during the previous
update (`max(0, collect + update - parallel_wall)`). Iteration 1 is 0.
`wall_s = collect_s + update_s - overlap_s`. Variants, in order: flags off,
`async_collect` only, `league_bots_device = "cuda"` only, `"cpu"` only, both
with cuda, both with cpu. This tree does not record those timings. See
`EXPERIMENTS.md`. The bench keeps the toml's `policy_bf16` / `critic_bf16`
(ST22's critic is bf16; the policy is fp32). The new paths do not turn bf16 on.

### Experiment config

Everything below is optional in `train.toml`; leaving it out keeps the
behavior of earlier runs (constant LR, 15% of iterations against past
versions, the kickoff/random reset mix).

```toml
[lr_schedule]          # constant | linear | cosine; steps are cumulative
kind = "cosine"
hold_steps = 300_000_000
decay_steps = 300_000_000
min_scale = 0.1        # floor, x policy_lr and critic_lr

[opponents]            # chance per iteration of playing a frozen opponent
chance = 0.3
past_versions_weight = 1.0   # saved policy versions (needs self_play_old_versions)
[[opponents.fixed]]          # checkpoint dirs with actor.bpk; never rotate out
name = "1v1.pt"
checkpoint = "opponents/1v1" # indococo-train import 1v1.pt opponents/x, then use x/1
weight = 1.0

[[state_setters]]      # weighted reset mix (src/setters.rs)
kind = "kickoff"
weight = 0.4
[[state_setters]]
kind = "random"        # ball_speed / car_speed / cars_on_ground flags
weight = 0.2
ball_speed = true
car_speed = true
[[state_setters]]
kind = "air_near_ball" # car under the ball, wheels toward it, flip used
weight = 0.2
ball_height = [600.0, 1600.0]
[[state_setters]]
kind = "air_reset"     # car 400-800 uu from the ball, velocity and wheels off: a reset needs steering
weight = 0.1
[[state_setters]]
kind = "replay"        # FR7: a recorded real-play state (path = snapshot file from `indococo-train snapshots`), mirrored half the time, small noise
...
kind = "reset_curriculum" # adaptive: ball almost on the wheels -> air_reset difficulty (src/curriculum.rs)
weight = 0.1
[[state_setters]]
kind = "wall_air_dribble"
weight = 0.1
```

Reward files compose with `extends`: an experiment file names a base file and
lists only what it changes. Tables merge key by key:

```toml
extends = "e8b2_1v1.toml"
[weights]
flip_reset = 120.0
[zero_sum]
demo = 1.0
[flip_reset]
min_wheels_cos = 0.7
```

Air dribble reworks (AUD, `experiments/aud.toml`) are config-gated; their
defaults reproduce E8B2, so ADB and earlier arms are unchanged:

```toml
[airdribble_seq]
goal_bonus_floor = 0.1   # touch + chain bonus x max(floor, goalward ball speed); 0 = off
chain_decay = 0.8        # payout x decay^(touch - 1) within a chain; 1 = off
max_chain_touches = 6    # later touches pay 0; 0 = no cap
goalward_carry = true    # carry = ball progress toward goal, not any travel
[airdribble]
goal_progress_floor = 0.0   # E8B2 0.15
push_floor = 0.0            # E8B2 0.35
require_touch_s = 0.5       # pay only this soon after the carrier's touch; 0 = off
[aerial_distance]
goalward_ball_only = true   # drop car distance, pay ball progress toward goal
```

A new reward term is one module under `src/rewards/`, a weight field in
`RewardWeights`, and one line in `RewardConfig::build`. A new reset setup is a
`SetterKind` variant. The opponent pool trains only against our own policies:
the Python pool bots run in `tools/pool_eval`, not in the Rust collector.

`metrics.jsonl` gets `Events/Has Flip Ratio` (share of car-steps with the
flip available) and `Events/Flip Resets per min`, `Events/Bumps per min`,
`Events/Demos per min`, `Events/Goals per min` and `Events/Aerial Goals per min`
(the scorer touched the ball airborne within 1 s before the goal) (per car per
minute of game time), `Player/In Air Ratio` and `Player/Ball Touch Ratio`, the flip reset rate
per starting setter (`Events/Flip Resets per min @<kind>`), each setter's
share of episodes (`Setters/<kind> share`), and per reward term the signed
mean (`Reward/`), mean absolute value (`RewardAbs/`) and non-zero share
(`RewardNonzero/`) per car-step. With `reset_curriculum` in the mix it also
logs `Curriculum/level` (the shared level), `Curriculum/success` and
`Curriculum/success @L<n>` per decided episode, and `Curriculum/episode level`.

### Reset curriculum

`reset_curriculum` (`src/curriculum.rs`) starts one car in the air under an
elevated ball with its jump and flip used. Each parameter blends by `t = (level / top)^1.5`
from the easy end (level 0: 40-80 uu wheel gap, wheels within 10 degrees,
closing at 60-120 uu/s while spinning at 1.5-2.5 rad/s, so the wheels only meet
the ball if the agent cancels the spin) to the hard end (top level: 500-800
uu gap, wheels up to 90 degrees off, 200-700 uu/s velocity mismatch, balls
up to 1500 uu and 600 uu/s). An episode succeeds when the flier gets an
*earned* flip reset: after 0.33 s of control and within 3 s. The level is
process-wide; after 200 attempts at the current level a success rate above
60% moves up a level and below 25% moves down. 20% of episodes replay an
easier level. `fixed_level` pins it (tests, evals; FR6 trains on several fixed-level setters at once, which never move the shared level). `tests/reset_curriculum_sim.rs`
checks every level's states in RocketSim and that doing nothing or random
input almost never earns a reset, while a scripted wheel-alignment
controller does at level 0.

### Flip reset detection

RocketSim gives the jump and flip back when three or more wheels touch
anything, the ball included, and reports that as `is_on_ground`. A flip
reset is therefore: a jump/flip flag re-armed (`has_jumped`, `has_flipped` or
`has_double_jumped` turning off) while the wheels are on the ball, nothing
else, with the car above 150 uu and the ball center above 250 uu (landing
on a rolling ball also re-arms the jump but is not a flip reset).
`src/resets.rs` checks this every physics tick through
`SharedInfoProvider::on_tick` and hands the result to the events and rewards
(`CarView::tick_flip_reset`); a step-level version of the same rule covers
states without tick data. Until Oct 2026 the counters and the flip reset
rewards required `!on_ground()` on a touch step and so missed nearly every
reset (`Events/Flip Resets (old detector) per min` still logs that count).

`indococo-train rates <setters.toml> <ckpt> <opponent ckpt|self> <steps>
[threads]` plays greedy policies (3% random actions, so kickoff games do not
repeat) over a setter mix (e.g.
`experiments/rates_mix.toml`) with the candidate on blue and prints one JSON
line: resets per minute (new and old detector), uses per minute, and the
share of episodes, and of setter episodes where the candidate starts in the
air, with a reset (`flier_early_reset_share`: within 3 s;
`flier_earned_reset_share`: after 0.33 s of control and within 3 s). Run it from the repository root.

### Team mode (2v2, TV2, legacy 126-wide obs)
Set `INDOCOCO_TEAM_SIZE=2` (or 3) for the whole process: `create_env` adds
Blue, Orange, Blue, Orange (cars 0/1 stay one blue and one orange for the
1v1-shaped setters), the observation grows by 20 floats per extra car
(allies first, then opponents, as `DefaultObs`) and `new_model` takes
`obs_size()` inputs. The flip reset tracker, rewards and per-team opponent
self-play are per car and need no change. The `replay` setter and `rates`
are still 1v1-only (TV2 does not use them). Warm start: export a 1v1 actor,
`tools/team/widen_1v1.py` widens its input layer (ally and extra opponent
columns start at 0, so the step-0 policy is the 1v1 policy), then
`INDOCOCO_TEAM_SIZE=2 indococo-train import <pt> <dir>`.
`indococo-train h2h <ckptA> <ckptB> <games> [threads]` plays kickoff games in
the process's team mode (A blue in even envs, orange in odd; goal or 300 s,
3% random actions) and prints wins, losses, draws, `win_rate_decisive` and
flip resets / goalward uses per side. Data flow of a TV2 run
(`experiments/tv2_launch.sh`): FR7 3491.6M actor.safetensors ->
widen -> import -> `tv2_init/seed` -> 50M-step PPO chunks (self-play with
past versions, no fixed 1v1 opponents, no BC refresh) -> per chunk 200-game
h2h vs the seed and vs the previous chunk (`logs/mid.jsonl`) -> 1000-game
final h2h vs the seed (`tv2_final/h2h_seed.json`).

### Team mode (TM1: 1v1 / 2v2 / 3v3, one shared policy, team-ext obs)
`INDOCOCO_OBS_TEAM=1` (with `INDOCOCO_OBS_EXT=1`) switches to the 235-wide
team-ext observation. The width is the same for every team size: the 1v1
head and FR8 ext, own team extras (closest-to-ball, rank, kickoff taker,
mates), then five padded 29-float slots (2 allies, 3 opponents, sorted by
distance to the ball, rel pos/vel in our car frame, present / demoed / rank).
One process trains a mix of team sizes (`[team] mode_mix` share of
experience in the train toml), so it needs no `INDOCOCO_TEAM_SIZE`; evals use
`INDOCOCO_TEAM_SIZE=1..3`. Warm start: `indococo-train widen-team <1v1_ckpt>
<dst>` (actor + critic, new columns zero, prints `WIDEN_TEAM` diffs per
mode). League 1v1 checkpoints load widened automatically. Team rewards and
gates live in the reward toml (`experiments/tm1.toml`, `[team]`: spirit
schedule, individual terms, closest / last-back / no-double-commit gates;
terms `pass`, `double_tap`, `air_double_touch`, `concede_dist`,
`double_commit`). `Team/*` metrics (also `@2v2` / `@3v3`) and the `"team"`
block of `h2h` report passes, double taps, kickoff duplicates, double
commits and last man back. Chain: `experiments/team_launch.sh` (own
`TEAM_QUEUE`, `team_best`, `TEAM_PROMOTE.json` recommendation only; see
EXPERIMENTS.md "TM1"). RLBot: a 235-wide policy turns team obs on by itself.

### TM14: goal / concede only (GCO)
`experiments/tm14.toml` ramps every non-goal weighted term to 0 with
`[team.term_ramp]` (TM13 end scale → 0 over the first 500M steps after
`spirit_origin`), leaving `goal` (±1 to every car of the scoring / conceding
team, weight 1200) as the only reward. Terms stay built at scale 0 so the
`[team]` lists still validate. Data flow is unchanged: setters (kickoff,
random, team_play, lever-4 pre-goal team replay banks, optional
`human_replay` banks, drills) → rollouts →
`CombinedReward` → return standardization (cumulative Welford in
`stats.toml`) → GAE → standardized advantages → PPO. `tm_TM14.env` runs
through `team_launch_tm13.sh` (`RUN=TM14 VARIANT=TM14`), started by
`wait_tm13_launch_tm14.sh` after TM13's launcher exits. `tm12_eval.py alarm`
has env-gated TM14 rules (dc2, pair800_3, nexto3_min, and training-window
means of `Throughput/overall`, `Loss/entropy` and `Events/Goals per min`
between two mids). See EXPERIMENTS.md "TM14".

### TM14b: GCO + `chain_dash` (in-place TM14 resume)
`experiments/tm14b.toml` = `tm14.toml` plus one live shaping term,
`chain_dash` (`src/rewards/chain_dash.rs`, weight 40 vs goal 1200, individual, no ramp).
`ChainDashTracker` sees a dodge (`has_flipped` turns on, or `flip_time`
drops, which also catches a dodge that lands inside one 8-tick step), takes
the step-before horizontal speed as the start, and on a world-surface landing
within 0.5 s pays `min(1, max(0, |v_xy| - start) / 2300) x min(3, 1 + 0.5 x
chain)` (chain = landings each within 0.5 s of the last), only if forward
speed or speed toward the ball is positive. The same tracker runs in
`EventTracker` for `Events/Wavedashes per min`, `Events/Chain dashes per min`
and `Events/Chain length`, whatever the weight. Data flow is TM14's with
`chain_dash` added inside `CombinedReward` (outside the team-spirit mix).
`tm_TM14b.env` (`REWARD_TMPL=tm14b.toml`, `ASYNC=1`) runs through the same
`team_launch_tm13.sh` with `RUN=TM14 VARIANT=TM14b` and
`B_RUN=exp_TM14/indococo-train-tm14b/indococo-train` (new optional launcher
knob: resume an existing run on a new binary path; unset = the run's own
copy), so `exp_TM14`, END and `tm14_final/DONE` are unchanged.
`experiments/tm14b_cutover.sh` did the cut-over. See EXPERIMENTS.md "TM14b".

### FR7c pipeline (reset ramp, farming alarm, 48% guard)
`experiments/fr7c_launch.sh` (started by the FR7b auto-chain: fr7_launch.sh
hands any RUN=FR7c.. over to it) seeds from the best 1000-game h2h vs FR4
(FR7 3491.6M or FR7b final), then per 50M chunk: render `fr7c.toml` into
`fr7c_live.toml` with the current reset scales (`ramp.env`: drills x3.0 ->
x1.0 once a chunk (from 100M on) shows >= 2 normal-play uses or >= 5 resets, or after 300M steps -> x0.5
after 600M; normal play x2.0), PPO (`train_fr7c.toml`), BC refresh with the
KL anchor to FR4-final, 150k-step rates + 200-game h2h vs FR4, then the
farming alarm (flip_reset_use paying on > 0.1% of car-steps: `FARM_ALARM`,
drills x0.5, normal x1.0) and the 48% guard (two chunks < 45%: roll back to
the best >= 48% chunk under a new timestamp dir name, halve the drill
scale). `mid.jsonl` also logs `reset_pay_share`, `drill`, `normal`.

### Observation layout

| Slice (1v1) | Size | Content | Scale |
|---|---|---|---|
| 0..9 | 9 | ball position, velocity, angular velocity | pos / (4096, 6000, 2044), vel / 2300, ang vel / 5.5 |
| 9..43 | 34 | boost pad timers (rlgym `BOOST_LOCATIONS` order, reversed for orange) | / 10 |
| 43..52 | 9 | own flags: holding jump, handbrake, has_jumped, is_jumping, has_flipped, is_flipping, has_double_jumped, can_flip, air_time_since_jump (clamped 1.25 s) | raw |
| 52..72 | 20 | own car: position, forward, up, velocity, angular velocity, boost, demo timer, on_ground, boosting, supersonic | as ball, boost / 100 |
| 72..92 | 20 | opponent car (team mode: allies then opponents, 20 each) | as own car |
| 92..100 | 8 | **FR8 only:** previous action = the held controls (throttle, steer, pitch, yaw, roll, jump, boost, handbrake) | raw (-1..1, 0/1) |
| 100..103 | 3 | **FR8 only:** ball position minus own car position in the car frame (forward, forward x up, up) | / 4096 |
| 103..106 | 3 | **FR8 only:** ball velocity minus own car velocity in the car frame | / 2300 |

Orange sees the field mirrored in x and y. The FR8 block comes after every car
block (2v2: 132 -> 146). It is on when `INDOCOCO_OBS_EXT=1` (trainer, evals);
the RLBot bot picks it from the input width of `weights/actor.bpk`
(106 = extended, 92 = base). The car-frame terms are computed from the base
obs (`obs::ext_features`), so Rust, the Python pool eval
(`tools/pool_eval/poolkit/obs_ext.py`) and `tools/bc/bc_pretrain.py` share one
formula. The previous action is `CarState::controls`: in RocketSim the
controls of the last action; in RLBot rlbot-rocketsim fills it from the
packet's `last_input`, which is the bot's own held controls. Both are zero at
the start of a training episode; in RLBot the first decision of a kickoff
still sees the controls held before the goal (a small known difference).
Pre-FR8 nets (fixed opponents, the FR4 KL teacher, pool bots) keep the base
obs: the trainer loads them with zero weights for the new inputs (identical
outputs), and poolkit picks the obs from each net's input width.

`indococo-train widen <src_ck> <dst_ck>` (with `INDOCOCO_OBS_EXT=1`) widens a
base checkpoint's actor and critic and prints the max |logit| / |value|
differences on real env obs (FR7 3491.6M: 0.0 / 0.0). Parity:
`cargo test --test obs_ext` (prev action = the taken action's controls,
car-frame terms vs a direct RocketSim computation, base obs unchanged, the
RLBot view of the state gives the same obs) and
`tools/bpk_to_pt/obs_ext_parity.py` on an `INDOCOCO_OBS_EXT=1 indococo-train record`
file (Python vs Rust extension floats).

### FR8 pipeline
`experiments/fr8_launch.sh` = the FR7c pipeline above with the extended obs,
binary `code_fr8/bin/indococo-train-fr8`, start `fr8_init/1793565816` (FR7 3491.6M
widened), finals 1000-game h2h vs FR4-final and vs FR7 3491.6M, pool400,
pool_botpack5, rates. `experiments/fr8_handoff.sh` waits for FR7e's finals and
launches it (fallback: an FR7c-config FR7f). Status: `experiments/fr8_status.sh`.

### FR9 pipeline
`experiments/fr9_launch.sh` = the FR8 pipeline with `fr9.toml` (use_weight
1.0, `dodge_aim` 0.1, normal play x4, reset_replay x3, drills x0.5 flat) and
`train_fr9.toml` (16% `reset_replay`), binary `code_fr9/bin/indococo-train-fr9`,
start FR8-final 4491.6M, follow-ups FR9b.. (stop: `FR9_NO_FOLLOWUP`).
`experiments/fr9_handoff.sh` waits for FR8c's finals (with `FR8_NO_FOLLOWUP`
set) and launches FR9 (fallback: FR8d). Status: `RUN=FR9 bash fr8_status.sh`.
Reset-able replay states: `indococo-train snapshots` then
`tools/snap/filter_reset_spots.py raw.f32 near.f32` (car airborne, ball above
within 450 uu, wheels toward it cos > 0.4) -> `~/ippo_runs/fr9_snap/near.f32`,
used by the `reset_replay` setter (same code as `replay`, own label
`reset_replay`, so rates and mid.jsonl never count it as normal play).

### ST pipeline (strength only, no flip resets)
`experiments/st_launch.sh` (RUN, VARIANT=ST1|ST2|ST3 from `st_<V>.env`): rewards `st.toml` (= aud.toml),
100% normal-play setters, league of past bests (`train_st.toml`), no BC/KL refresh. Per 100M chunk (`CHUNK` default since 2026-11-10; earlier ST runs used 50M): 200 g vs
the current best and FR4, plus 200 g vs Galactus (`experiments/pool_galactus.toml`, field `galactus_200`, ~45 s)
-> `exp_<run>/logs/mid.jsonl`. Finals on the best chunk: 1000 g vs best + FR4, pool400, bp5, 1000 g vs Galactus
(`galactus1000.jsonl`, seed 424242; blocks promotion only if > 4 pts below the best's), `st_promote.py` -> `<run>_final/PROMOTE.json`. Then the next `RUN VARIANT` line of `~/ippo_runs/ST_QUEUE`
(empty -> repeat as `<RUN>r`). Status: `bash ~/ippo_runs/st_status.sh`. Stop chain: `touch ~/ippo_runs/ST_NO_FOLLOWUP`.
ST3 started before the Galactus evals, so `experiments/galactus_sidecar.sh` adds them for it
(`exp_ST3/logs/mid_galactus.jsonl`, `st3_final/galactus1000.jsonl`, `st2_final/galactus1000.jsonl` baseline).

### Galactus as a league opponent (Rust port)
`src/galactus.rs` ports Galactus (SoldierDoge/GalactusV2, GigaLearn, 201.35B steps; upstream has no license
file, so its weights stay out of this repo, private training use only) to the trainer:
`GalactusOBS(3)` (258 floats: ball, previous controls, 34 pad values, nearest active big pad, self, 2 + 3
zero-padded player slots shuffled per step, 5 ball-prediction samples at +30/60/120/180/240 ticks from a
ball-only RocketSim arena), GigaLearn `DefaultAction` (90 actions + ground/air/jump/boost masks, greedy
masked argmax) and the network (2x1024 shared + 4x1024 policy, Linear -> LayerNorm -> LeakyReLU 0.01).
It implements the framework's `ExternalPolicy` (indococo-ppo `rlgymppo/src/agent/external.rs`), so the
collector builds its obs per game on the rayon workers, runs one batched inference on the training GPU per
decision, and holds Galactus's previous controls for 7 ticks before applying the new action on the 8th
(tick skip 8, action delay 7, as in GigaLearn). Config: `[[opponents.external]]` with `kind = "galactus"`,
`path` = a dir with `galactus_weights.{json,bin}` from `tools/galactus/export_weights.py`
(box: `~/eval_bots/galactus/rust`), `weight`. `st_launch.sh` appends that block when the variant's env sets
`GAL_WEIGHT` (ST4: 2.5). Parity: `indococo-train galactus-h2h <ckpt> <galactus_dir> <games> [threads]
[dump.jsonl]` plays a checkpoint against the port and dumps states, then `tools/galactus/parity.py dump.jsonl`
re-runs the Python eval adapter on them (see EXPERIMENTS.md "Galactus in the league").

### Ripple v1.1 as a league opponent
`src/ripple.rs` ports Ripple v1.1 (Rolv-Arild/Ripple-RLBot @ 7ca4273a, CC BY-NC-SA 4.0) as another
`ExternalPolicy`. Weights stay outside the repo and load from `RIPPLE_DIR` (default
`/home/ubuntu/eval_bots/ripple/bots/v1.1`). ST20, after ST19r, is the first training run that plays it.
On the EC2 launcher the share is the ripple entry's weight in `train_st20.toml`: `1.286`, about 5% of
iterations, with Galactus at 20% and Megabyte at 7.8%. `st_ST20.env` exports `RIPPLE_DEVICE=cuda` and
does not set `RIPPLE_WEIGHT`. With that variable unset, `st_launch.sh` does not run per-chunk Ripple
evals. The trainer binary md5 is `3c6dbe7c`.

`RIPPLE_WEIGHT` is an optional override, read when the trainer loads. A positive value replaces the
toml ripple weight, or adds the opponent when the toml has none. `0` removes it. Unset leaves the toml
weight. `RIPPLE_DEVICE=cuda` runs the LibTorch policy and base nets (binary built with
`--features torch,ripple`, and `torch,cuda` on the training box) and errors if CUDA or the safetensors
are missing. `RIPPLE_DEVICE=cpu` keeps the ONNX sessions. Unset prefers CUDA when the device and
`ripple-v1.1.safetensors` / `ripple-v1.1-bcm.safetensors` are present.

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

A 10% share was estimated at +15% to +28%, over the 15% slowdown budget, so the toml weight targets
about 5% (pre-run estimate +7.6% to +13.8%). The rip33 pools=2 smoke (`e429d1a`) measured a Ripple
iteration at about 2.1× a normal one. Early ST20 production does not: Ripple was the opponent in
17/346 iterations (4.9%), the median Ripple iteration took about 5.5 s (the same as other iterations),
and throughput is 51.2k steps/s against 54.5k for ST19r (about −6%).

ST20 finished and was not promoted. The user declined on Nov 9. Selected checkpoint
`exp_ST20/checkpoints/1794253717` at 16880.9M (`st20_final`). Finals vs ST19r: h2h 54.4,
FR4 73.6 (ST19r 71.6), pool 91.88 (92.62), bp5 67.0 (67.38), Galactus 33.0 (34.2),
Megabyte 78.8 (report-only), gen-panel min 0.33 / mean 0.7954 (ST19r 0.342 / 0.800).
No bpk was exported. ST19r (`checkpoints_to_test/st19r_15919M.bpk`) was BEST until ST20r.

ST20r was BEST until ST21. User-approved manual promote 2026-11-10 00:16 ET. Checkpoint
`exp_ST20r/checkpoints/1794276990` at 17642.6M, continued from ST20 16880.9M, same ST20
recipe (Ripple 5%, Galactus 20%, Megabyte 7.8%). Shipped as
`checkpoints_to_test/st20r_17643M.bpk` (commit `7504b5a`). Finals: h2h 58.4% vs ST20
(the auto-gate baseline), FR4 75.8, pool400 92.42, bp5 69.74, Galactus 34.2, Megabyte
79.2 (report-only), gen-panel min 0.342 / mean 0.8107. A separate 500-game h2h vs ST19r
is 282-218 (56.4%). Gates vs ST19r all pass: h2h 56.4 ≥ 52, FR4 75.8 ≥ 70.6, pool 92.42
≥ 91.62, bp5 69.74 ≥ 66.38, Galactus 34.2 ≥ 30.2. Previous best ST19r: FR4 71.6, pool
92.62, bp5 67.38, Galactus 34.2, Megabyte 81.0, gen-panel mean 0.800.

ST21 was BEST until ST23. User-approved manual promote 2026-11-10 08:57 ET. Keep-best
checkpoint `exp_ST21/checkpoints/1794296692` at 18053.6M, continued from ST20r 17642.6M
(training ended at 18642.8M). Recipe unchanged from `cd89eae`: Galactus 25% / Ripple 5%
(toml weight 1.286) / Megabyte 7.8% (`MEGA_WEIGHT=2.0`), gal4 setters, OPPCH 0.60, binary
`/opt/dlami/nvme/ippo_bins/indococo-train-rip-e429d1a`. `experiments/st_ST21.env` exports
`RIPPLE_DEVICE=cuda` and does not set `RIPPLE_WEIGHT`. Shipped as
`checkpoints_to_test/st21_18054M.bpk`. Finals vs ST20r: h2h 52.8% (264-236), FR4 75.4
(ST20r 75.8), pool400 92.75, bp5 68.17, Galactus 35.6, Megabyte 81.6 (report-only),
gen-panel min 0.356 / mean 0.8034. Auto gate failed only on bp5 68.17 vs 69.74 (about
1.6 short of the −1.0 tolerance). Other gates pass: h2h 52.8 ≥ 52, FR4 75.4 ≥ 74.8,
pool 92.75 ≥ 91.42, Galactus 35.6 ≥ 30.2. Previous best ST20r: FR4 75.8, pool 92.42,
bp5 69.74, Galactus 34.2, Megabyte 79.2, gen-panel mean 0.8107.

ST22 finished and was not promoted. Selected checkpoint `exp_ST22/checkpoints/1794327975`
at 18564.8M (`st22_final`). Recipe: ST21 plus `air_dribble_wall_challenge` at 10% of
starts (`experiments/st_ST22.env`, `experiments/train_st22.toml`), binary
`/opt/dlami/nvme/ippo_bins/indococo-train-rip-9d4b2a6`. After a re-score vs st21_final:
h2h 50.6% vs ST21, FR4 76.0 (ST21 75.4), pool400 92.58 (92.75), bp5 68.75 (68.17),
Galactus 35.8 (35.6), Megabyte 84.8 (report-only). promote stayed false (h2h 50.6% < 52%;
the other gates would pass vs ST21). No bpk was exported. ST21 remained BEST until ST23.

ST23 was BEST until ST25 (auto promote, user confirmed 2026-11-10 11:30 PM ET). Keep-best
checkpoint `exp_ST23/checkpoints/1794367057` at 19015.7M, continued from ST21 18053.6M
(training ended at 19053.8M). Restarted 4:10 PM ET Nov 10 from ST21, not from ST22:
ST21 + OPPCH 0.70 + 1 PPO epoch, ST21 setter mix, no `air_dribble_wall_challenge`,
binary `9d4b2a6` (`experiments/st_ST23.env`, `experiments/train_st23.toml`). Realized
shares: Galactus 29.2%, Ripple 5.8%, Megabyte 9.1%, other league 25.9%, self-play 30%.
The OPPCH bump and the 1-epoch switch are confounded; the wall-challenge setter was
also dropped, so the gain cannot be credited to one change alone. Shipped as
`checkpoints_to_test/st23_19016M.bpk`. Finals vs ST21: h2h 56.0% (280-220), FR4 79.6
(ST21 75.4), pool400 93.21, bp5 68.67, Galactus 35.4, Megabyte 83.2 (report-only),
gen-panel min 0.354 / mean 0.8087. All auto gates passed: h2h 56.0 ≥ 52, FR4 79.6 ≥
74.4, pool 93.21 ≥ 91.75, bp5 68.67 ≥ 67.17, Galactus 35.4 ≥ 31.6 (and above the 0.27
floor). Previous best ST21: FR4 75.4, pool 92.75, bp5 68.17, Galactus 35.6, Megabyte
81.6, gen-panel mean 0.8034.

ST24 (`experiments/st_ST24.env`, `experiments/train_st24.toml`) = restarted ST23 plus
`ST20r_final` in the league at weight 2.0, aimed at bp5 / Dice recovery. Not promoted
(finals 2026-11-11 5:36 AM ET, selected 19727.3M). Vs ST23: h2h 53.6%, FR4 77.0 (79.6;
gate fails), pool400 93.0 (93.21), bp5 67.0 (68.67; gate fails), Galactus 37.0 (35.4),
Megabyte 83.2, gen-panel min 0.37 / mean 0.801. Dice fell to 57.75 (ST23 65.25), so
ST20r did not do its job.

**Current references** (ALWAYS ask before changing BEST or team_best):

| | checkpoint | steps | notes |
|---|---|---|---|
| **1v1 BEST** | `exp_ST25/checkpoints/1794413355` | 20727.5M | manual promote, user-approved 2026-11-11 12:16 PM ET (America/New_York). `checkpoints_to_test/st25_20728M.bpk`. |
| **team_best** | `exp_TM13/checkpoints/1795863914` | 62386.1M | TM13 official-finals checkpoint, user-approved 2026-11-28 12:28 PM ET (America/New_York). `checkpoints_to_test/tm13_62386M.bpk`. Previous team_best (TM10 final) remains on disk and is still TM14's BT pin. |
| **TM10 final (previous team_best)** | `exp_TM10/checkpoints/1795503212` | 57957.2M | user-approved 2026-11-24 9:18 AM ET; superseded 2026-11-28. `checkpoints_to_test/tm10_57957M.bpk`. BT pin for TM12, TM13, and the running TM14 (h2h stays vs TM10). |
| **TM12 final (not promoted)** | `exp_TM12/checkpoints/1795745739` | 62957.3M | official finals 2026-11-26 9:57 PM ET; gate failed (h2h mean 0.5159 < 0.52). `checkpoints_to_test/tm12_62957M.bpk`. |
| **TM13 last ckpt (not promoted)** | `exp_TM13/checkpoints/1795877497` | 62957.3M | end-of-run mid 2026-11-28: Galactus 0.17/0.145, h2h vs TM10 0.54/0.553, Nexto 0.705/0.62, score 0.4782. `checkpoints_to_test/tm13_62957M.bpk`. Distinct from team_best above. |
| **V2b final (not promoted)** | `exp_V2/checkpoints/1796211465` | 67386.2M | finished 2026-12-02 6:39 AM ET at the 5B cap (dash macro, wheel obs, chain_dash 40, vel_ball_to_goal 6). Last mid vs TM13 (104 g): 1v1 70.2% (73-31), 2v2 68.3% (71-33), 3v3 67.3% (70-34). `checkpoints_to_test/v2b_67386M.bpk`; play in `rlbot_indococo_ppo/`. team_best stays TM13. |
| **TM14 final (not promoted)** | `exp_TM14/checkpoints/1795959693` | 65386.1M | finals 2026-11-29 9:23 AM ET: GCO (TM14b from 63,909.2M: GCO + chain_dash 40, overlap on, c04a547); h2h vs TM10 0.593/0.557, Galactus 0.137/0.098, Nexto 0.688/0.613, gate passed (score 0.4795) but team_best kept at TM13. `checkpoints_to_test/tm14_65386M.bpk`. |

The RLBot pack on this branch (`../rlbot_indococo_ppo/`) ships V2b as `weights/v2b` and, with no flags, loads the newest `.bpk` in `weights/` (a bare file or `weights/<name>/actor.bpk`) for every mode, with dash macro, wheel obs and tick skip 8 on. A 348-wide V2e actor also turns on the V2e obs columns and the in-step link trigger. Just copy a checkpoint into `rlbot_indococo_ppo/weights/` and restart the bot. If an older paste such as `v2e_79470M.bpk` is still in `weights/`, remove or rename it (newest mtime wins). Latest mid-export: `checkpoints_to_test/v2f2_77065M.bpk`.

ST25 is the current best (manual promote, user-approved 2026-11-11 12:16 PM ET).
Selected checkpoint `exp_ST25/checkpoints/1794413355` at 20727.5M, continued from ST24's
19727.3M (`experiments/st_ST25.env`, `experiments/train_st25.toml`). It is ST24's config
with the demo_threat drill retuned to the Galactus demo failure mode (diag_gal: 59% of
goals conceded to Galactus come within 3.5 s of a demo on us): demo_threat 0.05 @
800-1500 uu -> 0.15 @ 1800-3000 uu, normal play x0.875, aerial_defense 0.15. It still has
ST20r@2.0. Shipped as `checkpoints_to_test/st25_20728M.bpk`. Finals vs ST23: h2h 56.2%
(281-219), FR4 78.4 (ST23 79.6), pool400 93.33 (93.21), bp5 69.21 (68.67), Galactus 40.8
(35.4, best so far), Megabyte 84.0 (report-only), gen-panel min 0.408 / mean 0.8132
(0.354 / 0.8087). The auto gate failed only on FR4 (1.2 below ST23; tolerance 1.0).
PROMOTE.json was backed up to `PROMOTE.json.bak_auto_false` and set promote=true with a
manual_override note. Previous best ST23 (`st23_19016M.bpk`).

ST26 (`experiments/st_ST26.env`, `experiments/train_st26.toml`; ST25 without `ST20r_final`)
finished 2026-11-11 6:19 PM ET and was not promoted. Selected checkpoint 21639.5M
(`exp_ST26/checkpoints/1794434780`). Finals: h2h 49.0% vs ST25, FR4 72.2 (ST25 78.4), pool400
93.21 (93.33), bp5 68.33 (69.21; Dice 68.25 vs 61.75), Galactus 34.6 (40.8), Megabyte 82.6.
Re-score vs st25_final in `st26_final/PROMOTE_vs_st25.json`. Dropping ST20r helped Dice and
cost Galactus and FR4; both effects are about 2 SE or less (EXPERIMENTS.md ST26 results).

ST27 (`experiments/st_ST27.env`, `experiments/train_st27.toml`; ST26 + `FR4_final` @ 2.0)
finished 2026-11-12 12:40 AM ET and was not promoted. Selected checkpoint 21749.9M
(`exp_ST27/checkpoints/1794441321`). Finals vs ST25: h2h 48.8%, FR4 73.0 (78.4), pool400
92.17 (93.33), bp5 69.37 (69.21; Dice 63.75), Galactus 38.8 (40.8), Megabyte 85.2 (84.0),
gen-panel min 0.388 / mean 0.809 (0.408 / 0.8132). A heavier FR4 weight did not recover FR4.

ST28 (`experiments/st_ST28.env`, `experiments/train_st28.toml`, `experiments/st28.toml`; ST27's
config with `demo.victim_punishment` 1.0 -> 3.0, restarted from ST25's 20727.5M) finished
2026-11-12 7:32 AM ET and was not promoted. Selected checkpoint 21138.5M
(`exp_ST28/checkpoints/1794472117`). Finals vs ST25: h2h 51.4%, FR4 75.4 (78.4), pool400 93.29
(93.33), bp5 72.04 (69.21), Galactus 40.4 (40.8), Megabyte 83.2 (84.0), gen-panel min 0.404 /
mean 0.827 (0.408 / 0.8132). The penalty raised bp5 and the panel mean but not Galactus: on
diag_gal the post-demo share of Galactus goals rose from 62% to 68%, and demos on us rose from 115
to 127 per 200 g (EXPERIMENTS.md ST28 results).

ST29 (`experiments/st_ST29.env`, `experiments/train_st29.toml`; ST25's recipe with the ST28 reward,
from ST25) finished 2026-11-12 1:48 PM ET and was not promoted: h2h 48.4% vs ST25, FR4 77.0, pool400
93.46, bp5 69.42, Galactus 39.4, Megabyte 84.2. The demo penalty failed on both leagues (ST28, ST29)
and is dropped (EXPERIMENTS.md ST29 results).

ST30 is training since 2026-11-12 1:49 PM ET from ST25 (`experiments/st_ST30.env`, `experiments/train_st30.toml`,
`experiments/train_st30p.toml`). It is BEST's recipe with the `demo_threat` drill (0.15) split into
0.05 `demo_threat` (same entry) + 0.10 `replay` over 2073 real states recorded 0.75-3.0 s before
Galactus demoed ST25/ST28 near our goal (`~/ippo_runs/st30_snap/gal_demo_v2.f32`, 792 distinct
demos, 1/3 from the 2-3 s window; about 85% were followed by a goal within 3.5 s). Revised on
2026-11-12 after the Discord/research/code cross-exam: mix, don't replace (EXPERIMENTS.md ST30). The env applies the start-point rule and picks the base: ST25 (`st.toml`) unless ST29
promotes, then ST29 (`st28.toml`). Validated in `/opt/dlami/nvme/st30_validate` (EXPERIMENTS.md
ST30).

ST31 is queued after ST30 (`experiments/st_ST31.env`, `experiments/train_st31.toml`,
`experiments/train_st31p.toml`; tools in `tools/st31/`). It is the start point's recipe with 0.075 of the
0.175 fr7 normal-play replay moved to a `replay` setter over `~/ippo_runs/st31_snap/preconcede_v2.f32`:
9415 real states 1.5-4.5 s before 2542 non-demo, non-kickoff goals scored against ST25 by FR4, Galactus,
Dice, Kira, Ripple and Chronos, with unsaveable states removed and the opponent mix set by concede rate
(floor 10%, Galactus 25%). Base: ST25 unless ST30 promotes, then ST30 (EXPERIMENTS.md ST31).

ST30 (pre-demo replay) was not promoted on 2026-11-12: h2h 56.0%, but Galactus fell to 36.2 (vs 40.8). ST31 finished
2026-11-13 3:29 AM ET and was not promoted: h2h 48.8% vs ST25, FR4 73.4, pool400 93.29, bp5 69.37, Galactus 39.6,
Megabyte 86.8, gen-panel min 0.396 / mean 0.8155. On diag_gal its non-demo concedes vs Galactus fell 47 to 38, but
post-demo concedes rose to 69% (87/126), and aerial concedes vs FR4 rose 14 to 25 (EXPERIMENTS.md ST31 results).
ST32 (recoverable `demo_threat`, binary `indococo-train-st32`, from ST25) finished 2026-11-13 and passed the automatic
gate, but the user declined promotion, so BEST stays ST25: h2h 52.6% vs ST25, FR4 78.8, pool400 93.54, bp5 70.29,
Galactus 39.0, Megabyte 82.8, gen-panel min 0.390 / mean 0.8179; keep-best checkpoint 21238.7M
(`exp_ST32/checkpoints/1794568806`). `st32_final/PROMOTE.json` is `promote=false` (script output in `PROMOTE.auto.json`)
(EXPERIMENTS.md ST32 results).
ST33 is training from ST25 since 2026-11-13 10:13 AM ET with `train_st33.toml` (the auto-started run from ST32 was stopped
and kept as `exp_ST33_fromST32_aborted`) (`experiments/st_ST33.env`, `experiments/train_st33.toml`, `experiments/train_st33p.toml`,
binary `/opt/dlami/nvme/ippo_bins/indococo-train-st33`). It ties the threat drill to the opponent: while a rollout
plays Galactus, `demo_threat` is the recoverable drill at 0.30 with the learner as keeper, and every other opponent
and self-play keep the base mix. This uses the new `opp_weights` setter field, `DemoThreat.learner_keeper`, and the
rlgymppo opponent-pick hook (EXPERIMENTS.md ST33).

ST34 is queued after ST33 (`ST_QUEUE` = `ST34 ST34`): the start point's recipe with one reward change,
`face_ball` 1.0 -> 0.1 and off the zero-sum path (`experiments/st34.toml`; config only). `train_st34.toml`
(ST25 + st34.toml, binary 9d4b2a6) runs if ST33 does not promote, `train_st34p.toml` (ST33 + st34.toml, binary
`indococo-train-st33`) if it does (`experiments/st_ST34.env`). `face_ball` was 9% of the |reward| vs `shadow_space`
~250x smaller; ST32's diag_gal showed the recoverable drill did not cut post-demo goals (74 vs ST25 76 per 200 g)
(EXPERIMENTS.md ST34).

rip33 verification of `e429d1a`: clean build and link; 87/87 lib tests on CPU and with Ripple on CUDA;
GPU vs ONNX action agreement 100%; replay 197/197 blue and 195/197 orange; idle 100/100; bench
0.0118 ms/row at 1024 rows and 0.0237 ms/row at 256, with the forward at about 5 ms per call. The
pools=2 smoke saved a checkpoint. RocketSim reads `collision_meshes/soccar` from the working directory,
so that smoke and the trainer have to be started in a directory that contains `collision_meshes`.

### Real-play snapshots (FR7)
`indococo-train snapshots <setters.toml> <ckpt> <steps> <threads> <out.f32>`
self-plays a checkpoint (greedy, 5% random actions) over a setter mix and,
in kickoff/random episodes only, records the game state whenever a car is
off the ground above 300 uu with the ball above it (>400 uu, within 1000 uu),
taken 0-15 steps (0-1 s) before that moment so the policy still has to set the
reset up (30-step cooldown per car). Records are raw little-endian f32.

**Formats.** The original bank is a stream of 57-float records (`SNAPSHOT_LEN`:
ball pos/vel/ang_vel, then two cars: pos, vel, ang_vel, rotation columns,
boost, has_jumped, has_double_jumped, has_flipped, air_time_since_jump,
flip_time; `setters::encode_snapshot`). TM13 also writes a versioned ICSN
format that carries the car count and per-car team, so 2v2 (4 cars) and 3v3
(6 cars) banks are first-class. The `replay` setter still reads the old
2-car 57-float files, and `paths = { "2" = "...", "3" = "..." }` selects a
per-mode bank. Half the time it applies a 180° z-mirror that swaps blue and
orange. A missing or empty bank is a no-op (the episode stays at kickoff) so
a run can start before the banks exist.

**Pre-goal recorder (lever 4).**
`indococo-train snapshots-pregoal <setters.toml> <ckpt> <steps> <threads> <out-prefix>`
keeps a 150-step ring per arena and, on every scored or conceded goal, writes
2–3 states from that ring at lags uniformly in 15..=150 steps (about 1–10 s).
It writes `<out-prefix>_2v2.f32` and `<out-prefix>_3v3.f32`. The training
setter is present in `train_tm13.toml` at weight 0; flip `LEVER4=1` in
`tm_TM13.env` (one line) to give it weight 0.15, taken from aerial_pass /
backboard_double_tap / air_near_ball. The launcher re-reads that line at
each chunk boundary.

The `replay` setter samples either bank (label `replay` in metrics, rates and
`setter_scale`). Data flow: FR6-final self-play -> `fr7_snap/train.f32`
(training setter), FR4-final self-play -> `fr7_snap/eval.f32` (rates_fr7.toml),
so the eval states are not the training states. ~340 aerial snapshots per 50k
steps. Pre-goal banks are recorded separately (~50k states/mode, later).

**Human pre-goal banks (KWI-36).** `tools/replay_banks` builds the same ICSN
v1 files from Rolv's high-level Kaggle dataset via `replicar` (states 1-10 s
before every goal, top-N matches by metadata `score`). `kind = "human_replay"`
is the same loader as `replay` with its own metric label, so a mix can keep
self-play lever-4 banks and human banks apart. Do not point TM14 or the KWI-34
critic A/B at these banks (that A/B stays on the self-play lever-4 files).
See EXPERIMENTS.md "KWI-36".

### Behavior cloning data (FR5)

`src/expert.rs` is a scripted flip reset player restricted to the 90 table
actions. Reset phase: every air action is simulated for one step on a
scratch arena, followed by up to four steps of the discretized wheels-to-ball
aligner; the earliest reset wins, otherwise the best wheel alignment. Use
phase (after the reset): every dodge, alone or after a jump off the ball and
a release, is simulated a few steps ahead, and the one whose touch sends the
ball fastest toward the opponent goal is taken; otherwise it turns the nose
to the ball.

```sh
# Level-0 earned success (and uses) of a policy: expert | nearest | idle | greedy:<ckpt> | sample:<ckpt>
indococo-train curr 0 480 expert 16
# Expert-labelled curriculum data (<prefix>.obs.f32 / .act.u8 / .phase.u8); noise = random executed actions.
indococo-train curr 0 6000 expert 32 data/curr_L0 0.15
# DAgger: the actor drives, the expert labels.
indococo-train curr 0 3000 sample:<ckpt> 32 data/dag_L0 0
# Normal-play observations of a checkpoint (for the distillation term).
indococo-train normal-obs <ckpt> normal_mix.toml 600000 30 data/normal.f32
python tools/bc/bc_pretrain.py --actor actor.safetensors --curr data/curr_L0 ... --normal data/normal.f32 --out bc.pt
indococo-train import bc.pt <out_dir>    # -> <out_dir>/1/actor.bpk
```

`bc_pretrain.py --teacher <fixed.safetensors>` anchors the normal-play KL to a
fixed actor instead of the starting one (FR6 uses FR4-final with `--kl 5`), so
repeated refreshes pull normal play back toward a strong player. FR6's driver
(`experiments/fr6_launch.sh`) loops: PPO for 50M steps -> export -> BC refresh
-> import over `actor.bpk` (PPO actor kept as `actor_ppo.bpk`) -> `rates` +
200-game h2h vs FR4-final appended to `logs/mid.jsonl`; `experiments/fr6_status.sh`
prints that progress. Exports always delete the target first and abort on error.

The defaults use LibTorch CUDA with a bf16 critic and an f32 policy. On the
L4 box, a warm-started run reaches about 78k sps.

## Reward parity

`cargo test` checks every reward term against the committed fixture
`tests/fixtures/e8b2_rewards.jsonl`, which holds recorded states plus the
expected per-term rewards from the Python classes. The tests need no Python.

Regenerating the fixture needs the Python reference stack (`v4_env.py`,
`loop_config.py`, `rewards/`, `rl_math/`), which is only on `master`, plus a
Python env with `rlgym` (v2) and `numpy`:

```sh
git worktree add /tmp/ic_master master
indococo-train record config/e8b2_1v1.toml rec.jsonl 30000 <checkpoint>   # from repo root
python tools/parity.py /tmp/ic_master config/E8b_shell_contact_strong.json rec.jsonl expected.jsonl \
    --fixture tests/fixtures/e8b2_rewards.jsonl
INDOCOCO_PARITY=expected.jsonl cargo test --release --test reward_parity -- --nocapture
```

`record` plays the policy with 20% random actions. `parity.py` rebuilds each
`GameState`, checks the Rust observations against `DefaultObs`, and runs the
Python reward classes. `config/E8b_shell_contact_strong.json` is the E8B2
experiment config those classes are built from. The committed fixture is a
single 2.1k-step episode that triggers every weighted term.

Doc comments that name Python modules (`v4_env._reward_fn`,
`rewards/zero_sum.py`, and so on) refer to files on `master`.

## Evals

`tools/pool_eval/` plays a checkpoint against a pool of bots headless:
1v1.pt, saved PPO checkpoints, Nexto, Necto, Element and Immortal. See its
README for the protocol and per-bot details.

A second pool, `tools/pool_eval/pool_botpack5.toml`, holds the ML bots of the
RLBot v5 botpack (Ripple v1.1, and the GigaLearn bots Kira, Dice, Chronos and
GalactusV2) plus Seer from the v4 pack, run through `poolkit/botpack5.py`. It is kept out of `pool.toml`
so the historical pool score stays comparable; pass `--pool
tools/pool_eval/pool_botpack5.toml` to use it. Ripple needs `onnxruntime`; Seer needs `numba` and `scikit-learn` (with numpy pinned to 1.26.4 for rlgym).

```bash
python tools/pool_eval/pool_eval.py --candidate checkpoints/<n> --games 400 --procs 32
```

`tools/eval_loop.sh <checkpoints> <evals.jsonl> <best dir>` runs that every
100M steps during training and keeps the best checkpoint (by pool score and
a head-to-head against the previous best) in `<best dir>`, outside checkpoint
rotation. It only needs Python with `rlgym` 2.x and `torch`, no master files.
With `RATES_STEPS` set it also stores `indococo-train rates` output under
`flip_reset_rates` in each eval line.

### Pipeline (experiments)

`experiments/run_experiments.sh` runs arms one after another on the GPU. Per
arm it creates `$RUNS/exp_<arm>` (configs, warm-start checkpoint, opponents,
binary), writes `train.sh` with the arm's stages (reward file, iterations,
train template and setter shares), and starts tmux session `ippo_<arm>` with a
`train` and an `eval` window (`tools/eval_loop.sh`). When training ends it
runs a final eval and writes `FINISHED`; `experiments/status.py` refreshes
`$RUNS/EXPERIMENTS_STATUS.md` every 5 minutes. Arms: X0, FR, ADB (round 1),
FR2 (flip resets with fixed detection), FR3 (reset curriculum + alignment
shaping), AUD (air reward audit: `aud.toml`) and CTRL (ADB continuation, its
control); see EXPERIMENTS.md. `RATES_MIX` picks the rates setter file
(FR3 uses `experiments/rates_fr3.toml`).

## Metrics and figures (tools/viz)

`tools/viz/make_all.py` turns the logs the chain already writes into figures in `docs/figures/`. It reads per-iteration `metrics.jsonl`, the per-chunk `mid.jsonl`, the finals JSONL files and `PROMOTE.json`, and the `diag_gal` summaries and trajectories. Running it takes about 10 s on one CPU core at nice 19, and it never touches a running trainer. See [tools/viz/README.md](tools/viz/README.md) for every figure and flag.

```bash
/home/ubuntu/coco-venv/bin/python tools/viz/make_all.py \
    --runs ST19r,ST20r,ST21,ST22,ST23,ST24,ST25,ST26,ST27,ST28,ST29,ST30,ST31,ST32,ST33 \
    --current ST32,ST33 --best ST25 --out docs/figures --summary-json docs/figures/summary.json
```

After each run's finals, `st_launch.sh` runs the same tool detached into `~/ippo_runs/viz/<RUN>/`. It runs with `setsid nohup timeout 900 nice -n 19` in the background, so it can't block or break the follow-up launch.

![leaderboard](docs/figures/leaderboard_heatmap.png)
![mid evals](docs/figures/mid_eval_ST32.png)
![galactus](docs/figures/galactus_diag.png)
![demo heatmap](docs/figures/demo_heatmap.png)
![gen panel](docs/figures/bp5_radar.png)
![training curves](docs/figures/train_curves_ST32.png)
![reward breakdown](docs/figures/reward_breakdown_ST32.png)

3D positioning: `tools/viz/pos_dump.py` records full-game traces and `tools/viz/make_positions.py` draws them (interactive `docs/figures/positions/positions_3d.html`). See tools/viz/README.md.

![positions top-down](docs/figures/positions/positions_topdown.png)
![positions 3d](docs/figures/positions/positions_3d.png)

## Deploy (RLBot v5)

`../rlbot_indococo_ppo/` holds `bot.toml`, `loadout.toml`, the binaries
(`indococo-rlbot` for Linux, `indococo-rlbot.exe` for Windows), and
`weights/`. `bot.toml` is a plain launch with no flags. The binary
loads the newest `.bpk` in `weights/` (paste a file such as
`weights/v2f2_77065M.bpk`, or use `weights/<name>/actor.bpk`) and uses
it in 1v1 / 2v2 / 3v3, with dash macro, wheel obs and tick skip 8 on
by default. A 348-wide actor also enables the V2e obs extras and the
in-step link trigger, with no flags. Restart the bot after pasting so
the weights reload. `--1v1` / `--team` / `INDOCOCO_WEIGHTS` still work
as overrides. The binaries read the actor's input width at startup
(92, 106, team-ext 235, team-ext + prediction 270, V2e 348) and refuse
to load if it does not match the obs builder (no silent fallback).
Auto-discovered pack weights must be 270- or 348-wide.

Chain-search test build (deploy-r6): `indococo-rlbot-cs(.exe)` plus
`bot_chain_search.toml` (`--chain-search`) sit next to the default bot,
which is unchanged. Build: `v2/setup_third_party.sh` (applies the tick-hook
patch), then `v2/build_rlbot.sh` for Linux; for Windows
`CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-gcc v2/build_rlbot.sh --target x86_64-pc-windows-gnu`
(imports only KERNEL32 / msvcrt / ntdll / ws2_32 / bcryptprimitives).

## Not ported or differences

- **Curriculum:** the Python curriculum (`curriculum_mutators.py` on master) is not
  ported. The default reset mix is kickoff 0.34, random 0.33 and
  random-on-ground 0.33; `[[state_setters]]` changes it.
- **`double_tap` and team rewards:** `double_tap` has weight 0 in E8B2 and
  is omitted. The team rewards don't apply to 1v1.
- **FlipReset:** only the configuration E8B2 uses is ported
  (`on_ball_contact=false`, `team_aware=false`).
- **`on_ground`:** follows RLGym (three or more wheels in contact), not
  RocketSim's `is_on_ground`.
