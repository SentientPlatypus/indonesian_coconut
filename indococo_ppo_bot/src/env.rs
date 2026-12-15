//! Environment wiring: arena, state setters, terminals and shared info.

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng, rng};
use rlgymppo_utils::rlgym::rocketsim::{Arena, ArenaEvent, CarBodyConfig, GameMode, Team};
use rlgymppo_utils::rlgym::{Env, GameState, SharedInfoProvider};
use rlgymppo_utils::shared_info::{SharedInfoReport, SharedInfoRng};
use rlgymppo_utils::terminal::{
    AnyTerminal, GameEndedCondition, NoTouchCondition, OnGoalCondition,
};
use rlgymppo_utils::{AvgTracker, Report, any_terminal};

use crate::action::LookupNoMask;
use crate::curriculum::{self, Attempt, CurriculumLog};
use crate::events::EventTracker;
use crate::obs::V2DefaultObs;
use crate::resets::TickResetTracker;
use crate::rewards::{CombinedReward, RewardConfig};
use crate::setters::{SetterLog, SetterMix, WeightedSetter, build_mix};
use crate::state::StateView;

/// `NO_TOUCH_TIMEOUT_S = 30` (truncation).
pub const NO_TOUCH_TICKS: u64 = 30 * 120;
/// `GAME_TIMEOUT_S = 300`.
pub const GAME_TICKS: u64 = 300 * 120;

/// Steps per minute of game time (120 Hz physics, 8-tick action repeat).
const STEPS_PER_MINUTE: f64 = 120.0 / 8.0 * 60.0;

/// Per-environment RNG and metrics.
pub struct SharedInfo {
    rng: SmallRng,
    metrics: Report,
    events: EventTracker,
    resets: TickResetTracker,
    /// Setter that started the current episode.
    setter: &'static str,
    /// Curriculum episode still being decided.
    attempt: Option<Attempt>,
    /// ST35 PFSP: which rollout drives this episode and whether its goal
    /// counts for that rollout's opponent ([`crate::pfsp::EpisodeTracker`]).
    pfsp: crate::pfsp::EpisodeTracker,
    /// TM1 team metrics (`Team/*`), only with more than one car per team.
    team: crate::team::TouchTracker,
    prev_view: Option<StateView>,
    /// TM12 training-only critic extras (empty when extra_inputs is unset).
    critic_extra: crate::critic_extras::ExtraState,
    /// KWI-48 full-GPU, `KWI48_PRED=cpu`: the obs builder's rolling ball prediction, kept here because the GPU
    /// path never calls the obs builder per step (unused otherwise).
    kwi48_pred: crate::obs::PredCache,
    /// V2e: suspension / contact normal / per-tick trace of the last decision (empty unless a V2e toggle is on).
    v2e: crate::v2e::V2eStep,
    /// V2e: separate tick-by-tick detector for the `Events/* (tick)` metrics.
    v2e_events: crate::rewards::chain_dash::ChainDashTracker,
    /// V2g: the running `galactus_drill` episode (playback / port, pay, end; `crate::galactus_drill`).
    drill: Option<crate::galactus_drill::DrillEp>,
    /// V2k-e rev 4: the running `chain_link_drill` episode's end rules (`crate::chain_seed::LinkDrillMon`); None otherwise.
    link_drill: Option<crate::chain_seed::LinkDrillMon>,
    /// V2k-e rev 6: per seeded drill car, whether the learning policy drives it ([`drill_learners`] at the drill's start).
    link_drill_learners: Vec<bool>,
    /// V2k-e rev 8: the running demo drill episode (`crate::demo_drill`), until the next episode starts.
    demo_drill: Option<crate::demo_drill::DemoEp>,
    /// V2i: teacher-snapshot capture state (src/distill.rs; idle unless [distill] is on).
    #[cfg(feature = "train")]
    distill: crate::distill::CaptureState,
    /// V2k-e rev 8: our own dash landings (src/repress.rs Repress/own_landing_*).
    #[cfg(feature = "train")]
    own_landings: crate::repress::OwnLandings,
}

impl Default for SharedInfo {
    fn default() -> Self {
        Self::from(rng().next_u64())
    }
}

impl From<u64> for SharedInfo {
    fn from(seed: u64) -> Self {
        Self {
            rng: SmallRng::seed_from_u64(seed),
            metrics: Report::default(),
            events: EventTracker::default(),
            resets: TickResetTracker::default(),
            setter: "",
            attempt: None,
            pfsp: crate::pfsp::EpisodeTracker::default(),
            team: crate::team::TouchTracker::default(),
            prev_view: None,
            critic_extra: crate::critic_extras::ExtraState::default(),
            kwi48_pred: crate::obs::PredCache::default(),
            v2e: crate::v2e::V2eStep::default(),
            v2e_events: crate::rewards::chain_dash::ChainDashTracker::default(),
            drill: None,
            link_drill: None,
            link_drill_learners: Vec::new(),
            demo_drill: None,
            #[cfg(feature = "train")]
            distill: crate::distill::CaptureState::default(),
            #[cfg(feature = "train")]
            own_landings: crate::repress::OwnLandings::default(),
        }
    }
}

impl SharedInfoProvider for SharedInfo {
    fn reset(&mut self, state: &GameState) {
        self.resets.reset(state);
        self.events.reset(StateView::from_game_state(state));
        self.prev_view = None;
        // V2j: rebuilt per episode so it picks up the reward config's per-tick guards (set when the reward is built)
        self.v2e_events = crate::rewards::chain_dash::ChainDashTracker::new(crate::rewards::chain_dash::tick_metric_params());
        self.v2e_events.reset(&StateView::from_game_state(state));
        self.kwi48_pred.clear();
        self.critic_extra.reset(&StateView::from_game_state(state));
        if state.cars.len() > 2 {
            self.team.reset(&StateView::from_game_state(state));
        }
        if crate::pfsp::enabled() {
            self.pfsp.reset(crate::setters::rollout_seq());
        }
    }

    fn on_tick(&mut self, arena: &Arena, _tick_events: &[ArenaEvent]) {
        self.resets.on_tick(arena);
        if crate::v2e::v2e_obs() || crate::v2e::v2e_chain() {
            // shortcut: one extra host download of the wheel runtime per decision (shim, gated by the same env vars).
            self.v2e = crate::v2e::V2eStep::from_arena(arena);
        }
    }

    /// Runs before the rewards of the step (rlgym_rs `post_step` order).
    fn update(&mut self, gs: &GameState) {
        self.resets.finish_step();
        // ST35 PFSP: a goal decides the episode for the opponent's win rate.
        if crate::pfsp::enabled() {
            let seq = crate::setters::rollout_seq();
            if let Some(team) = self.pfsp.step(seq, f64::from(gs.ball.pos.y)) {
                crate::pfsp::record_goal(team);
            }
        }
        if let Some(mut a) = self.attempt {
            let reset = self
                .resets
                .last_step()
                .get(a.flier)
                .copied()
                .unwrap_or(false);
            match a.step(reset) {
                Some(success) => self.finish_attempt(a, success),
                None => self.attempt = Some(a),
            }
        }
        for (info, car) in &gs.cars {
            self.metrics["Player/Distance to ball"] +=
                AvgTracker::from(car.phys.pos.distance(gs.ball.pos));
            self.metrics["Player/In Air Ratio"] += AvgTracker::from(!car.is_on_ground());
            self.metrics["Player/Speed"] += AvgTracker::from(car.phys.vel.length());
            self.metrics["Player/Boost"] += AvgTracker::from(car.boost);
            let touched = gs
                .events
                .iter()
                .any(|e| matches!(e, ArenaEvent::CarHitBall(h) if h.car_idx == info.idx));
            self.metrics["Player/Ball Touch Ratio"] += AvgTracker::from(touched);
        }
        self.count_events(gs);
        // V2k-e rev 7: share of collected decisions (car-steps) that come from chain_link_drill episodes
        let n = gs.cars.len() as u64;
        self.metrics["LinkDrill/step share"] += AvgTracker::new(if self.link_drill.is_some() { n as f64 } else { 0.0 }, n);
        // V2k-e rev 8: the same for the demo drills
        self.metrics["DemoDrill/step share"] += AvgTracker::new(if self.demo_drill.is_some() { n as f64 } else { 0.0 }, n);
        if let Some(d) = self.demo_drill.as_mut() {
            d.update(gs);
        }
        self.report_demo_drill(false);
        self.critic_extra.update(&StateView::from_game_state(gs));
        if let Some(d) = self.drill.as_mut() {
            d.update(gs);
        }
        self.report_drill();
    }
}

impl SharedInfo {
    /// `Events/*`: share of car-steps with the flip available, and flip
    /// resets, bumps, demos and air dribble bumps per car per minute.
    fn count_events(&mut self, gs: &GameState) {
        let per_min = |hit: bool| AvgTracker::from(if hit { STEPS_PER_MINUTE } else { 0.0 });
        let view = self.view(gs);
        let team_view = (gs.cars.len() > 2).then(|| view.clone());
        for e in self.events.step(view) {
            self.metrics["Events/Has Flip Ratio"] += AvgTracker::from(e.has_flip);
            self.metrics["Events/Flip Resets per min"] += per_min(e.flip_reset);
            self.metrics["Events/Flip Resets (old detector) per min"] +=
                per_min(e.flip_reset_legacy);
            self.metrics[format!("Events/Flip Resets per min @{}", self.setter).as_str()] +=
                per_min(e.flip_reset);
            self.metrics["Events/Bumps per min"] += per_min(e.bump);
            self.metrics["Events/Demos per min"] += per_min(e.demo);
            self.metrics["Events/Demoed per min"] += per_min(e.demoed);
            self.metrics["Events/Air Dribble Bumps per min"] += per_min(e.air_dribble_bump);
            self.metrics["Events/Goals per min"] += per_min(e.goal);
            self.metrics["Events/Aerial Goals per min"] += per_min(e.aerial_goal);
            // TM14b: wavedash landings (dodge->land <= 0.25 s since V2c), chained landings (within 0.5 s of the
            // last) and the mean chain length (dashes in the chain) at a landing.
            self.metrics["Events/Wavedashes per min"] += per_min(e.wavedash);
            self.metrics["Events/Chain dashes per min"] += per_min(e.wavedash && e.dash_chain > 0);
            if e.wavedash {
                self.metrics["Events/Chain length"] += AvgTracker::from(f64::from(e.dash_chain + 1));
            }
        }
        if let Some(v) = team_view {
            self.count_team(&v);
        }
        if crate::v2e::v2e_obs() || crate::v2e::v2e_chain() {
            self.count_v2e(gs);
        }
    }

    /// V2e logging, split by mode (`@1v1`, `@2v2`, `@3v3`): wavedash / chain rate, boost, speed, boost_waste share is in
    /// `RewardShare/<term> @nvn` (combined reward), and mean / variance of every new obs column (before dropout).
    fn count_v2e(&mut self, gs: &GameState) {
        let view = self.view(gs);
        let mode = format!("@{0}v{0}", view.cars.len() / 2);
        let per_min = |n: usize| n as f64 * STEPS_PER_MINUTE;
        for (info, car) in &gs.cars {
            self.metrics[format!("Player/Boost {mode}").as_str()] += AvgTracker::from(car.boost);
            self.metrics[format!("Player/Speed {mode}").as_str()] += AvgTracker::from(car.phys.vel.length());
            let _ = info;
        }
        // Tick-by-tick floor-only wavedash / chain counts when the chain toggle is on and a trace exists.
        if crate::v2e::v2e_chain() && self.v2e.cars.len() == view.cars.len() {
            let samples: Vec<Vec<crate::rewards::chain_dash::TickSample>> = (0..view.cars.len())
                .map(|c| crate::rewards::chain_dash::samples_from_trace(&self.v2e, c, view.tick_count))
                .collect();
            let lands = self.v2e_events.step_ticks(&view, &samples);
            let n_land: usize = lands.iter().map(Vec::len).sum();
            let n_chain: usize = lands.iter().flatten().filter(|l| l.chain > 0).count();
            self.metrics[format!("Events/Wavedashes (tick) per min {mode}").as_str()] += AvgTracker::from(per_min(n_land));
            self.metrics[format!("Events/Chain dashes (tick) per min {mode}").as_str()] += AvgTracker::from(per_min(n_chain));
            for l in lands.iter().flatten() {
                self.metrics[format!("Events/Chain length (tick) {mode}").as_str()] += AvgTracker::from(f64::from(l.chain + 1));
            }
        }
        if crate::v2e::v2e_obs() {
            // Per new obs column over the own-car block of every car's row (slot 0), unaugmented.
            let n = view.cars.len();
            let mut cols = vec![(0.0f64, 0.0f64); crate::v2e::V2E_CAR_COLS];
            for i in 0..n {
                let mut row = Vec::new();
                crate::obs::append_v2e(&mut row, gs, i, None, Some(&self.v2e));
                for k in 0..crate::v2e::V2E_CAR_COLS {
                    let x = f64::from(row[k]);
                    cols[k].0 += x;
                    cols[k].1 += x * x;
                }
            }
            let c = n.max(1) as f64;
            for (k, (s1, s2)) in cols.iter().enumerate() {
                let mean = s1 / c;
                let var = (s2 / c - mean * mean).max(0.0);
                self.metrics[format!("V2eObs/{:02} {} mean", k, crate::v2e::col_name(k)).as_str()] += AvgTracker::from(mean as f32);
                self.metrics[format!("V2eObs/{:02} {} var", k, crate::v2e::col_name(k)).as_str()] += AvgTracker::from(var as f32);
            }
        }
    }

    /// `Team/*` (team modes): per game-minute counts and per-step ratios,
    /// also split by mode (`@2v2`, `@3v3`).
    fn count_team(&mut self, view: &StateView) {
        let per_min = |n: usize| n as f64 * STEPS_PER_MINUTE;
        let mode = format!("@{0}v{0}", view.cars.len() / 2);
        let ev = self.team.step(view);
        let put = |m: &mut Report, key: &str, v: f64| {
            m[key] += AvgTracker::from(v);
            m[format!("{key} {mode}").as_str()] += AvgTracker::from(v);
        };
        let b = |x: bool| if x { 1.0 } else { 0.0 };
        let aerial = ev.passes.iter().filter(|p| p.aerial).count();
        put(&mut self.metrics, "Team/Passes per game-min", per_min(ev.passes.len()));
        put(&mut self.metrics, "Team/Aerial passes per game-min", per_min(aerial));
        put(&mut self.metrics, "Team/Giveaways per game-min", per_min(ev.giveaways.len()));
        put(&mut self.metrics, "Team/Air double touches per game-min", per_min(ev.air_doubles.len()));
        put(&mut self.metrics, "Team/Double taps per game-min", per_min(usize::from(ev.double_tap.is_some())));
        if ev.kickoff_touched {
            put(&mut self.metrics, "Team/Kickoff duplicate share", b(ev.kickoff_duplicate.is_some()));
        }
        // Double commit: 2+ teammates within 500 uu of the ball.
        let mut bumps = 0;
        for team in [0u8, 1u8] {
            let near = view
                .cars
                .iter()
                .filter(|c| c.team == team && !c.is_demoed() && c.pos.distance(view.ball.pos) < 500.0)
                .count();
            put(&mut self.metrics, "Team/Double commit ratio", b(near >= 2));
            // Someone goal-side of the ball (between it and the own goal).
            let back = view.cars.iter().any(|c| {
                c.team == team && !c.is_demoed() && c.attack_sign() * (c.pos.y - view.ball.pos.y) < 0.0
            });
            put(&mut self.metrics, "Team/Last man back ratio", b(back));
        }
        // V2h: tandem statistic (Chiefs' within-600-uu share): per living car outside kickoffs, a living teammate within
        // 600 uu; "penalised" = that and not both within 1200 uu of the ball (the `tandem` reward's rule).
        if !crate::team::kickoff_pending(view) {
            let sp = crate::rewards::team_rewards::SpacingParams::default();
            let living: Vec<bool> = view.cars.iter().map(|c| !c.is_demoed()).collect();
            let n = living.iter().filter(|x| **x).count().max(1) as f64;
            let flags = crate::rewards::team_rewards::tandem_flags(view, sp.tandem_near, sp.tandem_ball);
            put(&mut self.metrics, "Team/Within 600 share", flags.iter().filter(|f| f.0).count() as f64 / n);
            put(&mut self.metrics, "Team/Tandem penalised share", flags.iter().filter(|f| f.1).count() as f64 / n);
        }
        if let Some(prev) = &self.prev_view {
            for (i, c) in view.cars.iter().enumerate() {
                if let Some(v) = c.bump_victim {
                    let new = prev.cars.get(i).is_some_and(|p| p.bump_victim != Some(v));
                    if new && view.cars.get(v).is_some_and(|o| o.team == c.team) {
                        bumps += 1;
                    }
                }
            }
        }
        put(&mut self.metrics, "Team/Teammate bumps per game-min", per_min(bumps));
        let resets = view.cars.iter().filter(|c| c.tick_flip_reset == Some(true)).count();
        put(&mut self.metrics, "Team/Flip resets per game-min", per_min(resets));
        self.prev_view = Some(view.clone());
    }
}

impl SharedInfo {
    /// Reports a decided curriculum episode and logs it.
    fn finish_attempt(&mut self, a: Attempt, success: bool) {
        self.attempt = None;
        let level = curriculum::record(a.level, success);
        self.metrics["Curriculum/level"] += AvgTracker::from(level as f64);
        self.metrics["Curriculum/success"] += AvgTracker::from(success);
        self.metrics[format!("Curriculum/success @L{}", a.level).as_str()] +=
            AvgTracker::from(success);
    }
}

impl CurriculumLog for SharedInfo {
    fn start_curriculum(
        &mut self,
        level: usize,
        flier: usize,
        min_control_s: f32,
        deadline_s: f32,
    ) {
        self.attempt = Some(Attempt::new(level, flier, min_control_s, deadline_s));
        self.metrics["Curriculum/episode level"] += AvgTracker::from(level as f64);
    }
}

impl SetterLog for SharedInfo {
    fn record_setter(&mut self, chosen: &'static str, labels: &[&'static str]) {
        // An episode that ended before its curriculum attempt was decided
        // (goal, timeout) is a failure.
        if let Some(a) = self.attempt {
            self.finish_attempt(a, false);
        }
        self.report_drill();
        self.drill = None;
        self.report_demo_drill(true);
        self.demo_drill = None;
        if let Some(m) = self.link_drill.take() {
            let stop = m.stop();
            self.metrics["LinkDrill/rejump end share"] += AvgTracker::from(stop == Some(crate::chain_seed::DrillStop::ReJump));
            self.metrics["LinkDrill/stall end share"] += AvgTracker::from(stop == Some(crate::chain_seed::DrillStop::Stall));
            // V2k-e rev 5: drill length (decisions fed) and the share of seeded cars that stopped on their own stall rule
            self.metrics["LinkDrill/episode decisions"] += AvgTracker::from(f64::from(m.steps()));
            let cars = m.car_stops();
            if !cars.is_empty() {
                let stalled = cars.iter().filter(|s| **s == Some(crate::chain_seed::DrillStop::Stall)).count();
                self.metrics["LinkDrill/car stall share"] += AvgTracker::from(stalled as f64 / cars.len() as f64);
            }
            // V2k-e rev 6: the same over the learning cars only (a frozen opponent's car never chains and is left out)
            if let Some(s) = learner_stall_share(&cars, &self.link_drill_learners) {
                self.metrics["LinkDrill/learner stall share"] += AvgTracker::from(s);
                self.metrics["LinkDrill/learner nonstall share"] += AvgTracker::from(1.0 - s);
            }
            // V2k-e rev 7: learning cars whose drill had a dodge that came back down on the floor without a re-jump (a link, paid or not)
            if let Some(r) = learner_link_rate(&m.car_linked(), &self.link_drill_learners) {
                self.metrics["LinkDrill/learner link rate @land"] += AvgTracker::from(r);
            }
        }
        self.setter = chosen;
        #[cfg(feature = "train")]
        {
            self.distill.fresh = true;
        }
        for &label in labels {
            self.metrics[format!("Setters/{label} share").as_str()] +=
                AvgTracker::from(label == chosen);
        }
    }

    fn start_drill(&mut self, ep: crate::galactus_drill::DrillEp) {
        self.drill = Some(ep);
    }

    fn start_link_drill(&mut self, timeout_s: f32, cars: usize) {
        self.link_drill = Some(crate::chain_seed::LinkDrillMon::new(timeout_s, cars));
        self.link_drill_learners = drill_learners(cars, crate::setters::with_current_opponent(|o| o.map(|(_, team)| team)));
    }

    fn start_demo_drill(&mut self, ep: crate::demo_drill::DemoEp) {
        self.demo_drill = Some(ep);
    }

    fn record_opponent_mix(&mut self, opp: Option<&str>, chosen: &'static str) {
        self.metrics["Setters/opp-conditioned share"] += AvgTracker::from(opp.is_some());
        if let Some(opp) = opp {
            self.metrics[format!("Setters/@{opp} demo_threat share").as_str()] +=
                AvgTracker::from(chosen == "demo_threat");
        }
    }
}

/// V2k-e rev 6: which seeded drill cars the learning policy drives. Cars are Blue, Orange, ... (`create_env_sized`), so seeded car `i`
/// (0 or 1) is on team `i`. Self-play (`opp_team` None): both learn. Against a frozen opponent (past / TM13 / TM3_final / Galactus,
/// which drives `old_team`, picked at random per rollout): only the car not on that team.
/// shortcut: assumes the seeded cars are 0 = blue and 1 = orange (true for every create_env_sized arena); read the car's team if the
/// drill ever seeds more than two cars.
fn drill_learners(cars: usize, opp_team: Option<usize>) -> Vec<bool> {
    (0..cars).map(|i| opp_team.is_none_or(|t| i != t.min(1))).collect()
}

/// V2k-e rev 6: share of the learning seeded cars whose own drill stop was the stall rule (None if no car learns).
fn learner_stall_share(stops: &[Option<crate::chain_seed::DrillStop>], learners: &[bool]) -> Option<f64> {
    let mine: Vec<_> = stops.iter().zip(learners).filter(|(_, l)| **l).map(|(s, _)| *s).collect();
    if mine.is_empty() {
        return None;
    }
    let stalled = mine.iter().filter(|s| **s == Some(crate::chain_seed::DrillStop::Stall)).count();
    Some(stalled as f64 / mine.len() as f64)
}

/// V2k-e rev 7: share of the learning seeded cars that linked in their drill (None if no car learns).
fn learner_link_rate(linked: &[bool], learners: &[bool]) -> Option<f64> {
    let mine: Vec<bool> = linked.iter().zip(learners).filter(|(_, l)| **l).map(|(k, _)| *k).collect();
    (!mine.is_empty()).then(|| mine.iter().filter(|k| **k).count() as f64 / mine.len() as f64)
}

/// Shared info that can hand rewards the step's per-tick flip resets.
pub trait TickResets {
    /// Which cars (car order) got a flip reset during the last step.
    fn tick_resets(&self) -> &[bool];
    /// Setter kind that started the current episode.
    fn setter_kind(&self) -> &'static str;
    /// V2e side data of the last decision (default: none).
    fn v2e(&self) -> Option<&crate::v2e::V2eStep> {
        None
    }
    /// V2g: per-car `galactus_drill` pay of the last step (raw reward units; empty = none).
    fn drill_bonus(&self) -> &[f64] {
        &[]
    }
    /// V2i IPC teacher mode: the obs builder hands over the rows it just built (the next decision's obs) so a captured
    /// snapshot carries exactly what the policy saw. Default: nothing.
    fn distill_obs(&mut self, rows: &[Vec<f32>]) {
        let _ = rows;
    }
}

impl TickResets for SharedInfo {
    fn tick_resets(&self) -> &[bool] {
        self.resets.last_step()
    }

    fn setter_kind(&self) -> &'static str {
        self.setter
    }

    fn v2e(&self) -> Option<&crate::v2e::V2eStep> {
        Some(&self.v2e)
    }

    fn drill_bonus(&self) -> &[f64] {
        // V2k-e rev 8: a demo drill's pay rides the same channel (one drill per episode)
        if let Some(d) = self.demo_drill.as_ref() {
            return d.bonus.as_slice();
        }
        self.drill.as_ref().map_or(&[], |d| d.bonus.as_slice())
    }

    #[cfg(feature = "train")]
    fn distill_obs(&mut self, rows: &[Vec<f32>]) {
        if crate::distill::stash_obs() && !self.distill.off {
            self.distill.obs.clone_from(&rows.to_vec());
        }
    }
}

#[cfg(feature = "train")]
impl SharedInfo {
    /// V2i: this env never captures teacher snapshots (planner rollout / teacher scratch envs).
    pub fn distill_capture_off(&mut self) {
        self.distill.off = true;
    }
}

impl SharedInfo {
    /// `Drill/*` metrics once per drill episode (when it ends, or when the next episode starts).
    fn report_drill(&mut self) {
        let Some(d) = self.drill.as_mut() else { return };
        if d.reported || d.end.is_none() {
            return;
        }
        d.reported = true;
        for (k, v) in d.metrics() {
            self.metrics[k.as_str()] += AvgTracker::from(v);
        }
    }

    /// V2k-e rev 8: `DemoDrill/*` once per demo drill episode (when it ends, or when the next episode starts; a goal end counts as
    /// a failed offense episode for the tier rule).
    fn report_demo_drill(&mut self, episode_over: bool) {
        let Some(d) = self.demo_drill.as_mut() else { return };
        if d.reported || (d.end.is_none() && !episode_over) {
            return;
        }
        d.reported = true;
        for (k, v) in d.metrics() {
            self.metrics[k.as_str()] += AvgTracker::from(v);
        }
        if let Some((tier, demo, cfg)) = d.offense_outcome() {
            let now = crate::demo_drill::record_offense(tier, demo, cfg);
            self.metrics["DemoDrill/offense tier now"] += AvgTracker::from(now as f64);
        }
    }

    /// V2k-e rev 8: the running demo drill ended (a demo, its timeout, or an opponent change): a truncation.
    #[must_use]
    pub fn demo_drill_truncated(&self) -> bool {
        self.demo_drill.as_ref().is_some_and(crate::demo_drill::DemoEp::truncated)
    }
    /// The running demo drill episode (tests / eval).
    #[must_use]
    pub fn demo_drill(&self) -> Option<&crate::demo_drill::DemoEp> {
        self.demo_drill.as_ref()
    }

    /// V2g drill: is the running drill episode over (save / clear = terminal; timeout = truncation)?
    #[must_use]
    pub fn drill_terminal(&self) -> bool {
        self.drill.as_ref().is_some_and(crate::galactus_drill::DrillEp::terminal)
    }
    #[must_use]
    pub fn drill_timed_out(&self) -> bool {
        self.drill.as_ref().is_some_and(crate::galactus_drill::DrillEp::timed_out)
    }
    /// V2k-e rev 4: feeds this decision to the running link drill (V2e trace ticks of the seeded cars, or the decision-end state
    /// without a trace) and says whether its end rules stopped it (terminal). Always false outside a `chain_link_drill` episode.
    pub fn link_drill_end(&mut self, gs: &GameState) -> bool {
        let v2e = &self.v2e;
        let Some(m) = self.link_drill.as_mut() else { return false };
        let ticks: Vec<Vec<crate::chain_seed::DrillTick>> = (0..m.cars().min(gs.cars.len()))
            .map(|i| {
                let t = crate::rewards::chain_dash::samples_from_trace(v2e, i, gs.tick_count);
                // shortcut: without a V2e trace only the decision-end state is seen (a jump + land inside one decision is missed); every
                // training build has the trace, so upgrade only if the drill runs on a build without it.
                if t.is_empty() {
                    let c = &gs.cars[i].1;
                    vec![crate::chain_seed::DrillTick { tick: gs.tick_count, has_flipped: c.has_flipped, is_jumping: c.is_jumping, on_floor: c.is_on_ground() }]
                } else {
                    t.iter()
                        .map(|s| crate::chain_seed::DrillTick { tick: s.tick, has_flipped: s.has_flipped, is_jumping: s.is_jumping, on_floor: s.on_floor })
                        .collect()
                }
            })
            .collect();
        m.step(&ticks).is_some()
    }
    /// V2k-e rev 4: the running link drill reached its `timeout_s` (truncation).
    #[must_use]
    pub fn link_drill_timed_out(&self) -> bool {
        self.link_drill.as_ref().is_some_and(crate::chain_seed::LinkDrillMon::timed_out)
    }
    /// The running drill episode (tests / eval).
    #[must_use]
    pub fn drill(&self) -> Option<&crate::galactus_drill::DrillEp> {
        self.drill.as_ref()
    }

    /// Setter that started the current episode (its `kind`).
    #[must_use]
    pub fn setter(&self) -> &'static str {
        self.setter
    }

    /// The step's [`StateView`] with the per-tick flip resets filled in.
    #[must_use]
    pub fn view(&self, gs: &GameState) -> StateView {
        StateView::from_game_state(gs).with_tick_resets(self.resets.last_step())
    }
}

impl SharedInfoRng for SharedInfo {
    type Rng = SmallRng;

    fn rng(&mut self) -> &mut SmallRng {
        &mut self.rng
    }
}

#[cfg(feature = "train")]
impl rlgymppo::CriticExtraProvider for SharedInfo {
    fn critic_extra_row(&self, car: usize) -> Vec<f32> {
        self.critic_extra.row(car)
    }
    fn kwi48_tick_resets(&self) -> &[bool] {
        TickResets::tick_resets(self)
    }
    fn kwi48_pred(&mut self, state: &GameState) -> [f32; 30] {
        let s = self.kwi48_pred.update(state);
        std::array::from_fn(|j| s[j / 6][j % 6])
    }
    fn pre_physics(&mut self, arena: &mut Arena, state: &GameState) -> bool {
        // V2i: offer teacher snapshots (no-op unless [distill] is on; never blocks the collect loop)
        crate::distill::capture(arena, state, self.setter, self.drill.is_some(), &mut self.distill, &mut self.rng);
        // V2k-e rev 8: our own dash landings for Repress/own_landing_* (no-op unless [repress] is on; the fade clock is the
        // learner's global step, not counted here)
        self.own_landings.observe(arena, state);
        // V2k-e rev 8: a demo drill scripts the frozen opponent's car (controls only, never a state change)
        let demo = self.demo_drill.as_mut().is_some_and(|d| d.pre_physics(arena, state));
        self.drill.as_mut().is_some_and(|d| d.pre_physics(arena, state)) || demo
    }
}

impl SharedInfoReport for SharedInfo {
    fn report(&mut self) -> &mut Report {
        &mut self.metrics
    }
}

/// The training environment type.
pub type BotEnv = Env<
    SetterMix<SharedInfo>,
    V2DefaultObs,
    LookupNoMask,
    CombinedReward,
    AnyTerminal<SharedInfo>,
    BotTruncate,
    SharedInfo,
>;

/// V2g: a `galactus_drill` episode ends on a save or a clear (goals end through `OnGoalCondition`).
#[derive(Default)]
pub struct DrillEnd;

impl rlgymppo_utils::rlgym::Terminal<SharedInfo> for DrillEnd {
    fn reset(&mut self, _initial_state: &GameState, _shared_info: &mut SharedInfo) {}
    fn is_terminal(&mut self, state: &GameState, shared_info: &mut SharedInfo) -> bool {
        // V2k-e rev 4: or a chain_link_drill end rule (plain re-jump / 0.60 s stall)
        shared_info.drill_terminal() || shared_info.link_drill_end(state)
    }
}

/// `NO_TOUCH_TIMEOUT_S = 30`, plus the V2g drill timeout (`galactus_drill` `timeout_s`, 6 s).
#[derive(Default)]
pub struct BotTruncate(NoTouchCondition<NO_TOUCH_TICKS>);

impl rlgymppo_utils::rlgym::Truncate<SharedInfo> for BotTruncate {
    fn reset(&mut self, initial_state: &GameState, shared_info: &mut SharedInfo) {
        rlgymppo_utils::rlgym::Truncate::<SharedInfo>::reset(&mut self.0, initial_state, shared_info);
    }
    fn should_truncate(&mut self, state: &GameState, shared_info: &mut SharedInfo) -> bool {
        // Both run every step (the no-touch counter must see every state).
        let no_touch = rlgymppo_utils::rlgym::Truncate::<SharedInfo>::should_truncate(&mut self.0, state, shared_info);
        // V2k-e rev 8: a demo drill's demo / timeout / opponent change truncates (bootstraps V(next)); goals stay terminal
        no_touch || shared_info.drill_timed_out() || shared_info.link_drill_timed_out() || shared_info.demo_drill_truncated()
    }
}

/// An Octane arena (1v1, or [`crate::obs::team_size`] per team) with the configured rewards and reset mix
/// (see [`crate::setters`]; [`crate::setters::default_mix`] is the old fixed one).
#[must_use]
/// `BotEnv::step` with the V2 dash macro (`RLGYMPPO_DASH_MACRO=1`: a 1-tick jump release before a low dodge, see
/// `rlgymppo::environment::dash_macro`), so evals step exactly like the trainer. Macro off = `env.step`.
pub fn step_env(env: &mut BotEnv, state: &GameState, actions: &[usize]) -> rlgymppo_utils::rlgym::StepResult {
    if !step_dash_enabled() {
        return env.step(state, actions);
    }
    env.pre_step(state, actions);
    let released = step_dash_release(&mut env.arena);
    if released.is_empty() {
        env.step_physics(crate::consts::TICK_SKIP);
    } else {
        env.step_physics(1);
        step_dash_restore(&mut env.arena, &released);
        env.step_physics(crate::consts::TICK_SKIP - 1);
    }
    env.post_step()
}

/// [`step_env`] one physics tick at a time, calling `on_tick` after each (eval counters that need tick resolution).
/// Same controls and macro release as `step_env`; `step_physics(1)` x 8 equals `step_physics(8)`.
pub fn step_env_ticks(env: &mut BotEnv, state: &GameState, actions: &[usize], mut on_tick: impl FnMut(&Arena)) -> rlgymppo_utils::rlgym::StepResult {
    env.pre_step(state, actions);
    let released = if step_dash_enabled() { step_dash_release(&mut env.arena) } else { Vec::new() };
    for k in 0..crate::consts::TICK_SKIP {
        env.step_physics(1);
        if k == 0 && !released.is_empty() {
            step_dash_restore(&mut env.arena, &released);
        }
        on_tick(&env.arena);
    }
    env.post_step()
}

#[cfg(feature = "train")]
fn step_dash_enabled() -> bool {
    rlgymppo::dash_macro::enabled()
}
#[cfg(feature = "train")]
fn step_dash_release(arena: &mut Arena) -> Vec<(usize, rlgymppo_utils::rlgym::rocketsim::CarControls)> {
    rlgymppo::dash_macro::release(arena)
}
#[cfg(feature = "train")]
fn step_dash_restore(arena: &mut Arena, released: &[(usize, rlgymppo_utils::rlgym::rocketsim::CarControls)]) {
    rlgymppo::dash_macro::restore(arena, released)
}

#[cfg(all(feature = "rlbot", not(feature = "train")))]
fn step_dash_enabled() -> bool {
    rlgymppo_rlbot::dash_macro::enabled()
}
#[cfg(all(feature = "rlbot", not(feature = "train")))]
fn step_dash_release(arena: &mut Arena) -> Vec<(usize, rlgymppo_utils::rlgym::rocketsim::CarControls)> {
    rlgymppo_rlbot::dash_macro::release(arena)
}
#[cfg(all(feature = "rlbot", not(feature = "train")))]
fn step_dash_restore(arena: &mut Arena, released: &[(usize, rlgymppo_utils::rlgym::rocketsim::CarControls)]) {
    rlgymppo_rlbot::dash_macro::restore(arena, released)
}

#[cfg(not(any(feature = "train", feature = "rlbot")))]
fn step_dash_enabled() -> bool {
    false
}
#[cfg(not(any(feature = "train", feature = "rlbot")))]
fn step_dash_release(_arena: &mut Arena) -> Vec<(usize, rlgymppo_utils::rlgym::rocketsim::CarControls)> {
    Vec::new()
}
#[cfg(not(any(feature = "train", feature = "rlbot")))]
fn step_dash_restore(_arena: &mut Arena, _released: &[(usize, rlgymppo_utils::rlgym::rocketsim::CarControls)]) {}

pub fn create_env(rewards: &RewardConfig, setters: &[WeightedSetter]) -> BotEnv {
    create_env_sized(rewards, setters, crate::obs::team_size())
}

/// TM1 mixed team sizes: per-arena cars per team, set once by the trainer
/// (`[team] mode_mix`). Empty = every arena uses [`crate::obs::team_size`].
static MODE_MIX: std::sync::OnceLock<Vec<(usize, f64)>> = std::sync::OnceLock::new();

/// Installs the mode mix as `(cars per team, share of EXPERIENCE)`. Arenas
/// are split in proportion to `share / cars per team`, so each mode gets
/// its share of the collected steps. Returns false if already set.
pub fn set_mode_mix(mix: &[(usize, f64)]) -> bool {
    let total: f64 = mix.iter().map(|&(k, p)| p / k as f64).sum();
    assert!(total > 0.0, "mode_mix: no positive share");
    let arenas: Vec<(usize, f64)> = mix
        .iter()
        .map(|&(k, p)| {
            assert!((1..=3).contains(&k), "mode_mix: team size {k}");
            (k, p / k as f64 / total)
        })
        .collect();
    MODE_MIX.set(arenas).is_ok()
}

/// Cars per team for game `id` under the mode mix: a low-discrepancy
/// (golden ratio) draw over the arena shares, so any block of games is
/// close to the mix. `None` id or no mix: [`crate::obs::team_size`].
#[must_use]
pub fn team_size_for_game(id: Option<usize>) -> usize {
    match (MODE_MIX.get(), id) {
        (Some(mix), Some(g)) if !mix.is_empty() => {
            let u = ((g as f64 + 0.5) * 0.618_033_988_749_895).fract();
            let mut acc = 0.0;
            for &(k, a) in mix {
                acc += a;
                if u < acc {
                    return k;
                }
            }
            mix.last().map_or(1, |m| m.0)
        }
        _ => crate::obs::team_size(),
    }
}

/// [`create_env`] for game `id` of a collector pool (mode mix aware).
#[must_use]
pub fn create_env_for_game(rewards: &RewardConfig, setters: &[WeightedSetter], id: Option<usize>) -> BotEnv {
    // V2k-e rev 7: the fixed drill slice (`[chain_dash] v2ke_drill_env_frac`; 0 = every game keeps the full mix, rev 6)
    let frac = rewards.chain_dash.v2ke_drill_env_frac;
    match id {
        Some(g) if frac > 0.0 => create_env_sized(rewards, &drill_slice_mix(setters, is_drill_env(g, frac)), team_size_for_game(id)),
        // V2k-e rev 8: without a slice the demo drills never run (they belong to the drill slice only)
        _ => {
            let mix: Vec<WeightedSetter> = setters.iter().filter(|s| !crate::demo_drill::is_demo_drill(s.kind.label())).cloned().collect();
            create_env_sized(rewards, &mix, team_size_for_game(id))
        }
    }
}

/// V2k-e rev 7: is collector game `id` one of the drill-slice games at fraction `frac`? True when an integer lies in (id frac - frac, id frac]:
/// ids 0, ~1/frac, ~2/frac, ... (0, 10, 20, ... at 0.10), so any pool of n >= 1 games has ceil(n frac) of them (at least one) and the
/// pick is deterministic (same games every run). The mode mix (`team_size_for_game`, golden-ratio draws) is independent of it, so the
/// drill games get the same 1v1 / 2v2 / 3v3 spread as the rest. False for `frac` <= 0.
#[must_use]
pub fn is_drill_env(id: usize, frac: f64) -> bool {
    let k = id as f64 * frac;
    frac > 0.0 && (k + 1e-9).floor() > (k - frac + 1e-9).floor()
}

/// V2k-e rev 7: the setter mix of a drill-slice game (`drill`): only the `chain_link_drill` entries, at weight 1 with no opponent / mode
/// overrides, so every episode is a drill (back to back, against whatever opponent the rollout has: self-play, past selves, TM13, ...).
/// Any other game: every entry but `chain_link_drill` (the rest keep their relative weights).
///
/// # Panics
/// If `drill` and `setters` has no `chain_link_drill` entry, or if it leaves a normal game with no entry.
#[must_use]
pub fn drill_slice_mix(setters: &[WeightedSetter], drill: bool) -> Vec<WeightedSetter> {
    let is_drill = |s: &WeightedSetter| crate::demo_drill::is_drill_setter(s.kind.label());
    let mix: Vec<WeightedSetter> = if drill {
        // V2k-e rev 8: the demo drills keep their own weight (relative to the link drill's 1) and are 0 in self-play
        // (SetterMix), so a self-play slice game is link-drill only
        setters
            .iter()
            .filter(|s| is_drill(s))
            .map(|s| {
                let w = if s.kind.label() == crate::chain_seed::LINK_DRILL { 1.0 } else { s.weight };
                WeightedSetter { weight: w, opp_weights: Default::default(), mode_weights: Default::default(), ..s.clone() }
            })
            .collect()
    } else {
        setters.iter().filter(|s| !is_drill(s)).cloned().collect()
    };
    assert!(!mix.is_empty(), "v2ke_drill_env_frac > 0: the {} games' mix is empty (needs a chain_link_drill entry and another setter)", if drill { "drill" } else { "normal" });
    mix
}

/// An arena with `per_team` cars per team.
#[must_use]
pub fn create_env_sized(rewards: &RewardConfig, setters: &[WeightedSetter], per_team: usize) -> BotEnv {
    let mut arena = Arena::new(GameMode::Soccar);
    // Blue, Orange, Blue, Orange...: cars 0 and 1 stay one blue and one
    // orange, as the 1v1 setters (replay, mirrors) expect.
    for _ in 0..per_team {
        arena.add_car(Team::Blue, CarBodyConfig::OCTANE);
        arena.add_car(Team::Orange, CarBodyConfig::OCTANE);
    }
    Env::new(
        arena,
        build_mix(setters),
        V2DefaultObs::default(),
        LookupNoMask::default(),
        rewards.build(),
        any_terminal![OnGoalCondition, GameEndedCondition<GAME_TICKS>, DrillEnd],
        BotTruncate::default(),
        SharedInfo::default(),
    )
}

#[cfg(test)]
mod tests {
    use super::create_env_sized;
    use rlgymppo_utils::rlgym::rocketsim::{Team, init};

    use crate::rewards::RewardConfig;
    use crate::setters::default_mix;

    /// A `GameState` of `env`'s arena at `tick` (no boost pads / events: the link drill reads only the cars).
    fn gs_at(env: &super::BotEnv, tick: u64) -> rlgymppo_utils::rlgym::GameState {
        rlgymppo_utils::rlgym::GameState {
            game_mode: rlgymppo_utils::rlgym::rocketsim::GameMode::Soccar,
            tick_count: tick,
            ball: *env.arena.get_ball_state(),
            cars: (0..env.arena.num_cars())
                .map(|i| {
                    let (a, b) = env.arena.get_car_info_and_state(i);
                    (*a, *b)
                })
                .collect(),
            boost_pads: Vec::new(),
            events: Vec::new(),
        }
    }

    /// V2k-e rev 4: the link-drill end rules run only in `chain_link_drill` episodes: after a `chain_seed` (or any other) setter
    /// a parked car never ends the episode; after `start_link_drill` the same parked car stalls 72 ticks after its spawn, and the
    /// next episode's `record_setter` clears the drill.
    #[test]
    fn link_drill_rules_only_in_drill_episodes() {
        use crate::setters::SetterLog;
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        let mut env = create_env_sized(&RewardConfig::default(), &default_mix(), 1);
        env.arena.reset_to_random_kickoff(Some(0));
        for _ in 0..60 {
            env.arena.step_tick();
        }
        assert!(env.arena.get_car_state(0).is_on_ground());
        let mut si = super::SharedInfo::from(7u64);
        si.record_setter("chain_seed", &["chain_seed"]);
        assert!((1..=200).all(|k| !si.link_drill_end(&gs_at(&env, k * 4)) && !si.link_drill_timed_out()), "normal play unaffected");
        si.start_link_drill(3.0, 2);
        let stop = (1..=200).find(|&k| si.link_drill_end(&gs_at(&env, k * 4)));
        assert_eq!(stop, Some(19), "spawn touchdown at tick 3, stall at tick 76 (>= 72 later)");
        assert_eq!(si.link_drill.as_ref().and_then(crate::chain_seed::LinkDrillMon::stop), Some(crate::chain_seed::DrillStop::Stall));
        si.record_setter("kickoff", &["kickoff"]);
        assert!(si.link_drill.is_none() && !si.link_drill_end(&gs_at(&env, 1000)));
    }

    /// V2k-e rev 6: the learner-only drill metric counts car 0 and car 1 in self-play, only the car off the frozen opponent's team
    /// otherwise (blue opponent -> car 1, orange -> car 0), and nothing when no seeded car learns.
    #[test]
    fn learner_drill_stall_share_skips_frozen_opponent() {
        use crate::chain_seed::DrillStop::{ReJump, Stall};
        assert_eq!(super::drill_learners(2, None), vec![true, true]);
        assert_eq!(super::drill_learners(2, Some(1)), vec![true, false]);
        assert_eq!(super::drill_learners(2, Some(0)), vec![false, true]);
        assert_eq!(super::drill_learners(1, Some(1)), vec![true]);
        let stops = [Some(ReJump), Some(Stall)];
        assert_eq!(super::learner_stall_share(&stops, &[true, true]), Some(0.5));
        assert_eq!(super::learner_stall_share(&stops, &super::drill_learners(2, Some(1))), Some(0.0), "frozen car 1's stall not counted");
        assert_eq!(super::learner_stall_share(&stops, &super::drill_learners(2, Some(0))), Some(1.0));
        assert_eq!(super::learner_stall_share(&[None, Some(Stall)], &[true, false]), Some(0.0), "timed-out learner = not stalled");
        assert_eq!(super::learner_stall_share(&stops, &[false, false]), None);
    }

    /// V2k-e rev 4: the drill setter spawns cars 0 / 1 AS-IS in a Titan `land` row (z, speed and up.z of one seed, heading at the
    /// ball) and starts the drill; `chain_seed` with the same seed pool starts none.
    #[test]
    fn link_drill_setter_spawns_seed_as_is() {
        use rlgymppo_utils::rlgym::StateSetter;
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        let mut env = create_env_sized(&RewardConfig::default(), &default_mix(), 1);
        let mut si = super::SharedInfo::from(11u64);
        let mut drill = crate::chain_seed::ChainSeed { slow_below: 1800.0, slow_weight: 3.0, timeout_s: 3.0, ..Default::default() };
        drill.apply(&mut env.arena, &mut si);
        assert!(si.link_drill.as_ref().is_some_and(|m| m.cars() == 2));
        let ball = env.arena.get_ball_state().pos;
        for i in 0..2 {
            let c = env.arena.get_car_state(i);
            let v = c.phys.vel.truncate().length();
            let hit = crate::chain_seed::link_seeds().iter().filter(|s| !s.pre).any(|s| {
                (s.z - c.phys.pos.z).abs() < 1e-3 && (s.vel.truncate().length() - v).abs() < 1e-2 && (s.vel.z - c.phys.vel.z).abs() < 1e-2
            });
            assert!(hit, "car {i}: z {} v {v} is a land seed as-is", c.phys.pos.z);
            let to_ball = (ball - c.phys.pos).truncate().normalize();
            assert!(c.phys.vel.truncate().normalize().dot(to_ball) > 0.999, "car {i} heads at the ball");
            assert!(!c.has_flipped && !c.has_jumped);
        }
        let mut si2 = super::SharedInfo::from(11u64);
        crate::chain_seed::ChainSeed::default().apply(&mut env.arena, &mut si2);
        assert!(si2.link_drill.is_none());
    }

    #[cfg(feature = "train")]
    mod dash_rules {
        use rlgymppo::dash_macro::wants_release;
        use rlgymppo_utils::rlgym::rocketsim::{CarControls, CarState};

        fn airborne() -> CarState {
            let mut s = CarState::default();
            s.phys.pos.z = 60.0;
            s.has_jumped = true;
            s.air_time_since_jump = 0.07;
            s.set_contact_flags(false, [false; 4]);
            s
        }
        fn dodge() -> CarControls {
            CarControls { jump: true, pitch: -1.0, ..CarControls::DEFAULT }
        }
        fn held() -> CarControls {
            CarControls { jump: true, ..CarControls::DEFAULT }
        }

        #[test]
        fn dash_macro_trigger_rules() {
            let st = airborne();
            assert!(wants_release(&held(), &dodge(), &st), "jump held, then forward dodge low: release");
            assert!(!wants_release(&CarControls::DEFAULT, &dodge(), &st), "jump not held: the press edge exists already");
            assert!(!wants_release(&held(), &CarControls { pitch: 1.0, ..dodge() }, &st), "nose-up (aerial) never");
            assert!(!wants_release(&held(), &held(), &st), "no direction = double jump / hold, not a dodge");
            assert!(wants_release(&held(), &CarControls { pitch: 0.0, yaw: 1.0, ..dodge() }, &st), "side dash");
            let mut high = st;
            high.phys.pos.z = 400.0;
            assert!(!wants_release(&held(), &dodge(), &high), "above MAX_Z");
            let mut used = st;
            used.has_flipped = true;
            assert!(!wants_release(&held(), &dodge(), &used), "flip used");
            let mut late = st;
            late.air_time_since_jump = 1.3;
            assert!(!wants_release(&held(), &dodge(), &late), "flip window over");
        }
    }

    /// V2 dash macro on a real arena: jump held for one 8-tick step, then "jump + forward" for the next. Without the
    /// macro the hold continues and the car never dodges; with it (1 released tick, 7 pressed) it front-flips.
    #[cfg(feature = "train")]
    #[test]
    fn dash_macro_turns_held_jump_into_a_dodge() {
        use rlgymppo::dash_macro;
        use rlgymppo_utils::rlgym::rocketsim::CarControls;
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        let run = |with_macro: bool| {
            let mut env = create_env_sized(&RewardConfig::default(), &default_mix(), 1);
            let a = &mut env.arena;
            a.reset_to_random_kickoff(Some(0));
            for _ in 0..60 {
                a.step_tick();
            }
            let jump = CarControls { jump: true, ..CarControls::DEFAULT };
            a.set_car_controls(0, jump);
            for _ in 0..8 {
                a.step_tick();
            }
            a.set_car_controls(0, CarControls { pitch: -1.0, throttle: 1.0, ..jump });
            let released = if with_macro { dash_macro::release(a) } else { Vec::new() };
            assert_eq!(released.len(), usize::from(with_macro), "trigger");
            a.step_tick();
            dash_macro::restore(a, &released);
            for _ in 0..7 {
                a.step_tick();
            }
            a.get_car_state(0).has_flipped
        };
        assert_eq!((run(false), run(true)), (false, true));
    }

    /// V2f: one Blue car on an arena whose RocketGPU windowed link trigger is armed for Blue (`mask` 1) or off (0),
    /// stepped like the trainer: `plan` = (controls, steps) held 8 ticks per step, the V2 1-tick release at each
    /// decision (`dash_macro::release`), the kernel trigger per tick. Returns per tick (z, has_flipped, has_jumped).
    #[cfg(feature = "train")]
    fn v2f_drive(
        mask: i32,
        init_car: &dyn Fn(&mut rlgymppo_utils::rlgym::rocketsim::CarState),
        plan: &[(rlgymppo_utils::rlgym::rocketsim::CarControls, usize)],
    ) -> Vec<(f32, bool, bool)> {
        v2f_drive_counts(mask, init_car, plan).0
    }

    /// [`v2f_drive`] plus the kernel's eval link counters `(trigger, raw)` at the end (`None` unless
    /// `INDOCOCO_V2E_CHAIN=1` makes `Arena::v2e_cars` download).
    #[cfg(feature = "train")]
    fn v2f_drive_counts(
        mask: i32,
        init_car: &dyn Fn(&mut rlgymppo_utils::rlgym::rocketsim::CarState),
        plan: &[(rlgymppo_utils::rlgym::rocketsim::CarControls, usize)],
    ) -> (Vec<(f32, bool, bool)>, Option<(u32, u32)>) {
        use rlgymppo::dash_macro;
        use rlgymppo_utils::rlgym::rocketsim::{Arena, CarBodyConfig, GameMode, Team, Vec3A};
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        Arena::v2f_set_link_teams(mask);
        let mut a = Arena::new(GameMode::Soccar);
        Arena::v2f_set_link_teams(-1);
        let c = a.add_car(Team::Blue, CarBodyConfig::OCTANE);
        a.sleep_ball();
        a.edit_ball_state(|b| b.phys.pos = Vec3A::new(3000.0, 4000.0, 93.0));
        a.edit_car_state_full(c, init_car);
        let mut out = Vec::new();
        for &(ctl, steps) in plan {
            for _ in 0..steps {
                a.set_car_controls(c, ctl);
                let released = dash_macro::release(&mut a);
                for k in 0..crate::consts::TICK_SKIP {
                    a.step_tick();
                    if k == 0 {
                        dash_macro::restore(&mut a, &released);
                    }
                    let st = a.get_car_state(c);
                    out.push((st.phys.pos.z, st.has_flipped, st.has_jumped));
                }
            }
        }
        (out, a.v2e_cars().first().map(|v| (v.v2f_links_trig, v.v2f_links_raw)))
    }

    /// Ticks where `has_flipped` rises (dodge starts), with z.
    #[cfg(feature = "train")]
    fn v2f_dodges(trace: &[(f32, bool, bool)]) -> Vec<(usize, f32)> {
        let mut prev = false;
        let mut d = Vec::new();
        for (t, &(z, flipped, _)) in trace.iter().enumerate() {
            if flipped && !prev {
                d.push((t, z));
            }
            prev = flipped;
        }
        d
    }

    #[cfg(feature = "train")]
    fn v2f_ground(s: &mut rlgymppo_utils::rlgym::rocketsim::CarState, speed: f32) {
        use rlgymppo_utils::rlgym::rocketsim::{Mat3A, Vec3A};
        s.phys.pos = Vec3A::new(0.0, -2000.0, 17.01);
        s.phys.rot_mat = Mat3A::from_rotation_z(std::f32::consts::FRAC_PI_2);
        s.phys.vel = Vec3A::new(0.0, speed, 0.0);
    }

    /// V2f windowed link trigger, the flips V2e's always-on trigger blocked. With no dash landing before them the car
    /// is never armed, so with the trigger on every trace equals the trigger-off (V2d) trace tick for tick, and:
    /// * kickoff flip: drive + boost, jump, then jump + forward -> one dodge;
    /// * front flip from flat ground (4 wheels down): jump + forward pressed on the ground jumps, held -> dodges;
    /// * half-flip: driving backward, jump, let go, jump + nose-up (backflip) -> one dodge.
    #[cfg(feature = "train")]
    #[test]
    fn v2f_unarmed_flips_are_raw() {
        use rlgymppo_utils::rlgym::rocketsim::{CarControls, Mat3A, Vec3A};
        let c = |jump: bool, pitch: f32, throttle: f32, boost: bool| CarControls { jump, pitch, throttle, boost, ..CarControls::DEFAULT };
        let kickoff_init = |s: &mut rlgymppo_utils::rlgym::rocketsim::CarState| {
            s.phys.pos = Vec3A::new(-256.0, -3840.0, 17.01);
            s.phys.rot_mat = Mat3A::from_rotation_z(std::f32::consts::FRAC_PI_2);
            s.phys.vel = Vec3A::ZERO;
            s.boost = 33.3;
        };
        let cases: Vec<(&str, Box<dyn Fn(&mut rlgymppo_utils::rlgym::rocketsim::CarState)>, Vec<(CarControls, usize)>)> = vec![
            ("kickoff flip", Box::new(kickoff_init), vec![(c(false, 0.0, 1.0, true), 6), (c(true, 0.0, 1.0, true), 1), (c(true, -1.0, 1.0, true), 1), (c(false, 0.0, 1.0, false), 12)]),
            ("front flip, 4 wheels down", Box::new(|s| v2f_ground(s, 600.0)), vec![(c(false, 0.0, 1.0, false), 4), (c(true, -1.0, 1.0, false), 2), (c(false, 0.0, 1.0, false), 12)]),
            ("half-flip", Box::new(|s| v2f_ground(s, -900.0)), vec![(c(false, 0.0, -1.0, false), 4), (c(true, 0.0, 0.0, false), 1), (c(false, 0.0, 0.0, false), 1), (c(true, 1.0, 0.0, false), 1), (c(false, -1.0, 0.0, false), 12)]),
        ];
        for (name, init_car, plan) in &cases {
            let on = v2f_drive(1, init_car.as_ref(), plan);
            let off = v2f_drive(0, init_car.as_ref(), plan);
            let d = v2f_dodges(&on);
            println!("V2F {name}: dodges {d:?}");
            assert_eq!(d.len(), 1, "{name}: one dodge with the trigger on: {d:?}");
            assert_eq!(on, off, "{name}: unarmed trigger must not change a tick");
        }
    }

    /// V2f inside an armed window: a front flip from a jump lands (a dash landing arms the car), then within 0.3 s
    /// * aerial dodge after a jump: jump, then jump + forward -> dodges (has_jumped + flip left passes through; V2e's
    ///   trigger dropped it);
    /// * (V2f2) jump + direction with 4 wheels down (no bounce) is delayed, never dropped: the car leaves the ground at
    ///   most `kV2fPressHoldTicks` = 2 ticks after the trigger-off car (V2f dropped it: no jump at all).
    #[cfg(feature = "train")]
    #[test]
    fn v2f_armed_window_aerial_dodge_and_flat_press_jumps() {
        use rlgymppo_utils::rlgym::rocketsim::CarControls;
        let c = |jump: bool, pitch: f32| CarControls { jump, pitch, throttle: 1.0, ..CarControls::DEFAULT };
        // entry flip: jump, jump + forward (V2 release -> dodge), then drive until it lands
        let entry = [(c(false, 0.0), 4), (c(true, 0.0), 1), (c(true, -1.0), 1)];
        let landed_at = |tr: &[(f32, bool, bool)]| tr.iter().enumerate().skip(48).find(|(_, s)| !s.1 && s.0 < 25.0).map(|(t, _)| t);
        let probe = v2f_drive(1, &|s| v2f_ground(s, 800.0), &[entry.as_slice(), &[(c(false, 0.0), 20)]].concat());
        let land = landed_at(&probe).expect("entry flip lands");
        // steps of driving after the entry so the next press starts right after the landing (window 36 ticks)
        let wait = (land + 1).div_ceil(8) - 6;
        let after = |tail: &[(CarControls, usize)]| [entry.as_slice(), &[(c(false, 0.0), wait)], tail].concat();
        let aerial = after(&[(c(true, 0.0), 1), (c(true, -1.0), 1), (c(false, 0.0), 8)]);
        let (on, n_aerial) = v2f_drive_counts(1, &|s| v2f_ground(s, 800.0), &aerial);
        let d = v2f_dodges(&on);
        println!("V2F aerial dodge in window: land {land} dodges {d:?}");
        assert_eq!(d.len(), 2, "entry flip + aerial dodge inside the window: {d:?}");
        assert!(d[1].0 > land && d[1].0 <= land + 36 + 16, "second dodge right after the landing: {d:?}");
        assert_eq!(on, v2f_drive(0, &|s| v2f_ground(s, 800.0), &aerial), "pass-through: same as the raw controls");
        // Eval link counters: a dodge after a jump (has_jumped, 0 wheels: Chiefs' t=2648 case) is not a link at all,
        // neither trigger nor raw, although the car is armed.
        if let Some(n) = n_aerial {
            assert_eq!(n, (0, 0), "jump then air dodge inside the window: no link of either kind");
        }
        // flat ground, armed: jump + forward with 4 wheels down waits <= 2 ticks for a bounce, then jumps raw
        let flat = after(&[(c(true, -1.0), 1), (c(false, 0.0), 2)]);
        let first_jump = |tr: &[(f32, bool, bool)]| tr.iter().enumerate().skip(land + 1).find(|(_, s)| s.2).map(|(t, _)| t);
        let (on, n_flat) = v2f_drive_counts(1, &|s| v2f_ground(s, 800.0), &flat);
        let off = v2f_drive(0, &|s| v2f_ground(s, 800.0), &flat);
        if let Some(n) = n_flat {
            assert_eq!(n, (0, 0), "the 2-tick fallback jumps from 4 wheels: not a link");
        }
        let (j_on, j_off) = (first_jump(&on), first_jump(&off));
        println!("V2F2 flat press in window: land {land} first jump tick on {j_on:?} off {j_off:?}");
        let (j_on, j_off) = (j_on.expect("armed flat press must jump (never dropped)"), j_off.expect("raw press jumps"));
        assert!(j_off <= land + 36, "the press is inside the window: land {land} jump {j_off}");
        assert!(j_on >= j_off && j_on - j_off <= 2, "delay <= 2 ticks: on {j_on} off {j_off}");
        let z_after = on[j_on + 8].0;
        assert!(z_after > 30.0, "left the ground: z {z_after} 8 ticks after the jump");
    }

    /// V2f2 chain link inside the window, on the RocketGPU kernel. A front flip from a jump lands (>= 3 wheels: a dash
    /// landing opens the 36-tick window); 3 ticks later the car is tipped onto 2 wheels (26 deg roll, +20 uu, standing
    /// in for a landing bounce) and from that tick the policy holds "jump + forward". With the trigger on the fresh
    /// press waits while the contacts still read 4 wheels, then presses on the rocking tick: one low link dodge (z < 40)
    /// inside the window. Off: the raw press is a plain ground jump, so no low dodge.
    #[cfg(feature = "train")]
    #[test]
    fn v2f_link_trigger_chain_link_in_window() {
        use rlgymppo_utils::rlgym::rocketsim::{Arena, CarBodyConfig, CarControls, GameMode, Mat3A, Team, Vec3A};
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        let run = |mask: i32, press_off: usize| -> (Option<usize>, Vec<(usize, f32)>, Option<(u32, u32)>) {
            Arena::v2f_set_link_teams(mask);
            let mut a = Arena::new(GameMode::Soccar);
            Arena::v2f_set_link_teams(-1);
            let c = a.add_car(Team::Blue, CarBodyConfig::OCTANE);
            a.sleep_ball();
            a.edit_ball_state(|b| b.phys.pos = Vec3A::new(3000.0, 4000.0, 93.0));
            a.edit_car_state_full(c, |s| v2f_ground(s, 800.0));
            let ctl = |jump: bool, pitch: f32| CarControls { jump, pitch, throttle: 1.0, ..CarControls::DEFAULT };
            let (mut land, mut dodges) = (None, Vec::new());
            let mut prev_flipped = false;
            for t in 0..260 {
                let held = match (t, land) {
                    (0..8, _) => ctl(true, 0.0),       // jump
                    (8..10, _) => ctl(false, 0.0),     // let go
                    (10..12, _) => ctl(true, -1.0),    // front flip
                    (_, Some(l)) if t >= l + press_off => ctl(true, -1.0),
                    _ => ctl(false, 0.0),
                };
                if land.is_some_and(|l| t == l + 3) {
                    a.edit_car_state_full(c, |s| {
                        let fwd = s.phys.rot_mat.x_axis;
                        s.phys.rot_mat = Mat3A::from_axis_angle(fwd.into(), 0.45) * s.phys.rot_mat;
                        s.phys.pos.z += 20.0;
                    });
                }
                a.set_car_controls(c, held);
                a.step_tick();
                let st = a.get_car_state(c);
                if st.has_flipped && !prev_flipped {
                    dodges.push((t, st.phys.pos.z));
                }
                prev_flipped = st.has_flipped;
                let wheels = st.wheels_with_contact().iter().filter(|w| w.is_some()).count();
                if land.is_none() && t > 40 && !dodges.is_empty() && wheels >= 3 && st.phys.pos.z < 25.0 {
                    land = Some(t + 1);
                }
            }
            // eval link counters (kernel, mod 256); only downloaded with INDOCOCO_V2E_CHAIN=1
            let counts = a.v2e_cars().first().map(|v| (v.v2f_links_trig, v.v2f_links_raw));
            (land, dodges, counts)
        };
        let (land_on, on, n_on) = run(1, 3);
        let (land_off, off, n_off) = run(0, 3);
        println!("V2F_LINK land on {land_on:?} off {land_off:?} dodges on={on:?} off={off:?}");
        let l = land_on.expect("entry flip lands");
        assert_eq!(land_on, land_off, "same entry");
        let link = |d: &[(usize, f32)]| d.iter().filter(|&&(t, z)| t >= l && t < l + 36 && z < 40.0).count();
        assert_eq!(link(&on), 1, "trigger on: one low link inside the window: {on:?}");
        assert_eq!(link(&off), 0, "trigger off: no low link: {off:?}");
        // V2f2 eval link counters (trigger-released vs raw pass-through), when the kernel downloads them
        // (INDOCOCO_V2E_CHAIN=1): the delayed press is a trigger link; the trigger-off press is a plain jump (no link).
        if let (Some(n_on), Some(n_off)) = (n_on, n_off) {
            println!("V2F2 link counters (trig, raw): delayed press on {n_on:?} off {n_off:?}");
            assert_eq!(n_on, (1, 0), "delayed press released at < 3 wheels = one trigger link");
            assert_eq!(n_off, (0, 0), "raw press from 4 wheels is not a link");
            // The car is already rocking when the press starts (l + 4): it goes straight through, armed or not = raw.
            let ((_, on4, c_on), (_, off4, c_off)) = (run(1, 4), run(0, 4));
            println!("V2F2 link counters (trig, raw): straight-through press on {c_on:?} off {c_off:?}; dodges on={on4:?} off={off4:?}");
            assert_eq!(c_on, Some((0, 1)), "armed, already link-ready: raw pass-through link");
            assert_eq!(c_off, Some((0, 1)), "unarmed: the same press is a raw link");
        }
    }

    /// V2f2 "never drop", on the RocketGPU kernel stepped like the trainer (8-tick steps, V2 1-tick release): a
    /// pseudo-random mix of jumps, dashes and jump + direction presses on flat ground. Every step where an armed tick
    /// applied jump 0 to a host jump 1 must apply a jump rising edge later in the same step, and no step ends on such a
    /// tick. The wait path must actually run (some zeroed ticks, all inside the first 4 ticks of a step).
    /// Needs `INDOCOCO_V2E_CHAIN=1` (like `v2e::tests`), otherwise it skips.
    #[cfg(feature = "train")]
    #[test]
    fn v2f2_armed_press_never_ends_a_step_zeroed() {
        use rlgymppo::dash_macro;
        // Run: `INDOCOCO_V2E_CHAIN=1 cargo test --release --features cuda --lib v2f2_ -- --nocapture`
        if !(crate::v2e::v2e_obs() || crate::v2e::v2e_chain()) {
            eprintln!("skipped: set INDOCOCO_V2E_CHAIN=1 (Arena::v2e_cars only downloads with it)");
            return;
        }
        use rlgymppo_utils::rlgym::rocketsim::{Arena, CarBodyConfig, CarControls, GameMode, Team, Vec3A};
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        Arena::v2f_set_link_teams(1);
        let mut a = Arena::new(GameMode::Soccar);
        Arena::v2f_set_link_teams(-1);
        let c = a.add_car(Team::Blue, CarBodyConfig::OCTANE);
        a.sleep_ball();
        a.edit_ball_state(|b| b.phys.pos = Vec3A::new(3000.0, 4000.0, 93.0));
        let ctl = |jump: bool, pitch: f32, roll: f32| CarControls { jump, pitch, roll, throttle: 1.0, ..CarControls::DEFAULT };
        let menu = [ctl(false, 0.0, 0.0), ctl(true, 0.0, 0.0), ctl(true, -1.0, 0.0), ctl(true, -1.0, 1.0), ctl(true, 0.0, -1.0), ctl(false, 0.0, 0.0)];
        let mut seed: u64 = 0x5eed;
        let (mut zeroed, mut armed_presses, mut bad) = (0usize, 0usize, Vec::new());
        for step in 0..1200 {
            if step % 60 == 0 {
                a.edit_car_state_full(c, |s| v2f_ground(s, 900.0));
            }
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            a.set_car_controls(c, menu[(seed >> 33) as usize % menu.len()]);
            let released = dash_macro::release(&mut a);
            let (mut pending, mut last_zero) = (false, None);
            for k in 0..crate::consts::TICK_SKIP {
                let host = a.get_car_controls(c).jump;
                let pre = a.v2e_cars()[0];
                a.step_tick();
                if k == 0 {
                    dash_macro::restore(&mut a, &released);
                }
                let post = a.v2e_cars()[0];
                let applied = post.v2f_applied_jump != 0;
                let armed_press = post.v2f_armed_press_seq == pre.seq + 1;
                armed_presses += usize::from(armed_press);
                if host && !applied && armed_press {
                    zeroed += 1;
                    pending = true;
                    last_zero = Some(k);
                    assert!(k < 4, "step {step}: a wait at tick {k} (host presses start on tick 0 or 1)");
                }
                if applied && pre.v2f_applied_jump == 0 {
                    pending = false;
                }
            }
            if pending {
                bad.push((step, last_zero));
            }
        }
        println!("V2F2 never-drop: armed press ticks {armed_presses}, zeroed (waiting) ticks {zeroed}, bad steps {bad:?}");
        assert!(armed_presses > 20 && zeroed > 0, "the armed wait path must run: {armed_presses} armed, {zeroed} zeroed");
        assert!(bad.is_empty(), "steps ending with a zeroed armed press and no jump edge after it: {bad:?}");
    }

    /// `create_env_sized` adds cars Blue, Orange, Blue, Orange, … so
    /// `team_setters::attack_sign(idx)` (sign from `idx % 2`) matches the
    /// arena team. A future `add_car` order change would silently put
    /// support cars on the wrong side.
    #[test]
    fn env_car_order_alternates() {
        init(
            concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"),
            true,
        )
        .expect("collision meshes");
        let rewards = RewardConfig::default();
        let mix = default_mix();
        for per_team in 1..=3 {
            let env = create_env_sized(&rewards, &mix, per_team);
            let n = env.arena.num_cars();
            assert_eq!(n, per_team * 2, "per_team={per_team}");
            for idx in 0..n {
                let want = if idx % 2 == 0 { Team::Blue } else { Team::Orange };
                assert_eq!(
                    env.arena.get_car_info(idx).team,
                    want,
                    "car {idx} team (per_team={per_team})"
                );
            }
        }
    }
}


/// V2k-e rev 7 tests: the fixed drill slice, its metrics, and the air-start survey (ignored).
#[cfg(test)]
mod rev7_tests {
    use rlgymppo_utils::rlgym::rocketsim::{Arena, CarBodyConfig, CarControls, CarState, GameMode, Team, Vec3A, init};
    use rlgymppo_utils::rlgym::{GameState, StateSetter};

    use super::{create_env_for_game, drill_slice_mix, is_drill_env, learner_link_rate};
    use crate::chain_seed::{LINK_DRILL, LinkSeed, link_seed_car, link_seeds};
    use crate::rewards::RewardConfig;
    use crate::rewards::chain_dash::{ChainDashTracker, TickSample};
    use crate::setters::WeightedSetter;
    use crate::state::StateView;

    fn train_mix() -> Vec<WeightedSetter> {
        #[derive(serde::Deserialize)]
        struct Mix {
            state_setters: Vec<WeightedSetter>,
        }
        let m: Mix = toml::from_str(include_str!("../experiments/train_v2ke_ts4.toml")).expect("parse");
        m.state_setters
    }

    /// The slice picks ids 0, 10, 20, ... at 0.10 (ceil(n / 10) of any n games, at least one), nothing at 0, every game at 1.
    #[test]
    fn drill_env_ids_are_a_fixed_tenth() {
        let ids = |n: usize, f: f64| (0..n).filter(|&g| is_drill_env(g, f)).collect::<Vec<_>>();
        assert_eq!(ids(35, 0.10), vec![0, 10, 20, 30]);
        for n in [1usize, 7, 64, 256, 1000, 2048] {
            let k = ids(n, 0.10).len();
            assert_eq!(k, n.div_ceil(10), "{n} games -> {k} drill games");
        }
        assert!(ids(100, 0.0).is_empty());
        assert_eq!(ids(9, 1.0).len(), 9);
        assert_eq!(ids(100, 0.25).len(), 25);
    }

    /// Drill games: only the chain_link_drill entry, weight 1, no overrides (always drawn, any opponent / mode). Other games: every entry
    /// but the drill, weights untouched. And create_env_for_game builds a drill game whose episodes are all drills (frac 0: rev 6 mix).
    #[test]
    fn drill_slice_mix_splits_the_train_mix() {
        let all = train_mix();
        let d = drill_slice_mix(&all, true);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].kind.label(), LINK_DRILL);
        assert!(d[0].weight == 1.0 && d[0].opp_weights.is_empty() && d[0].mode_weights.is_empty());
        let n = drill_slice_mix(&all, false);
        assert_eq!(n.len(), all.len() - 1);
        assert!(n.iter().all(|s| s.kind.label() != LINK_DRILL));
        assert_eq!(n, all.iter().filter(|s| s.kind.label() != LINK_DRILL).cloned().collect::<Vec<_>>());
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        let mut r = RewardConfig::default();
        r.chain_dash.v2ke_drill_env_frac = 0.10;
        // shortcut: env build on the drill + chain_seed entries only (galactus_drill needs a run's drill_bank dir)
        let small: Vec<WeightedSetter> = all.iter().filter(|s| [LINK_DRILL, "chain_seed"].contains(&s.kind.label())).cloned().collect();
        for (id, want) in [(Some(0usize), true), (Some(3), false), (Some(19), false), (Some(20), true)] {
            let mut env = create_env_for_game(&r, &small, id);
            for _ in 0..20 {
                let mut si = super::SharedInfo::from(5u64);
                env.state_setter.apply(&mut env.arena, &mut si);
                assert_eq!(si.setter() == LINK_DRILL, want, "game {id:?}");
                if !want {
                    break;
                }
            }
        }
        // drill games against a frozen opponent too (overrides cleared): weight 1 for every opponent / mode
        assert_eq!(d[0].effective_weight(3, Some("TM13")), 1.0);
        assert_eq!(d[0].effective_weight(2, Some("past")), 1.0);
    }

    fn train_mix8() -> Vec<WeightedSetter> {
        #[derive(serde::Deserialize)]
        struct Mix {
            state_setters: Vec<WeightedSetter>,
        }
        let m: Mix = toml::from_str(include_str!("../experiments/train_v2ke8_ts4.toml")).expect("parse");
        m.state_setters
    }

    /// V2k-e rev 8 slice: a drill game draws link 1 : defense 0.125 : offense 0.125 against a frozen opponent (link 0.8 of the slice
    /// = 0.10 of games at frac 0.125, as rev 7) and the link drill only in self-play; normal games never draw a drill; without a slice
    /// (frac 0) the demo drills are dropped too.
    #[test]
    fn v2ke8_slice_mix_self_play_is_link_drill_only() {
        use crate::demo_drill::{DEFENSE, OFFENSE};
        let all = train_mix8();
        let d = drill_slice_mix(&all, true);
        let labels: Vec<&str> = d.iter().map(|s| s.kind.label()).collect();
        assert_eq!(labels, vec![LINK_DRILL, DEFENSE, OFFENSE]);
        let tot = |opp: Option<&str>, m: usize| d.iter().map(|s| s.effective_weight(m, opp)).sum::<f32>();
        for m in 1..=3 {
            assert_eq!(d[0].effective_weight(m, None) / tot(None, m), 1.0, "self-play: link only");
            for o in ["TM13", "past", "TM3_final"] {
                assert!((d[0].effective_weight(m, Some(o)) / tot(Some(o), m) - 0.8).abs() < 1e-6);
                assert!((d[1].effective_weight(m, Some(o)) / tot(Some(o), m) - 0.1).abs() < 1e-6);
            }
        }
        // link drill games = 0.125 x 0.8 = 0.10 of games vs a frozen opponent
        assert!((0.125f32 * 0.8 - 0.10).abs() < 1e-7);
        let n = drill_slice_mix(&all, false);
        assert!(n.iter().all(|s| !crate::demo_drill::is_drill_setter(s.kind.label())));
        assert_eq!(n.len(), all.len() - 3);
        // the built mix: no drill games ever draw a demo drill in self-play
        let mix = crate::setters::build_mix::<super::SharedInfo>(&d);
        for m in 1..=3 {
            let sh = mix.shares(m, None);
            assert!(sh.iter().all(|(l, w)| *l == LINK_DRILL || *w == 0.0), "{sh:?}");
            let sh = mix.shares(m, Some("TM13"));
            assert!(sh.iter().any(|(l, w)| *l == DEFENSE && (*w - 0.1).abs() < 1e-6));
        }
        // frac 0: dropped (the drills belong to the slice)
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        let small: Vec<WeightedSetter> = all.iter().filter(|s| [DEFENSE, OFFENSE, "chain_seed"].contains(&s.kind.label())).cloned().collect();
        let mut env = create_env_for_game(&RewardConfig::default(), &small, Some(0));
        for _ in 0..50 {
            let mut si = super::SharedInfo::from(5u64);
            env.state_setter.apply(&mut env.arena, &mut si);
            assert_eq!(si.setter(), "chain_seed");
        }
    }

    /// V2k-e rev 8: a demo drill's demo (or timeout) truncates through BotTruncate and is never terminal (DrillEnd); the next
    /// episode's record_setter clears it; the drill pay rides drill_bonus.
    #[test]
    fn demo_drill_end_is_a_truncation() {
        use crate::demo_drill::{DemoDefenseDrill, DemoEp, End};
        use crate::setters::SetterLog;
        use rlgymppo_utils::rlgym::{Terminal, Truncate};
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        let env = super::create_env_sized(&RewardConfig::default(), &crate::setters::default_mix(), 1);
        let gs = GameState {
            game_mode: GameMode::Soccar,
            tick_count: 100,
            ball: *env.arena.get_ball_state(),
            cars: (0..env.arena.num_cars()).map(|i| { let (a, b) = env.arena.get_car_info_and_state(i); (*a, *b) }).collect(),
            boost_pads: Vec::new(),
            events: Vec::new(),
        };
        let mut si = super::SharedInfo::from(3u64);
        si.record_setter(crate::demo_drill::DEFENSE, &[crate::demo_drill::DEFENSE]);
        si.start_demo_drill(DemoEp::defense(&DemoDefenseDrill::default(), 0, 1, 0, 1));
        let mut tr = super::BotTruncate::default();
        let mut te = super::DrillEnd;
        tr.reset(&gs, &mut si);
        assert!(!tr.should_truncate(&gs, &mut si) && !te.is_terminal(&gs, &mut si), "running");
        let mut demoed = gs.clone();
        demoed.cars[0].1.is_demoed = true;
        demoed.cars[0].1.demo_respawn_timer = 3.0;
        rlgymppo_utils::rlgym::SharedInfoProvider::update(&mut si, &demoed);
        assert_eq!(si.demo_drill().and_then(|d| d.end), Some(End::Demoed));
        assert!(tr.should_truncate(&demoed, &mut si), "demo -> truncated");
        assert!(!te.is_terminal(&demoed, &mut si), "never terminal");
        assert_eq!(crate::env::TickResets::drill_bonus(&si)[0], -120.0);
        si.record_setter("kickoff", &["kickoff"]);
        assert!(si.demo_drill().is_none() && !tr.should_truncate(&gs, &mut si));
    }

    /// Learner link rate counts only the learning cars; LinkDrillMon marks a dodge that touches down on the floor without a re-jump.
    #[test]
    fn learner_link_rate_counts_learners_and_landed_dodges() {
        assert_eq!(learner_link_rate(&[true, false], &[true, true]), Some(0.5));
        assert_eq!(learner_link_rate(&[true, false], &[false, true]), Some(0.0));
        assert_eq!(learner_link_rate(&[true, false], &[false, false]), None);
        use crate::chain_seed::{DrillTick, LinkDrillMon};
        let tick = |t: u64, f: bool, j: bool, floor: bool| DrillTick { tick: t, has_flipped: f, is_jumping: j, on_floor: floor };
        // car 0: dodge at tick 5, airborne, lands at 20 -> linked; car 1: parks -> not linked
        let mut m = LinkDrillMon::new(3.0, 2);
        let c0: Vec<DrillTick> = (1..=24).map(|t| tick(t, t >= 5, false, t < 5 || t >= 20)).collect();
        let c1: Vec<DrillTick> = (1..=24).map(|t| tick(t, false, false, true)).collect();
        for k in 0..6 {
            m.step(&[c0[k * 4..k * 4 + 4].to_vec(), c1[k * 4..k * 4 + 4].to_vec()]);
        }
        assert_eq!(m.car_linked(), vec![true, false]);
        // a plain re-jump landing is not a link
        let mut r = LinkDrillMon::new(3.0, 1);
        let j: Vec<DrillTick> = (1..=24).map(|t| tick(t, false, (5..12).contains(&t), t < 5 || t >= 20)).collect();
        for k in 0..6 {
            r.step(&[j[k * 4..k * 4 + 4].to_vec()]);
        }
        assert_eq!(r.car_linked(), vec![false]);
    }

    fn sample(tick: u64, c: &CarState) -> TickSample {
        let w = c.num_wheels_in_contact() as u8;
        let low = c.phys.pos.z < 60.0;
        let rot = c.phys.rot_mat;
        let v = c.phys.vel;
        TickSample {
            tick,
            has_flipped: c.has_flipped,
            flip_time: f64::from(c.flip_time),
            on_ground: w >= 3,
            on_floor: w >= 3 && low,
            hspeed: f64::from((v.x * v.x + v.y * v.y).sqrt()),
            forward_speed: f64::from(v.dot(rot.x_axis)),
            boost: f64::from(c.boost),
            demoed: c.is_demoed,
            floor_pose: w >= 1 && low,
            floor_wheels: if low { w } else { 0 },
            pos_z: f64::from(c.phys.pos.z),
            up_z: f64::from(rot.z_axis.z),
            right_z: f64::from(rot.y_axis.z),
            roll_rate: f64::from(c.phys.ang_vel.dot(rot.x_axis)),
            yaw_slip_deg: 0.0,
            is_jumping: c.is_jumping,
        }
    }
    fn gs(a: &Arena) -> GameState {
        GameState {
            game_mode: GameMode::Soccar,
            tick_count: a.tick_count(),
            ball: *a.get_ball_state(),
            cars: (0..a.num_cars())
                .map(|i| {
                    let (x, y) = a.get_car_info_and_state(i);
                    (*x, *y)
                })
                .collect(),
            boost_pads: Vec::new(),
            events: Vec::new(),
        }
    }
    fn arena(s: &LinkSeed) -> Arena {
        let mut a = Arena::new(GameMode::Soccar);
        a.add_car(Team::Blue, CarBodyConfig::OCTANE);
        a.reset_to_random_kickoff(Some(0));
        a.set_ball_state(crate::setters::ball_at(Vec3A::new(3000.0, 4000.0, 93.0), Vec3A::ZERO));
        let dir = Vec3A::new(s.vel.x, s.vel.y, 0.0).normalize_or_zero();
        a.set_car_state_full(0, link_seed_car(s, Vec3A::new(0.0, -1000.0, 0.0) - dir * 1500.0, dir, 50.0));
        a
    }
    /// One dodge press (the seed's Titan dodge direction, else forward) at decision `at` (4 ticks each), the chain tracker armed at the
    /// current state as the drill arms it; returns (flipped, links counted, summed link pay) over 40 decisions through the real link rules.
    fn press(a: &mut Arena, s: &LinkSeed, p: &crate::rewards::chain_dash::ChainDashParams, at: usize) -> (bool, u32, f64) {
        let mut rw = ChainDashTracker::new(p.clone());
        let v0 = StateView::from_game_state(&gs(a));
        rw.reset(&v0);
        rw.arm_seed(0, &v0);
        let (pitch, yaw) = if s.dodge_pitch == 0.0 && s.dodge_roll == 0.0 { (-1.0, 0.0) } else { (s.dodge_pitch, s.dodge_roll) };
        let (mut flipped, mut n, mut pay) = (false, 0u32, 0.0);
        for dec in 0..40 {
            let ctl = CarControls { throttle: 1.0, jump: dec == at, pitch: if dec == at { pitch } else { 0.0 }, yaw: if dec == at { yaw } else { 0.0 }, ..CarControls::DEFAULT };
            a.set_car_controls(0, ctl);
            let mut smp = Vec::new();
            for _ in 0..4 {
                a.step_tick();
                let c = *a.get_car_state(0);
                flipped |= c.has_flipped;
                smp.push(sample(a.tick_count(), &c));
            }
            let mut st = gs(a);
            st.cars[0].1.controls = ctl;
            for x in rw.step_v2e(&StateView::from_game_state(&st), &[smp]) {
                n += x.link_n;
                pay += x.links;
            }
        }
        (flipped, n, pay)
    }

    /// V2k-e rev 7 air-start survey (run: cargo test --lib air_start_survey -- --ignored --nocapture). On every Titan link row with the
    /// v2ke_ts4 reward params, 2026-12-14 (CPU RocketGPU):
    /// * land / pre row, press at decision 0: 1488 / 1488 flip straight from the 2-wheel pose (no jump needed), 1488 count as link 1,
    ///   paid (gain >= 200 uu/s) 112 land / 359 pre.
    /// * scripted jump of 3-6 ticks from the land pose: 0 valid handoffs (the press with < 3 wheels down is an air double jump: flip gone).
    /// * settle onto 3+ wheels first, then jump 3 / 4 / 5 / 6 ticks: 3 / 9 / 95 / 632 valid airborne handoffs (flip kept); the dodge
    ///   flips in all of them, but 0 count as a link (a link's dodge needs a floor wheel), so 0 paid. So rev 7 ships land starts only.
    #[test]
    #[ignore]
    fn air_start_survey() {
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("meshes");
        let e = RewardConfig::from_file(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/experiments/v2ke_ts4.toml"))).unwrap();
        let p = e.chain_dash;
        let seeds = link_seeds();
        for (label, pre) in [("land", false), ("pre", true)] {
            let (mut tot, mut fl, mut ln, mut paid) = (0, 0, 0, 0);
            for s in seeds.iter().filter(|s| s.pre == pre) {
                let mut a = arena(s);
                let (f, n, pay) = press(&mut a, s, &p, 0);
                tot += 1;
                fl += usize::from(f);
                ln += usize::from(n > 0);
                paid += usize::from(pay > 0.0);
            }
            println!("SURVEY {label} press@0: n={tot} flipped={fl} link={ln} paid={paid}");
        }
        for settle in [false, true] {
            for k in [3u32, 4, 5, 6] {
                let (mut tot, mut valid, mut fl, mut ln, mut paid) = (0, 0, 0, 0, 0);
                for s in seeds.iter().filter(|s| !s.pre) {
                    let mut a = arena(s);
                    let mut t = 0;
                    while settle && !a.get_car_state(0).is_on_ground() && t < 120 {
                        a.set_car_controls(0, CarControls { throttle: 1.0, ..CarControls::DEFAULT });
                        a.step_tick();
                        t += 1;
                    }
                    for t in 0..=k {
                        a.set_car_controls(0, CarControls { throttle: 1.0, jump: t < k, ..CarControls::DEFAULT });
                        a.step_tick();
                    }
                    let c = *a.get_car_state(0);
                    let ok = !c.is_on_ground() && c.num_wheels_in_contact() == 0 && c.has_jumped && !c.has_flipped && !c.has_double_jumped && c.air_time_since_jump < 1.0;
                    tot += 1;
                    valid += usize::from(ok);
                    if ok {
                        let (f, n, pay) = press(&mut a, s, &p, 0);
                        fl += usize::from(f);
                        ln += usize::from(n > 0);
                        paid += usize::from(pay > 0.0);
                    }
                }
                println!("SURVEY air settle={settle} jump{k}: n={tot} valid={valid} flipped={fl} link={ln} paid={paid}");
            }
        }
    }
}
