//! V2k-e rev 8 demo drills (Gene 2026-12-15, Emmett = pay, Chiefs = replay data): two setter kinds that run only inside the
//! drill env slice (`[chain_dash] v2ke_drill_env_frac`, [`crate::env::drill_slice_mix`]) and only in frozen-opponent rollouts
//! ([`crate::setters::SetterMix`] weights them 0 in self-play, so self-play slice games stay link-drill only).
//!
//! The scripted car is always car `opp_team` (0 = blue, 1 = orange), the car the frozen opponent drives, never a learner. Its
//! controls are overwritten each decision in the env's `pre_physics` hook (after the env set the frozen policy's controls), the
//! same hook the V2g Galactus port uses. If the rollout's opponent changes mid-episode (or becomes self-play), scripting stops
//! at once and the episode ends as a truncation (`End::OppChanged`), so a learner's recorded action is never overridden.
//!
//! * `demo_defense_drill`: a chaser (scripted, 100 boost) comes at our car. Starts: `seed_share` of Chiefs' Galactus demo seeds
//!   (`assets/demo_drill/demo_defense_seeds.csv`, 37 real demos on us x 1.0 / 1.5 / 2.0 / 3.0 s before the hit) with his variance,
//!   else synthetic (chaser 1600-2300 uu/s, gap = speed x U[1, 3] s in 1500-5000 uu, our car grounded 0-1800 uu/s, any boost).
//!   Pay (drill only, through the `drill_bonus` channel, raw reward units): `demoed_pay` (-120) when our car is demoed (ends the
//!   episode, truncation); `survive_pay` (+30) once, only after a real threat window (chaser supersonic and time to contact
//!   < `threat_ttc_s`) that closes (gap opens or `threat_hold_s` passes) without a demo. Nothing pays for jumping; jump-press and
//!   airborne rates inside the threat window are logged so they can be watched.
//! * `demo_offense_drill`: our car starts at rest (< 50 uu/s) at T0, driving 1000-1500 uu/s at T1+ (Emmett's review); a target
//!   (scripted opponent car) at a tier-dependent distance.
//!   Pay `demo_pay` + `speed_pay` x (1 - t / timeout) once on the demo (ends the episode, truncation). Tiers T0 .. T4 are global
//!   ([`offense_tier`]): promote at >= `promote` demo rate over the last `window` episodes of the current tier, demote below
//!   `demote`.
//!
//! Ends: a demo (either drill) or the timeout is a truncation (`BotTruncate`), a goal stays terminal (`OnGoalCondition`).

use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rlgymppo_utils::rlgym::rocketsim::{Arena, BallState, CarControls, CarState, Mat3A, Vec3A};
use rlgymppo_utils::rlgym::{GameState, StateSetter};
use rlgymppo_utils::shared_info::SharedInfoRng;
use serde::Deserialize;

use crate::galactus_drill::{Frame, quat_mat};
use crate::setters::{SetterLog, face_xy, range, with_current_opponent};

/// Setter labels (the `kind` keys).
pub const DEFENSE: &str = "demo_defense_drill";
pub const OFFENSE: &str = "demo_offense_drill";

const TICK_HZ: f32 = 120.0;
const CAR_Z: f32 = 17.0;
/// Field box the drills place cars in (inside the walls / goal lines).
const FIELD_X: f32 = 3800.0;
const FIELD_Y: f32 = 4800.0;
/// Last offense tier (T5 = Titan's low-boost standstill demos, the end target).
pub const MAX_TIER: usize = 5;
/// One T5 seed: Titan's low-boost standstill -> chain -> demo run (replay-analysis/demo_drills/titan_demo_offense_qualified.csv;
/// < 8 boost used, 5-14 links). `dist` = straight line from the standstill to the demo spot (uu), `bearing` = that spot off
/// Titan's nose at the standstill (rad, None = any bearing; mirrored left / right at random), `time_s` = standstill -> demo (s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct T5Seed {
    pub dist: f32,
    pub bearing: Option<f32>,
    pub time_s: f32,
}

impl T5Seed {
    /// Straight-line speed Titan made good (dist / time), the jittered draws' timeout scale.
    #[must_use]
    pub fn v_eff(&self) -> f32 {
        self.dist / self.time_s.max(1e-3)
    }
}

/// Chiefs' T5 seed geometry (assets/demo_drill/t5_seed_geometry.csv = replay-analysis/demo_drills/t5_seed_geometry.csv): G1-91def663
/// @16.98 s, G2-f03b77cb @39.89 s, G4-5276fce7 @82.61 s. dist = straight_dist_ss_to_victim_at_hit (Titan's standstill spot -> the
/// victim at the hit: 1097.5 / 6991.7 / 4983.6 uu), bearing = bearing_rel_titan_heading_deg (+160.5 / -87.9 / -154.6 deg off Titan's
/// heading at the standstill end), time_s = titan_elapsed_s (2.601 / 4.634 / 4.366 s). Not path length, not Titan's own hit spot.
const T5_SEEDS_CSV: &str = include_str!("../assets/demo_drill/t5_seed_geometry.csv");

/// Parses Chiefs' seed geometry csv (header-matched columns).
pub fn parse_t5_seeds(text: &str) -> Result<Vec<T5Seed>, String> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let head = csv_split(lines.next().ok_or("empty T5 seed csv")?);
    let col = |n: &str| head.iter().position(|h| h.trim() == n).ok_or(format!("T5 seed csv: no column {n}"));
    let (d, b, t) = (col("straight_dist_ss_to_victim_at_hit")?, col("bearing_rel_titan_heading_deg")?, col("titan_elapsed_s")?);
    lines
        .map(|l| {
            let f = csv_split(l);
            let num = |i: usize| f.get(i).and_then(|x| x.trim().parse::<f32>().ok()).ok_or(format!("T5 seed csv row: {l}"));
            Ok(T5Seed { dist: num(d)?, bearing: Some(num(b)?.to_radians()), time_s: num(t)? })
        })
        .collect()
}

/// The T5 seeds (parsed once; a bad bundled csv is a build bug, so it panics).
#[must_use]
pub fn t5_seeds() -> &'static [T5Seed] {
    static S: OnceLock<Vec<T5Seed>> = OnceLock::new();
    S.get_or_init(|| {
        let s = parse_t5_seeds(T5_SEEDS_CSV).expect("assets/demo_drill/t5_seed_geometry.csv");
        assert!(!s.is_empty() && s.iter().all(|x| x.dist > 0.0 && x.time_s > 0.0), "T5 seeds: {s:?}");
        s
    })
}
/// T5 uniform draws: U[max(T5_UNIFORM_LO_MIN, min seed), max seed] (parked target).
pub const T5_UNIFORM_LO_MIN: f32 = 1800.0;

/// One offense start: our car, the target, the distance and this draw's timeout.
#[derive(Clone, Copy, Debug)]
pub struct OffenseStart {
    pub our: CarState,
    pub target: CarState,
    pub d: f32,
    pub timeout: f32,
}

/// Is `label` one of the two demo drills?
#[must_use]
pub fn is_demo_drill(label: &str) -> bool {
    label == DEFENSE || label == OFFENSE
}

/// V2k-e rev 8: any drill-slice setter (link drill or a demo drill): kept out of the share limiter and the V2e regulator.
#[must_use]
pub fn is_drill_setter(label: &str) -> bool {
    label == crate::chain_seed::LINK_DRILL || is_demo_drill(label)
}

/// The car the frozen opponent drives this rollout (0 or 1, as `env::drill_learners`), `None` in self-play.
#[must_use]
pub fn scripted_team() -> Option<usize> {
    with_current_opponent(|o| o.map(|(_, t)| t.min(1)))
}

/// Scripted chaser knobs (defense).
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Chaser {
    /// Aim lead: target pos + vel x tau, tau ~ U[lo, hi] s per episode.
    pub tau_s: [f32; 2],
    /// Lateral aim offset (uu, ~U[-x, x] per episode), faded to 0 inside `lateral_fade` uu so the chaser can still connect.
    /// shortcut: a constant 150 uu offset (> the Octane half width) would never connect; fade distance is a guess, tune from
    /// DemoDrill/defense demoed rate.
    pub lateral: f32,
    pub lateral_fade: f32,
    /// Reaction delay in decisions (uniform 0 ..= max): the chaser steers on the target's state that many decisions old.
    pub max_delay: usize,
    /// Steer = clamp(gain x heading error (rad)), changed by at most `steer_rate` per decision.
    pub steer_gain: f32,
    pub steer_rate: f32,
    /// Boost while the heading error is under this (deg).
    pub boost_cone_deg: f32,
}

impl Default for Chaser {
    fn default() -> Self {
        Self { tau_s: [0.0, 0.6], lateral: 150.0, lateral_fade: 1500.0, max_delay: 3, steer_gain: 3.0, steer_rate: 0.5, boost_cone_deg: 20.0 }
    }
}

/// `kind = "demo_defense_drill"`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct DemoDefenseDrill {
    pub timeout_s: f32,
    pub demoed_pay: f64,
    pub survive_pay: f64,
    /// Share of starts from Chiefs' replay seeds (the rest synthetic).
    pub seed_share: f32,
    /// Seed variance (Chiefs 2026-12-15): attacker gap x U[lo, hi], bearing about our car +-deg (and an x mirror half the time),
    /// approach direction +-deg, attacker speed +-uu/s, ball xy +-uu.
    pub dist_scale: [f32; 2],
    pub bearing_deg: f32,
    pub approach_deg: f32,
    pub speed_noise: f32,
    pub ball_noise: f32,
    /// Synthetic starts: chaser speed, seconds out (gap = speed x s, clamped to `start_dist`), our grounded speed.
    pub chaser_speed: [f32; 2],
    pub lead_s: [f32; 2],
    pub start_dist: [f32; 2],
    pub our_speed: [f32; 2],
    /// Synthetic starts: share with a `demo_threat` shot at our net (else a far static ball).
    pub ball_threat_share: f32,
    /// Threat window: chaser supersonic and time to contact < `threat_ttc_s`; survived when it closes or `threat_hold_s` passes.
    pub threat_ttc_s: f32,
    pub threat_hold_s: f32,
    pub chaser: Chaser,
}

impl Default for DemoDefenseDrill {
    fn default() -> Self {
        Self {
            timeout_s: 3.5,
            demoed_pay: -120.0,
            survive_pay: 30.0,
            seed_share: 0.5,
            dist_scale: [0.6, 1.6],
            bearing_deg: 60.0,
            approach_deg: 25.0,
            speed_noise: 300.0,
            ball_noise: 300.0,
            chaser_speed: [1600.0, 2300.0],
            lead_s: [1.0, 3.0],
            start_dist: [1500.0, 5000.0],
            our_speed: [0.0, 1800.0],
            ball_threat_share: 0.5,
            threat_ttc_s: 0.5,
            threat_hold_s: 0.5,
            chaser: Chaser::default(),
        }
    }
}

/// `kind = "demo_offense_drill"`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct DemoOffenseDrill {
    pub demo_pay: f64,
    pub speed_pay: f64,
    /// Tier rule over the last `window` episodes of the current tier.
    pub promote: f64,
    pub demote: f64,
    pub window: usize,
    /// T0: stationary target `t0_dist` uu away within +-`t0_bearing_deg` of our nose, boost `t0_boost`, timeout
    /// min(`t0_timeout_cap`, `t0_timeout_base` + d / `timeout_per_uu`).
    pub t0_dist: [f32; 2],
    pub t0_bearing_deg: f32,
    pub t0_boost: [f32; 2],
    pub t0_timeout_cap: f32,
    pub t0_timeout_base: f32,
    /// T1+: target `dist` uu away at any bearing, our car driving forward at `speed` uu/s, boost `boost`, timeout
    /// min(`timeout_cap`, `timeout_base` + d / `timeout_per_uu`) = min(6, 3 + d / 1500) = 4.3-5 s (Emmett's review, kept after the
    /// [`probe`] from 1000-1500 uu/s on 0-33 boost: see `time_to_supersonic_from_speed` / README rev 8).
    /// shortcut: the probe's script is a crude flip cycle (a lower bound on what a policy can do; Titan's median from < 1000 uu/s
    /// was 1.71 s); retune from DemoDrill/offense time-to-demo s once tiers move.
    pub dist: [f32; 2],
    pub boost: [f32; 2],
    pub speed: [f32; 2],
    pub timeout_cap: f32,
    pub timeout_base: f32,
    pub timeout_per_uu: f32,
    /// T2+: the target drives straight at this speed; T3+: random turns every `turn_every_s`; T4: it jumps when we are within
    /// `evade_dist` uu.
    pub target_speed: [f32; 2],
    pub turn_every_s: [f32; 2],
    pub evade_dist: f32,
    /// T5 (the end target, after T4; Emmett / Chiefs): our car at a true standstill (0 uu/s), boost `t5_boost`, parked target
    /// (`t5_target_moves` = true: as T4). `t5_seed_share` of draws take a [t5_seeds] seed: `t5_exact_share` of those at its exact
    /// distance and bearing, timeout min(timeout_cap, `t5_time_mult` x Titan's time); the rest at dist x U[1 -+ `t5_jitter`], timeout
    /// min(timeout_cap, max(`t5_timeout`, t5_time_mult x d / v_eff)), v_eff = the seed's dist / time. Non-seed draws: d ~
    /// U[max(1800, min seed dist), max seed dist], any bearing, v_eff of the seed nearest in distance, same jittered timeout.
    pub t5_boost: [f32; 2],
    /// Floor of the jittered / uniform T5 timeout (s).
    pub t5_timeout: f32,
    pub t5_seed_share: f32,
    pub t5_exact_share: f32,
    pub t5_jitter: f32,
    pub t5_time_mult: f32,
    pub t5_target_moves: bool,
}

impl Default for DemoOffenseDrill {
    fn default() -> Self {
        Self {
            demo_pay: 150.0,
            speed_pay: 100.0,
            promote: 0.5,
            demote: 0.2,
            window: 1000,
            t0_dist: [1000.0, 2000.0],
            t0_bearing_deg: 45.0,
            t0_boost: [0.0, 50.0],
            t0_timeout_cap: 6.0,
            // Emmett item 6: T1's min(6, 3 + d / 1500) (our scripted probe needs >= 5.8 s / ~8k uu to be demo-capable from rest)
            t0_timeout_base: 3.0,
            dist: [2000.0, 3000.0],
            boost: [0.0, 33.0],
            speed: [1000.0, 1500.0],
            timeout_cap: 6.0,
            timeout_base: 3.0,
            timeout_per_uu: 1500.0,
            target_speed: [600.0, 1400.0],
            turn_every_s: [0.5, 1.2],
            evade_dist: 500.0,
            t5_boost: [0.0, 10.0],
            t5_timeout: 3.5,
            t5_seed_share: 0.5,
            t5_exact_share: 0.5,
            t5_jitter: 0.2,
            t5_time_mult: 1.2,
            t5_target_moves: false,
        }
    }
}

impl DemoOffenseDrill {
    /// Episode timeout at tiers 0-4 for a target `d` uu away (T5's comes with its draw: [Self::t5_timeout_for]).
    #[must_use]
    pub fn timeout(&self, tier: usize, d: f32) -> f32 {
        if tier == 0 {
            self.t0_timeout_cap.min(self.t0_timeout_base + d / self.timeout_per_uu)
        } else {
            self.timeout_cap.min(self.timeout_base + d / self.timeout_per_uu)
        }
    }

    /// T5 timeout: at seed `s`'s exact distance min(cap, mult x Titan's time); otherwise min(cap, max(floor, mult x d / v_eff)).
    #[must_use]
    pub fn t5_timeout_for(&self, s: &T5Seed, d: f32, exact: bool) -> f32 {
        if exact {
            self.timeout_cap.min(self.t5_time_mult * s.time_s)
        } else {
            self.timeout_cap.min(self.t5_timeout.max(self.t5_time_mult * d / s.v_eff()))
        }
    }
}

/// Offense tier state (one per process, like the share limiter): the tier and the outcomes of its episodes so far.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TierState {
    pub tier: usize,
    pub window: VecDeque<bool>,
}

impl TierState {
    /// One finished offense episode played at `tier`: counted only if it is the current tier (episodes that started before a
    /// tier change are dropped). Once `window` outcomes are in: rate >= `promote` -> tier + 1, < `demote` -> tier - 1 (the
    /// window restarts on a change). Returns the tier now.
    pub fn record(&mut self, tier: usize, demo: bool, window: usize, promote: f64, demote: f64) -> usize {
        if tier != self.tier {
            return self.tier;
        }
        self.window.push_back(demo);
        while self.window.len() > window.max(1) {
            self.window.pop_front();
        }
        if self.window.len() >= window.max(1) {
            let rate = self.window.iter().filter(|d| **d).count() as f64 / self.window.len() as f64;
            let next = if rate >= promote && self.tier < MAX_TIER {
                self.tier + 1
            } else if rate < demote && self.tier > 0 {
                self.tier - 1
            } else {
                self.tier
            };
            if next != self.tier {
                self.tier = next;
                self.window.clear();
            }
        }
        self.tier
    }
}

fn tier_state() -> &'static Mutex<TierState> {
    static T: OnceLock<Mutex<TierState>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(TierState::default()))
}

/// Current global offense tier.
#[must_use]
pub fn offense_tier() -> usize {
    tier_state().lock().unwrap_or_else(|e| e.into_inner()).tier
}

/// Records a finished offense episode into the global tier state (see [`TierState::record`]).
/// shortcut: one tier per process (every pool and mode share it), not saved in checkpoints (a resume restarts at T0); split per
/// mode / persist if 1v1 and 3v3 demo rates diverge or resumes matter.
pub fn record_offense(tier: usize, demo: bool, cfg: &DemoOffenseDrill) -> usize {
    tier_state().lock().unwrap_or_else(|e| e.into_inner()).record(tier, demo, cfg.window, cfg.promote, cfg.demote)
}

/// Defense threat window: opens when the chaser is a real threat, then pays once when it closes without a demo.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ThreatWin {
    pub open_at: Option<f32>,
    pub survived: bool,
}

impl ThreatWin {
    /// Step at `t` s with this decision's `threat`: true exactly once, when an open window closes (`!threat` or `hold_s` passed).
    pub fn step(&mut self, t: f32, threat: bool, hold_s: f32) -> bool {
        if self.survived {
            return false;
        }
        match self.open_at {
            None => {
                if threat {
                    self.open_at = Some(t);
                }
                false
            }
            Some(t0) => {
                if !threat || t - t0 >= hold_s {
                    self.survived = true;
                    true
                } else {
                    false
                }
            }
        }
    }
    /// The window is open (counting in-window stats).
    #[must_use]
    pub fn open(&self) -> bool {
        self.open_at.is_some() && !self.survived
    }
}

/// Seconds until the chaser reaches our car (straight line, closing speed; car length ~118 uu taken off), `None` if not closing.
#[must_use]
pub fn time_to_contact(ch_pos: Vec3A, ch_vel: Vec3A, us_pos: Vec3A, us_vel: Vec3A) -> Option<f32> {
    let rel = us_pos - ch_pos;
    let d = rel.length();
    if d < 1e-3 {
        return Some(0.0);
    }
    let closing = (ch_vel - us_vel).dot(rel / d);
    (closing > 1.0).then(|| (d - 118.0).max(0.0) / closing)
}

/// How a demo drill episode ended (every end is a truncation; goals end through `OnGoalCondition` and leave this `None`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// Our car was demoed (defense).
    Demoed,
    /// The target was demoed (offense).
    Demo,
    Timeout,
    /// The rollout's opponent changed mid-episode: scripting stopped.
    OppChanged,
    /// Our car or the target was demoed by a third car (2v2 / 3v3, a parked car back early): no pay, not a tier result.
    OtherDemo,
    /// Defense: our car demoed the chaser (no pay).
    CounterDemo,
}

/// Was the car at index `by` the demo's attacker? The nearest car (other than the victim) to the victim's last position.
#[must_use]
pub fn demoed_by(gs: &GameState, victim: usize, victim_prev: Vec3A, by: usize) -> bool {
    (0..gs.cars.len())
        .filter(|&i| i != victim)
        .min_by(|&a, &b| gs.cars[a].1.phys.pos.distance(victim_prev).total_cmp(&gs.cars[b].1.phys.pos.distance(victim_prev)))
        == Some(by)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Defense,
    Offense { tier: usize },
}

/// One demo drill episode, kept in the env's shared info.
#[derive(Clone, Debug)]
pub struct DemoEp {
    pub mode: Mode,
    /// Our (learning) seeded car and the scripted car (= the frozen opponent's team index).
    pub learner: usize,
    pub scripted: usize,
    pub start_tick: u64,
    pub timeout_s: f32,
    pub seeded: bool,
    pub end: Option<End>,
    pub end_s: f32,
    pub reported: bool,
    /// Per-car pay of the last step (raw reward units).
    pub bonus: Vec<f64>,
    pub threat: ThreatWin,
    /// Steps inside the open threat window, of which our car was airborne / pressed jump.
    pub win_steps: u32,
    pub win_air: u32,
    pub win_jump: u32,
    pays: (f64, f64),
    hold: (f32, f32),
    chaser: Chaser,
    tau: f32,
    lateral: f32,
    delay: usize,
    steer: f32,
    hist: VecDeque<(Vec3A, Vec3A)>,
    target_speed: f32,
    turn_steer: f32,
    next_turn_s: f32,
    jump_cool: u32,
    jump_now: bool,
    prev_demoed: Vec<bool>,
    pub prev_target: Vec3A,
    /// Our car's position last step (who demoed it: the nearest other car).
    pub prev_us: Vec3A,
    rng: SmallRng,
    offense: Option<DemoOffenseDrill>,
}

fn yaw(v: Vec3A, a: f32) -> Vec3A {
    let (s, c) = a.sin_cos();
    Vec3A::new(v.x * c - v.y * s, v.x * s + v.y * c, v.z)
}

/// Signed heading error (rad) from `fwd` to `to` in the xy plane.
fn heading_err(fwd: Vec3A, to: Vec3A) -> f32 {
    let f = Vec3A::new(fwd.x, fwd.y, 0.0);
    let t = Vec3A::new(to.x, to.y, 0.0);
    f.cross(t).z.atan2(f.dot(t))
}

fn in_field(p: Vec3A) -> bool {
    p.x.abs() <= FIELD_X && p.y.abs() <= FIELD_Y
}

/// Inside the arena for a replay-seeded car (wall drivers included): the walls, or the goal box (|x| < 880, |y| <= 5900) for a car in the net.
fn clamp_arena(mut p: Vec3A) -> Vec3A {
    p.x = p.x.clamp(-4080.0, 4080.0);
    let ymax = if p.x.abs() < 880.0 { 5900.0 } else { 5104.0 };
    p.y = p.y.clamp(-ymax, ymax);
    p
}

/// Splits one CSV line (double-quoted fields may hold commas).
pub(crate) fn csv_split(line: &str) -> Vec<String> {
    let (mut out, mut cur, mut q) = (Vec::new(), String::new(), false);
    for ch in line.chars() {
        match ch {
            '"' => q = !q,
            ',' if !q => out.push(std::mem::take(&mut cur)),
            c => cur.push(c),
        }
    }
    out.push(cur);
    out
}

fn clamp_field(mut p: Vec3A) -> Vec3A {
    p.x = p.x.clamp(-FIELD_X, FIELD_X);
    p.y = p.y.clamp(-FIELD_Y, FIELD_Y);
    p
}

impl DemoEp {
    fn base(mode: Mode, learner: usize, scripted: usize, start_tick: u64, timeout_s: f32, seed: u64) -> Self {
        Self {
            mode,
            learner,
            scripted,
            start_tick,
            timeout_s,
            seeded: false,
            end: None,
            end_s: 0.0,
            reported: false,
            bonus: Vec::new(),
            threat: ThreatWin::default(),
            win_steps: 0,
            win_air: 0,
            win_jump: 0,
            pays: (0.0, 0.0),
            hold: (0.5, 0.5),
            chaser: Chaser::default(),
            tau: 0.0,
            lateral: 0.0,
            delay: 0,
            steer: 0.0,
            hist: VecDeque::new(),
            target_speed: 0.0,
            turn_steer: 0.0,
            next_turn_s: 0.0,
            jump_cool: 0,
            jump_now: false,
            prev_demoed: Vec::new(),
            prev_target: Vec3A::ZERO,
            prev_us: Vec3A::ZERO,
            rng: SmallRng::seed_from_u64(seed),
            offense: None,
        }
    }

    /// A defense episode: scripted chaser `scripted` vs our car `learner`.
    #[must_use]
    pub fn defense(cfg: &DemoDefenseDrill, learner: usize, scripted: usize, start_tick: u64, seed: u64) -> Self {
        let mut e = Self::base(Mode::Defense, learner, scripted, start_tick, cfg.timeout_s, seed);
        e.pays = (cfg.demoed_pay, cfg.survive_pay);
        e.hold = (cfg.threat_ttc_s, cfg.threat_hold_s);
        e.chaser = cfg.chaser;
        e.tau = range(&mut e.rng, cfg.chaser.tau_s);
        e.lateral = range(&mut e.rng, [-cfg.chaser.lateral, cfg.chaser.lateral]);
        e.delay = e.rng.random_range(0..=cfg.chaser.max_delay);
        e
    }

    /// An offense episode at `tier` ending after `timeout_s` (the start's timeout).
    #[must_use]
    pub fn offense(cfg: &DemoOffenseDrill, tier: usize, timeout_s: f32, learner: usize, scripted: usize, start_tick: u64, seed: u64) -> Self {
        let mut e = Self::base(Mode::Offense { tier }, learner, scripted, start_tick, timeout_s, seed);
        e.pays = (cfg.demo_pay, cfg.speed_pay);
        e.target_speed = if tier >= 2 { range(&mut e.rng, cfg.target_speed) } else { 0.0 };
        e.next_turn_s = range(&mut e.rng, cfg.turn_every_s);
        e.offense = Some(cfg.clone());
        e
    }

    fn elapsed(&self, tick: u64) -> f32 {
        tick.saturating_sub(self.start_tick) as f32 / TICK_HZ
    }

    /// Scripted controls, before the step's physics (never changes the arena state: returns false, like the Galactus port).
    pub fn pre_physics(&mut self, arena: &mut Arena, state: &GameState) -> bool {
        if self.end.is_some() || self.scripted >= arena.num_cars() || self.learner >= state.cars.len() || self.scripted >= state.cars.len() {
            return false;
        }
        if scripted_team() != Some(self.scripted) {
            // the car may be a learner now: never override it
            self.end = Some(End::OppChanged);
            self.end_s = self.elapsed(arena.tick_count());
            return false;
        }
        self.drive(arena, state)
    }

    /// [`Self::pre_physics`] without the opponent check (tests / probes).
    pub fn drive(&mut self, arena: &mut Arena, state: &GameState) -> bool {
        if self.end.is_some() || self.scripted >= arena.num_cars() || self.learner >= state.cars.len() || self.scripted >= state.cars.len() {
            return false;
        }
        self.jump_now = arena.get_car_controls(self.learner).jump;
        let el = self.elapsed(arena.tick_count());
        let c = match self.mode {
            Mode::Defense => self.chase(state),
            Mode::Offense { tier } => self.target(state, tier, el),
        };
        arena.set_car_controls(self.scripted, c);
        false
    }

    /// Chaser: aim at the (delayed) target + vel x tau + a fading lateral offset; throttle 1; turn-rate-limited steer; boost
    /// near the aim line.
    fn chase(&mut self, state: &GameState) -> CarControls {
        let us = &state.cars[self.learner].1;
        let ch = &state.cars[self.scripted].1;
        self.hist.push_back((us.phys.pos, us.phys.vel));
        while self.hist.len() > self.delay + 1 {
            self.hist.pop_front();
        }
        let (p, v) = self.hist.front().copied().unwrap_or((us.phys.pos, us.phys.vel));
        let aim0 = p + v * self.tau;
        let los = Vec3A::new(aim0.x - ch.phys.pos.x, aim0.y - ch.phys.pos.y, 0.0);
        let d = los.length();
        let perp = if d > 1e-3 { Vec3A::new(-los.y, los.x, 0.0) / d } else { Vec3A::ZERO };
        let fade = (d / self.chaser.lateral_fade.max(1.0)).clamp(0.0, 1.0);
        let aim = aim0 + perp * self.lateral * fade;
        let err = heading_err(ch.phys.rot_mat.x_axis, aim - ch.phys.pos);
        let want = (err * self.chaser.steer_gain).clamp(-1.0, 1.0);
        self.steer += (want - self.steer).clamp(-self.chaser.steer_rate, self.chaser.steer_rate);
        CarControls {
            throttle: 1.0,
            steer: self.steer,
            boost: err.abs() < self.chaser.boost_cone_deg.to_radians() && ch.boost > 0.0,
            ..CarControls::DEFAULT
        }
    }

    /// Offense target: T0 / T1 parked; T2 drives straight at `target_speed`; T3 adds random turns; T4 also jumps when we are
    /// within `evade_dist`. Every moving tier steers back toward the center near a wall.
    fn target(&mut self, state: &GameState, tier: usize, el: f32) -> CarControls {
        let Some(cfg) = self.offense.clone() else { return CarControls::DEFAULT };
        if tier < 2 || (tier >= 5 && !cfg.t5_target_moves) {
            return CarControls::DEFAULT;
        }
        let t = &state.cars[self.scripted].1;
        let us = &state.cars[self.learner].1;
        let fwd = t.phys.rot_mat.x_axis;
        let v_fwd = t.phys.vel.dot(fwd);
        let throttle = ((self.target_speed - v_fwd) / 400.0).clamp(-1.0, 1.0);
        if tier >= 3 && el >= self.next_turn_s {
            self.turn_steer = self.rng.random_range(-1.0f32..1.0);
            self.next_turn_s = el + range(&mut self.rng, cfg.turn_every_s);
        }
        let mut steer = if tier >= 3 { self.turn_steer } else { 0.0 };
        let p = t.phys.pos;
        if p.x.abs() > FIELD_X - 500.0 || p.y.abs() > FIELD_Y - 500.0 {
            steer = (heading_err(fwd, -p) * 2.0).clamp(-1.0, 1.0);
        }
        let mut jump = false;
        if tier >= 4 {
            self.jump_cool = self.jump_cool.saturating_sub(1);
            if self.jump_cool == 0 && t.is_on_ground() && us.phys.pos.distance(p) < cfg.evade_dist {
                jump = true;
                self.jump_cool = 15;
            }
        }
        CarControls { throttle, steer, jump, ..CarControls::DEFAULT }
    }

    /// After the step's physics, before rewards: demos, the threat window, pay, the end.
    pub fn update(&mut self, gs: &GameState) {
        self.bonus.clear();
        self.bonus.resize(gs.cars.len(), 0.0);
        let demoed: Vec<bool> = gs.cars.iter().map(|(_, c)| c.is_demoed || c.demo_respawn_timer > 0.0).collect();
        if self.prev_demoed.len() != demoed.len() {
            self.prev_demoed = vec![false; demoed.len()];
        }
        let new = |i: usize| demoed.get(i).copied().unwrap_or(false) && !self.prev_demoed.get(i).copied().unwrap_or(false);
        let (new_l, new_s) = (new(self.learner), new(self.scripted));
        if self.end.is_none() && self.learner < gs.cars.len() && self.scripted < gs.cars.len() {
            let el = self.elapsed(gs.tick_count);
            match self.mode {
                Mode::Defense => {
                    if new_l && demoed_by(gs, self.learner, self.prev_us, self.scripted) {
                        self.bonus[self.learner] += self.pays.0;
                        self.end = Some(End::Demoed);
                        self.end_s = el;
                    } else if new_s && demoed_by(gs, self.scripted, self.prev_target, self.learner) {
                        // our car demoed the chaser: the threat is over, no pay
                        self.end = Some(End::CounterDemo);
                        self.end_s = el;
                    } else if new_l || new_s {
                        // a third car demoed our car or the chaser: not the drill's result
                        self.end = Some(End::OtherDemo);
                        self.end_s = el;
                    } else {
                        let (us, ch) = (&gs.cars[self.learner].1, &gs.cars[self.scripted].1);
                        let ttc = time_to_contact(ch.phys.pos, ch.phys.vel, us.phys.pos, us.phys.vel);
                        let threat = ch.is_supersonic && !demoed[self.scripted] && ttc.is_some_and(|t| t < self.hold.0);
                        if self.threat.step(el, threat, self.hold.1) {
                            self.bonus[self.learner] += self.pays.1;
                        }
                        if self.threat.open() {
                            self.win_steps += 1;
                            self.win_air += u32::from(!us.is_on_ground());
                            self.win_jump += u32::from(self.jump_now);
                        }
                    }
                }
                Mode::Offense { .. } => {
                    if new_s && demoed_by(gs, self.scripted, self.prev_target, self.learner) {
                        // only our learner's demo of the target counts (pay + tier success)
                        self.end = Some(End::Demo);
                        self.end_s = el;
                        self.bonus[self.learner] += self.pays.0 + self.pays.1 * f64::from((1.0 - el / self.timeout_s).max(0.0));
                    } else if new_s || new_l {
                        self.end = Some(End::OtherDemo);
                        self.end_s = el;
                    }
                }
            }
            self.prev_target = gs.cars[self.scripted].1.phys.pos;
            self.prev_us = gs.cars[self.learner].1.phys.pos;
            if self.end.is_none() && el >= self.timeout_s {
                self.end = Some(End::Timeout);
                self.end_s = el;
            }
        }
        self.prev_demoed = demoed;
    }

    /// Every end is a truncation (goals end the episode through `OnGoalCondition` instead).
    #[must_use]
    pub fn truncated(&self) -> bool {
        self.end.is_some()
    }

    /// `DemoDrill/*` metrics of the finished episode.
    #[must_use]
    pub fn metrics(&self) -> Vec<(String, f64)> {
        let b = |x: bool| if x { 1.0 } else { 0.0 };
        let mut m = vec![
            ("DemoDrill/opponent changed share".to_string(), b(self.end == Some(End::OppChanged))),
            ("DemoDrill/third-car demo share".to_string(), b(self.end == Some(End::OtherDemo))),
            ("DemoDrill/counter-demo share".to_string(), b(self.end == Some(End::CounterDemo))),
        ];
        match self.mode {
            Mode::Defense => {
                m.push(("DemoDrill/defense demoed rate".into(), b(self.end == Some(End::Demoed))));
                m.push(("DemoDrill/defense survive rate".into(), b(self.threat.survived)));
                m.push(("DemoDrill/defense threat rate".into(), b(self.threat.open_at.is_some())));
                m.push(("DemoDrill/defense seed start share".into(), b(self.seeded)));
                if self.win_steps > 0 {
                    let n = f64::from(self.win_steps);
                    m.push(("DemoDrill/defense airborne in threat window".into(), f64::from(self.win_air) / n));
                    m.push(("DemoDrill/defense jump pressed in threat window".into(), f64::from(self.win_jump) / n));
                }
            }
            Mode::Offense { tier } => {
                let demo = self.end == Some(End::Demo);
                m.push(("DemoDrill/offense demo rate".into(), b(demo)));
                m.push((format!("DemoDrill/offense demo rate @T{tier}"), b(demo)));
                m.push(("DemoDrill/offense tier".into(), tier as f64));
                if demo {
                    m.push(("DemoDrill/offense time-to-demo s".into(), f64::from(self.end_s)));
                }
            }
        }
        m
    }

    /// The finished offense episode for the tier rule: `Some((tier, demo, cfg))`; `None` for defense or an opponent change.
    #[must_use]
    pub fn offense_outcome(&self) -> Option<(usize, bool, &DemoOffenseDrill)> {
        match (self.mode, &self.offense) {
            (Mode::Offense { tier }, Some(cfg)) if !matches!(self.end, Some(End::OppChanged | End::OtherDemo)) => Some((tier, self.end == Some(End::Demo), cfg)),
            _ => None,
        }
    }
}

/// One Chiefs seed car: our car (the replay's victim) or Galactus (the attacker) at one start time.
#[derive(Clone, Copy, Debug)]
pub struct SeedCar {
    pub pos: Vec3A,
    pub vel: Vec3A,
    pub ang: Vec3A,
    pub quat: [f32; 4],
    pub boost: f32,
    pub grounded: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct DefSeed {
    pub victim_team: usize,
    pub seconds_before: f32,
    pub our: SeedCar,
    pub att: SeedCar,
    /// Ball pos, vel, ang vel.
    pub ball: [Vec3A; 3],
}

const SEEDS_CSV: &str = include_str!("../assets/demo_drill/demo_defense_seeds.csv");

/// Parses Chiefs' `demo_defense_seeds.csv` (rows with `complete` = 1).
///
/// # Panics
/// On a missing column or a non-numeric value (a bad asset).
#[must_use]
pub fn parse_seeds(text: &str) -> Vec<DefSeed> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let head: Vec<&str> = lines.next().unwrap_or("").split(',').collect();
    let col = |n: &str| head.iter().position(|h| h.trim() == n).unwrap_or_else(|| panic!("demo_defense_seeds.csv: no column {n}"));
    let ix: Vec<usize> = [
        "victim_team", "seconds_before", "complete",
        "victim_x", "victim_y", "victim_z", "victim_vx", "victim_vy", "victim_vz", "victim_wx", "victim_wy", "victim_wz",
        "victim_qx", "victim_qy", "victim_qz", "victim_qw", "victim_boost", "victim_grounded",
        "attacker_x", "attacker_y", "attacker_z", "attacker_vx", "attacker_vy", "attacker_vz", "attacker_wx", "attacker_wy", "attacker_wz",
        "attacker_qx", "attacker_qy", "attacker_qz", "attacker_qw", "attacker_boost", "attacker_grounded",
        "ball_x", "ball_y", "ball_z", "ball_vx", "ball_vy", "ball_vz", "ball_wx", "ball_wy", "ball_wz",
    ]
    .iter()
    .map(|n| col(n))
    .collect();
    let mut out = Vec::new();
    for line in lines {
        let f = csv_split(line);
        let v = |k: usize| -> f32 { f[ix[k]].trim().parse().unwrap_or_else(|_| panic!("demo_defense_seeds.csv: bad value {:?}", f[ix[k]])) };
        if v(2) != 1.0 {
            continue;
        }
        let car = |o: usize| SeedCar {
            pos: Vec3A::new(v(o), v(o + 1), v(o + 2)),
            vel: Vec3A::new(v(o + 3), v(o + 4), v(o + 5)),
            ang: Vec3A::new(v(o + 6), v(o + 7), v(o + 8)),
            quat: [v(o + 9), v(o + 10), v(o + 11), v(o + 12)],
            boost: v(o + 13),
            grounded: v(o + 14) != 0.0,
        };
        out.push(DefSeed {
            victim_team: v(0) as usize,
            seconds_before: v(1),
            our: car(3),
            att: car(18),
            ball: [Vec3A::new(v(33), v(34), v(35)), Vec3A::new(v(36), v(37), v(38)), Vec3A::new(v(39), v(40), v(41))],
        });
    }
    out
}

/// The embedded seed bank (parsed once).
#[must_use]
pub fn seeds() -> &'static [DefSeed] {
    static S: OnceLock<Vec<DefSeed>> = OnceLock::new();
    S.get_or_init(|| parse_seeds(SEEDS_CSV))
}

/// Flip state at a state set: grounded = a fresh flip; airborne = jumped, dodge still available.
fn flip_at_set(c: &mut CarState, grounded: bool) {
    c.has_jumped = !grounded;
    c.has_double_jumped = false;
    c.has_flipped = false;
    c.is_jumping = false;
    c.air_time_since_jump = if grounded { 0.0 } else { 0.3 };
    // as galactus_drill::set_flip: flip_time 0 pitch-locks air control for 0.3 s
    c.flip_time = 1.0;
    c.set_contact_flags(grounded, [grounded; 4]);
}

fn grounded_car(pos: Vec3A, heading: Vec3A, speed: f32, boost: f32) -> CarState {
    let mut c = CarState::DEFAULT;
    let rot = face_xy(heading);
    c.phys.pos = Vec3A::new(pos.x, pos.y, CAR_Z);
    c.phys.vel = rot.x_axis * speed;
    c.phys.rot_mat = rot;
    c.boost = boost;
    flip_at_set(&mut c, true);
    c
}

fn put(arena: &mut Arena, i: usize, c: CarState) {
    let grounded = c.is_on_ground();
    arena.set_car_state_full(i, c);
    if grounded {
        arena.refresh_car_contacts(i);
    }
}

/// Emmett item 5: in 2v2 / 3v3 every car but our learner and the scripted car sits the drill out: demoed (out of play, no
/// collisions) with a respawn timer past the episode's timeout, under its own goal's corner. A learning teammate's actions in
/// that time do nothing (its demo-drill pay is x0 like every term but chain_dash).
pub fn park_others(arena: &mut Arena, learner: usize, scripted: usize, timeout_s: f32) {
    for i in (0..arena.num_cars()).filter(|&i| i != learner && i != scripted) {
        let mut c = CarState::DEFAULT;
        let side = if i % 2 == 0 { -1.0 } else { 1.0 };
        c.phys.pos = Vec3A::new(if i % 4 < 2 { -3500.0 } else { 3500.0 }, side * 4600.0, CAR_Z);
        c.is_demoed = true;
        c.demo_respawn_timer = timeout_s + 1.0;
        arena.set_car_state_full(i, c);
    }
}

/// Far static ball: the field corner farthest from `a` and `b`, at rest.
fn far_ball(a: Vec3A, b: Vec3A) -> BallState {
    let mid = (a + b) * 0.5;
    let mut s = BallState::DEFAULT;
    let sx = if mid.x >= 0.0 { -1.0 } else { 1.0 };
    let sy = if mid.y >= 0.0 { -1.0 } else { 1.0 };
    s.phys.pos = Vec3A::new(sx * 3000.0, sy * 4000.0, 93.15);
    s
}

fn unit_yaw(a: f32) -> Vec3A {
    Vec3A::new(a.cos(), a.sin(), 0.0)
}

impl DemoDefenseDrill {
    /// (our car, chaser, ball) of a seed start in world frame, our team `team`.
    #[must_use]
    pub fn seed_start(&self, rng: &mut SmallRng, s: &DefSeed, team: usize) -> (CarState, CarState, BallState) {
        let k = range(rng, self.dist_scale);
        let b = rng.random_range(-1.0f32..1.0) * self.bearing_deg.to_radians();
        let a = rng.random_range(-1.0f32..1.0) * self.approach_deg.to_radians();
        let frame = Frame { mirror: rng.random_range(0.0f32..1.0) < 0.5, turn: s.victim_team != team };
        let mut off = s.att.pos - s.our.pos;
        off.z = 0.0;
        let mut ap = s.our.pos + yaw(off * k, b);
        ap.z = s.att.pos.z;
        let hv = Vec3A::new(s.att.vel.x, s.att.vel.y, 0.0);
        let dir = if hv.length() > 1.0 { hv.normalize() } else { -off.normalize_or_zero() };
        let sp = (hv.length() + rng.random_range(-1.0f32..1.0) * self.speed_noise).clamp(0.0, 2300.0);
        let av = yaw(dir, b + a) * sp + Vec3A::new(0.0, 0.0, s.att.vel.z);
        let car = |c: &SeedCar, pos: Vec3A, vel: Vec3A, turn: f32, boost: f32| {
            let mut st = CarState::DEFAULT;
            st.phys.pos = frame.p(clamp_arena(pos));
            st.phys.vel = frame.p(vel);
            st.phys.ang_vel = frame.w(yaw(c.ang, turn));
            st.phys.rot_mat = frame.rot(Mat3A::from_rotation_z(turn) * quat_mat(c.quat));
            st.boost = boost;
            flip_at_set(&mut st, c.grounded);
            st
        };
        let our = car(&s.our, s.our.pos, s.our.vel, 0.0, s.our.boost);
        let ch = car(&s.att, ap, av, b + a, 100.0);
        let mut ball = BallState::DEFAULT;
        let n = self.ball_noise;
        let bp = s.ball[0] + Vec3A::new(rng.random_range(-1.0f32..1.0) * n, rng.random_range(-1.0f32..1.0) * n, 0.0);
        ball.phys.pos = frame.p(clamp_arena(bp));
        ball.phys.vel = frame.p(s.ball[1]);
        ball.phys.ang_vel = frame.w(s.ball[2]);
        (our, ch, ball)
    }

    /// Synthetic start: our car grounded anywhere, the chaser `speed x U[lead_s]` uu out (clamped), heading at us.
    #[must_use]
    pub fn synth_start(&self, rng: &mut SmallRng, team: usize) -> (CarState, CarState, BallState) {
        let pi = std::f32::consts::PI;
        let us = Vec3A::new(rng.random_range(-3200.0f32..3200.0), rng.random_range(-4200.0f32..4200.0), CAR_Z);
        let our = grounded_car(us, unit_yaw(rng.random_range(-pi..pi)), range(rng, self.our_speed), rng.random_range(0.0f32..100.0));
        let sp = range(rng, self.chaser_speed);
        let mut d = (sp * range(rng, self.lead_s)).clamp(self.start_dist[0], self.start_dist[1]);
        let mut cp = us;
        for _ in 0..32 {
            cp = us + unit_yaw(rng.random_range(-pi..pi)) * d;
            if in_field(cp) {
                break;
            }
            d = (d * 0.9).max(800.0);
        }
        let cp = clamp_field(cp);
        let head = yaw(us - cp, rng.random_range(-10.0f32..10.0).to_radians());
        let ch = grounded_car(cp, head, sp, 100.0);
        let ball = if rng.random_range(0.0f32..1.0) < self.ball_threat_share {
            let goal_y: f32 = if team == 0 { -5120.0 } else { 5120.0 };
            let (p, v) = crate::setters::DemoThreat::ball_threat_state(rng, goal_y, goal_y.signum());
            let mut b = BallState::DEFAULT;
            b.phys.pos = p;
            b.phys.vel = v;
            b
        } else {
            far_ball(us, cp)
        };
        (our, ch, ball)
    }
}

impl<SI: SharedInfoRng + SetterLog> StateSetter<SI> for DemoDefenseDrill {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        self.apply_with(arena, shared_info, scripted_team());
    }
}

impl DemoDefenseDrill {
    /// The setter with the frozen opponent's team `opp` (`None` = self-play: a plain kickoff, no scripting; SetterMix never
    /// draws this kind without a frozen opponent).
    pub fn apply_with<SI: SharedInfoRng + SetterLog>(&self, arena: &mut Arena, shared_info: &mut SI, opp: Option<usize>) {
        arena.reset_to_random_kickoff(None);
        let Some(opp) = opp else { return };
        if arena.num_cars() < 2 {
            return;
        }
        let learner = 1 - opp;
        let mut rng = SmallRng::seed_from_u64(shared_info.rng().random_range(0..u64::MAX));
        let bank = seeds();
        let seeded = !bank.is_empty() && rng.random_range(0.0f32..1.0) < self.seed_share;
        let (our, ch, ball) = if seeded {
            let s = bank[rng.random_range(0..bank.len())];
            self.seed_start(&mut rng, &s, learner)
        } else {
            self.synth_start(&mut rng, learner)
        };
        put(arena, learner, our);
        put(arena, opp, ch);
        park_others(arena, learner, opp, self.timeout_s);
        arena.set_ball_state(ball);
        let mut ep = DemoEp::defense(self, learner, opp, arena.tick_count(), rng.random_range(0..u64::MAX));
        ep.prev_us = our.phys.pos;
        ep.prev_target = ch.phys.pos;
        ep.seeded = seeded;
        shared_info.start_demo_drill(ep);
    }
}

impl DemoOffenseDrill {
    /// T5 draw: (distance, fixed bearing (None = any), timeout).
    #[must_use]
    pub fn t5_draw(&self, rng: &mut SmallRng) -> (f32, Option<f32>, f32) {
        let seeds = t5_seeds();
        if rng.random_range(0.0f32..1.0) < self.t5_seed_share {
            let s = seeds[rng.random_range(0..seeds.len())];
            if rng.random_range(0.0f32..1.0) < self.t5_exact_share {
                return (s.dist, s.bearing, self.t5_timeout_for(&s, s.dist, true));
            }
            let d = s.dist * (1.0 + rng.random_range(-1.0f32..1.0) * self.t5_jitter);
            return (d, s.bearing, self.t5_timeout_for(&s, d, false));
        }
        let lo = seeds.iter().fold(f32::MAX, |l, s| l.min(s.dist)).max(T5_UNIFORM_LO_MIN);
        let hi = seeds.iter().fold(lo, |h, s| h.max(s.dist));
        let d = if hi > lo { rng.random_range(lo..hi) } else { lo };
        let near = seeds.iter().min_by(|a, b| (a.dist - d).abs().total_cmp(&(b.dist - d).abs())).copied().unwrap_or(seeds[0]);
        (d, None, self.t5_timeout_for(&near, d, false))
    }

    /// Our car, the target, the distance and the timeout for `tier`.
    #[must_use]
    pub fn start(&self, rng: &mut SmallRng, tier: usize) -> OffenseStart {
        let pi = std::f32::consts::PI;
        // (distance range, bearing spread, fixed bearing, boost, T5 timeout)
        let (dr, bearing, fixed, boost, t5) = match tier {
            0 => (self.t0_dist, self.t0_bearing_deg.to_radians(), None, self.t0_boost, None),
            5.. => {
                let (d, b, t) = self.t5_draw(rng);
                ([d, d], pi, b, self.t5_boost, Some(t))
            }
            _ => (self.dist, pi, None, self.boost, None),
        };
        let mut best = (Vec3A::ZERO, 0.0, Vec3A::ZERO, 0.0);
        for _ in 0..64 {
            let us = Vec3A::new(rng.random_range(-3000.0f32..3000.0), rng.random_range(-4000.0f32..4000.0), CAR_Z);
            let face = rng.random_range(-pi..pi);
            let d = range(rng, dr);
            // a seed's bearing, mirrored left / right at random
            let off = match fixed {
                Some(b) if rng.random_range(0..2) == 0 => b,
                Some(b) => -b,
                None => rng.random_range(-1.0f32..1.0) * bearing,
            };
            let tp = us + unit_yaw(face + off) * d;
            best = (us, face, tp, d);
            if in_field(tp) {
                break;
            }
        }
        let (us, face, tp, d) = best;
        let our = if tier >= 5 {
            grounded_car(us, unit_yaw(face), 0.0, range(rng, boost))
        } else if tier == 0 {
            let mut c = grounded_car(us, unit_yaw(face), 0.0, range(rng, boost));
            c.phys.vel = unit_yaw(rng.random_range(-pi..pi)) * rng.random_range(0.0f32..49.0);
            c
        } else {
            grounded_car(us, unit_yaw(face), range(rng, self.speed), range(rng, boost))
        };
        let parked = tier < 2 || (tier >= 5 && !self.t5_target_moves);
        let speed = if parked { 0.0 } else { range(rng, self.target_speed) };
        let target = grounded_car(clamp_field(tp), unit_yaw(rng.random_range(-pi..pi)), speed, 0.0);
        let timeout = t5.unwrap_or_else(|| self.timeout(tier, d));
        OffenseStart { our, target, d, timeout }
    }
}

impl<SI: SharedInfoRng + SetterLog> StateSetter<SI> for DemoOffenseDrill {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        self.apply_with(arena, shared_info, scripted_team());
    }
}

impl DemoOffenseDrill {
    /// The setter with the frozen opponent's team `opp` (`None` = self-play fallback: a plain kickoff, no scripting).
    pub fn apply_with<SI: SharedInfoRng + SetterLog>(&self, arena: &mut Arena, shared_info: &mut SI, opp: Option<usize>) {
        arena.reset_to_random_kickoff(None);
        let Some(opp) = opp else { return };
        if arena.num_cars() < 2 {
            return;
        }
        let learner = 1 - opp;
        let tier = offense_tier();
        let mut rng = SmallRng::seed_from_u64(shared_info.rng().random_range(0..u64::MAX));
        let OffenseStart { our, target, timeout, .. } = self.start(&mut rng, tier);
        let ball = far_ball(our.phys.pos, target.phys.pos);
        put(arena, learner, our);
        put(arena, opp, target);
        park_others(arena, learner, opp, timeout);
        arena.set_ball_state(ball);
        let mut ep = DemoEp::offense(self, tier, timeout, learner, opp, arena.tick_count(), rng.random_range(0..u64::MAX));
        ep.prev_target = target.phys.pos;
        ep.prev_us = our.phys.pos;
        shared_info.start_demo_drill(ep);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlgymppo_utils::rlgym::rocketsim::{CarBodyConfig, GameMode, Team, init};

    fn arena() -> Arena {
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        let mut a = Arena::new(GameMode::Soccar);
        a.add_car(Team::Blue, CarBodyConfig::OCTANE);
        a.add_car(Team::Orange, CarBodyConfig::OCTANE);
        a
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

    /// Runs one episode with `ep` scripting car `ep.scripted` (controls every 4 ticks) and our car idle, until it ends.
    fn run(a: &mut Arena, ep: &mut DemoEp) {
        for _ in 0..(10 * 30) {
            let s = gs(a);
            a.set_car_controls(ep.learner, CarControls::DEFAULT);
            ep.drive(a, &s);
            for _ in 0..4 {
                a.step_tick();
            }
            ep.update(&gs(a));
            if ep.end.is_some() {
                break;
            }
        }
    }

    #[test]
    fn labels_and_drill_setters() {
        assert!(is_demo_drill(DEFENSE) && is_demo_drill(OFFENSE) && !is_demo_drill(crate::chain_seed::LINK_DRILL));
        assert!(is_drill_setter(DEFENSE) && is_drill_setter(OFFENSE) && is_drill_setter(crate::chain_seed::LINK_DRILL));
        assert!(!is_drill_setter("kickoff") && !is_drill_setter("galactus_drill") && !is_drill_setter("demo_threat"));
    }

    #[test]
    fn seed_bank_parses_chiefs_rows() {
        let s = seeds();
        assert_eq!(s.len(), 148, "37 demos x 4 starts, all complete");
        for k in [1.0f32, 1.5, 2.0, 3.0] {
            assert_eq!(s.iter().filter(|r| (r.seconds_before - k).abs() < 1e-3).count(), 37);
        }
        for r in s {
            assert!(r.our.pos.x.abs() < 4200.0 && r.our.pos.y.abs() < 6000.0 && r.att.pos.z > 0.0);
            let q = r.att.quat.iter().map(|x| x * x).sum::<f32>();
            assert!((q - 1.0).abs() < 0.02, "unit quaternion {q}");
        }
    }

    /// A seed start puts our car on the seed's own state (in our team's frame) and the chaser within Chiefs' variance.
    #[test]
    fn seed_start_applies_variance_in_our_frame() {
        let cfg = DemoDefenseDrill::default();
        let mut rng = SmallRng::seed_from_u64(3);
        for (i, s) in seeds().iter().enumerate() {
            for team in [0usize, 1] {
                let (our, ch, _) = cfg.seed_start(&mut rng, s, team);
                // our car: same speed and height as the replay victim (frame is a rotation / mirror)
                assert!((our.phys.vel.length() - s.our.vel.length()).abs() < 1e-2, "seed {i}");
                assert!((our.phys.pos.z - s.our.pos.z).abs() < 1e-3);
                let d0 = (s.att.pos - s.our.pos).truncate().length();
                let d = (ch.phys.pos - our.phys.pos).truncate().length();
                let clamped = clamp_arena(s.our.pos + (ch.phys.pos - our.phys.pos)) != s.our.pos + (ch.phys.pos - our.phys.pos)
                    || ch.phys.pos.x.abs() >= 4080.0 - 1e-2 || ch.phys.pos.y.abs() >= 5104.0 - 1e-2;
                assert_eq!(clamp_arena(s.our.pos), s.our.pos, "seed {i}: our replay car is inside the arena");
                assert!(clamped || (d >= d0 * 0.6 - 1.0 && d <= d0 * 1.6 + 1.0), "gap {d} vs seed {d0}");
                let hs = ch.phys.vel.truncate().length();
                assert!(hs <= 2300.0 + 1e-3 && (hs - s.att.vel.truncate().length()).abs() <= 300.0 + 1.0);
                assert_eq!(ch.boost, 100.0);
            }
        }
    }

    #[test]
    fn synthetic_defense_starts_follow_the_spec() {
        let cfg = DemoDefenseDrill::default();
        let mut rng = SmallRng::seed_from_u64(9);
        for _ in 0..2000 {
            let (our, ch, ball) = cfg.synth_start(&mut rng, 0);
            assert!(our.is_on_ground() && our.phys.vel.length() <= 1800.0 + 1e-2 && (0.0..=100.0).contains(&our.boost));
            let sp = ch.phys.vel.length();
            assert!((1600.0 - 1e-2..=2300.0 + 1e-2).contains(&sp), "chaser speed {sp}");
            let d = (ch.phys.pos - our.phys.pos).length();
            assert!(d <= 5000.0 + 1.0 && d >= 700.0, "gap {d}");
            assert!(in_field(ch.phys.pos) && in_field(ball.phys.pos) && ch.boost == 100.0);
            // heading at us within 10 deg
            assert!(heading_err(ch.phys.rot_mat.x_axis, our.phys.pos - ch.phys.pos).abs() <= 10.5f32.to_radians());
        }
    }

    /// Offense starts: our car on the ground; T0 at rest (< 50 uu/s), target 1000-2000 uu within 45 deg of our nose, boost 0-50;
    /// T1+ driving forward 1000-1500 uu/s, target 2000-3000 uu any bearing, boost 0-33; T0 / T1 parked, T2+ moving 600-1400 uu/s;
    /// the timeouts follow the formulas.
    #[test]
    fn offense_start_invariants() {
        let cfg = DemoOffenseDrill::default();
        let mut rng = SmallRng::seed_from_u64(5);
        for tier in 0..=MAX_TIER {
            let mut inside = 0;
            for _ in 0..1000 {
                let OffenseStart { our, target: t, d, timeout } = cfg.start(&mut rng, tier);
                assert!(our.is_on_ground());
                let gap = (t.phys.pos - our.phys.pos).truncate().length();
                if tier == 0 {
                    assert!((1000.0..=2000.0).contains(&d) && our.boost <= 50.0 && our.phys.vel.length() < 50.0);
                    if (gap - d).abs() < 1.0 {
                        let b = heading_err(our.phys.rot_mat.x_axis, t.phys.pos - our.phys.pos);
                        assert!(b.abs() <= 45.0f32.to_radians() + 1e-3, "bearing {b}");
                    }
                    // item 6: T0 uses T1's min(6, 3 + d / 1500)
                    assert!((timeout - (3.0 + d / 1500.0).min(6.0)).abs() < 1e-5);
                } else if tier == 5 {
                    let near_seed = t5_seeds().iter().any(|s| (d / s.dist - 1.0).abs() <= 0.2 + 1e-4);
                    assert!(near_seed || (1800.0..=6991.7).contains(&d), "T5 distance {d}");
                    assert!(our.phys.vel.length() == 0.0 && our.boost <= 10.0);
                    assert!((3.1..=6.0 + 1e-5).contains(&timeout), "T5 timeout {timeout}");
                } else {
                    assert!((2000.0..=3000.0).contains(&d) && our.boost <= 33.0);
                    let v = our.phys.vel.length();
                    assert!((1000.0 - 1e-2..=1500.0 + 1e-2).contains(&v) && our.phys.vel.dot(our.phys.rot_mat.x_axis) > 0.99 * v, "forward {v}");
                    assert!((timeout - (3.0 + d / 1500.0).min(6.0)).abs() < 1e-5);
                }
                inside += usize::from((gap - d).abs() < 1.0);
                let ts = t.phys.vel.length();
                if tier < 2 || tier == 5 { assert_eq!(ts, 0.0) } else { assert!((600.0 - 1e-2..=1400.0 + 1e-2).contains(&ts)) }
                assert!(in_field(t.phys.pos));
            }
            // T5's longest seed (6992 x 1.2 = 8.4k uu) does not always fit after 64 placement tries: clamped (closer) ~2-3%
            assert!(inside > if tier == 5 { 950 } else { 990 }, "tier {tier}: {inside}/1000 targets unclamped");
        }
    }

    #[test]
    fn tier_promotes_and_demotes_on_the_window() {
        let mut t = TierState::default();
        for i in 0..999 {
            assert_eq!(t.record(0, i % 2 == 0, 1000, 0.5, 0.2), 0);
        }
        assert_eq!(t.record(0, true, 1000, 0.5, 0.2), 1, "500 / 1000 = 50% promotes");
        assert!(t.window.is_empty());
        assert_eq!(t.record(0, true, 1000, 0.5, 0.2), 1, "a stale T0 episode is not counted");
        assert!(t.window.is_empty());
        for _ in 0..1000 {
            t.record(1, false, 1000, 0.5, 0.2);
        }
        assert_eq!(t.tier, 0, "0% demotes");
        for _ in 0..1000 {
            t.record(0, false, 1000, 0.5, 0.2);
        }
        assert_eq!(t.tier, 0, "never below T0");
        let mut top = TierState { tier: MAX_TIER, window: VecDeque::new() };
        for _ in 0..1000 {
            top.record(MAX_TIER, true, 1000, 0.5, 0.2);
        }
        assert_eq!(top.tier, MAX_TIER, "never above T5");
        let mut mid = TierState { tier: 2, window: VecDeque::new() };
        for i in 0..3000 {
            mid.record(2, i % 3 == 0, 1000, 0.5, 0.2);
        }
        assert_eq!(mid.tier, 2, "33% holds");
    }

    #[test]
    fn threat_window_pays_once_after_a_real_threat() {
        let mut w = ThreatWin::default();
        assert!(!w.step(0.0, false, 0.5) && !w.open(), "no threat: nothing");
        assert!(!w.step(0.1, true, 0.5) && w.open(), "opens, no pay yet");
        assert!(!w.step(0.2, true, 0.5));
        assert!(w.step(0.3, false, 0.5), "gap opens: pay");
        assert!(!w.step(0.4, true, 0.5) && !w.step(0.5, false, 0.5), "once");
        let mut h = ThreatWin::default();
        h.step(1.0, true, 0.5);
        assert!(!h.step(1.4, true, 0.5));
        assert!(h.step(1.5, true, 0.5), "0.5 s passed: pay");
        assert_eq!(time_to_contact(Vec3A::ZERO, Vec3A::new(1000.0, 0.0, 0.0), Vec3A::new(1118.0, 0.0, 0.0), Vec3A::ZERO), Some(1.0));
        assert_eq!(time_to_contact(Vec3A::ZERO, Vec3A::new(-1000.0, 0.0, 0.0), Vec3A::new(1118.0, 0.0, 0.0), Vec3A::ZERO), None);
    }

    /// Defense pay through update: +30 once after a threat window, -120 once on the demo (episode ends), never anything else;
    /// offense: 150 + 100 (1 - t / T) once on the demo.
    #[test]
    fn bonuses_pay_once() {
        let a = arena();
        let base = gs(&a);
        let mut ep = DemoEp::defense(&DemoDefenseDrill::default(), 0, 1, 0, 1);
        let mut s = base.clone();
        let mut paid = Vec::new();
        let step = |ep: &mut DemoEp, s: &mut GameState, tick: u64, threat: bool, demoed: bool| {
            s.tick_count = tick;
            s.cars[0].1.phys.pos = Vec3A::new(0.0, 0.0, 17.0);
            s.cars[0].1.phys.vel = Vec3A::ZERO;
            s.cars[1].1.phys.pos = Vec3A::new(if threat { 600.0 } else { 3000.0 }, 0.0, 17.0);
            s.cars[1].1.phys.vel = Vec3A::new(-2300.0, 0.0, 0.0);
            s.cars[1].1.is_supersonic = true;
            s.cars[0].1.is_demoed = demoed;
            s.cars[0].1.demo_respawn_timer = if demoed { 3.0 } else { 0.0 };
            ep.update(s);
            ep.bonus[0]
        };
        paid.push(step(&mut ep, &mut s, 4, false, false));
        paid.push(step(&mut ep, &mut s, 8, true, false));
        paid.push(step(&mut ep, &mut s, 12, false, false));
        paid.push(step(&mut ep, &mut s, 16, true, false));
        paid.push(step(&mut ep, &mut s, 20, false, false));
        assert_eq!(paid, vec![0.0, 0.0, 30.0, 0.0, 0.0]);
        assert!(ep.end.is_none());
        assert_eq!(step(&mut ep, &mut s, 24, false, true), -120.0);
        assert_eq!(ep.end, Some(End::Demoed));
        assert!(ep.truncated());
        assert_eq!(step(&mut ep, &mut s, 28, false, true), 0.0, "ended: no more pay");
        // survive is never paid without a threat window
        let mut q = DemoEp::defense(&DemoDefenseDrill::default(), 0, 1, 0, 1);
        let total: f64 = (1..=200).map(|k| step(&mut q, &mut s, k * 4, false, false)).sum();
        assert_eq!(total, 0.0);
        assert_eq!(q.end, Some(End::Timeout), "3.5 s");
        // offense
        let cfg = DemoOffenseDrill::default();
        let mut o = DemoEp::offense(&cfg, 0, cfg.timeout(0, 1500.0), 0, 1, 0, 2);
        assert!((o.timeout_s - 4.0).abs() < 1e-6, "T0: min(6, 3 + 1500 / 1500)");
        let mut t = base.clone();
        t.cars[0].1.phys.pos = Vec3A::new(0.0, 0.0, 17.0);
        t.cars[1].1.phys.pos = Vec3A::new(100.0, 0.0, 17.0);
        o.prev_target = t.cars[1].1.phys.pos;
        t.tick_count = 180;
        o.update(&t);
        assert_eq!(o.bonus[0], 0.0);
        t.tick_count = 184;
        t.cars[1].1.is_demoed = true;
        o.update(&t);
        let want = 150.0 + 100.0 * f64::from(1.0 - (184.0f32 / 120.0) / 4.0);
        assert!((o.bonus[0] - want).abs() < 1e-3, "{} vs {want}", o.bonus[0]);
        assert_eq!(o.end, Some(End::Demo));
        t.tick_count = 188;
        o.update(&t);
        assert_eq!(o.bonus[0], 0.0);
        assert_eq!(o.offense_outcome().map(|x| (x.0, x.1)), Some((0, true)));
    }

    /// Steering: T5 timeouts. A draw at a seed's exact distance: min(6, 1.2 x Titan's time) (G1 / G2 / G4: 3.12 / 5.56 / 5.24 s);
    /// a jittered draw: min(6, max(3.5, 1.2 x d / v_eff)), v_eff = straight dist / time; uniform draws use the nearest seed's v_eff.
    #[test]
    fn t5_timeouts_exact_and_jittered() {
        let cfg = DemoOffenseDrill::default();
        let want = [3.1212f32, 5.5608, 5.2392];
        for (s, w) in t5_seeds().iter().zip(want) {
            assert!((cfg.t5_timeout_for(s, s.dist, true) - w).abs() < 1e-3, "exact {s:?}");
        }
        let g1 = t5_seeds()[0];
        // G1 v_eff = 1097.5 / 2.601 = 422 uu/s: 1.2 x 1100 / 422 = 3.13 -> floor 3.5; 1.2 x 1239 / 422 = 3.52
        assert!((cfg.t5_timeout_for(&g1, 1100.0, false) - 3.5).abs() < 1e-5);
        assert!((cfg.t5_timeout_for(&g1, 1239.0, false) - 1.2 * 1239.0 / g1.v_eff()).abs() < 1e-4);
        // exact G1 is under the 3.5 floor (the floor is for jittered draws only)
        assert!(cfg.t5_timeout_for(&g1, g1.dist, true) < 3.5);
        let g2 = t5_seeds()[1];
        assert!((cfg.t5_timeout_for(&g2, g2.dist * 1.2, false) - 6.0).abs() < 1e-5, "capped at 6");
        // draws: exact ones hit a seed distance with its exact timeout, others follow the jittered rule
        let mut rng = SmallRng::seed_from_u64(9);
        let (mut exact, mut other) = (0, 0);
        for _ in 0..4000 {
            let (d, _, t) = cfg.t5_draw(&mut rng);
            if let Some(s) = t5_seeds().iter().find(|s| s.dist == d) {
                exact += 1;
                assert!((t - cfg.t5_timeout_for(s, d, true)).abs() < 1e-6);
            } else {
                other += 1;
                let near = t5_seeds().iter().map(|s| (s, cfg.t5_timeout_for(s, d, false))).any(|(_, w)| (t - w).abs() < 1e-5);
                assert!(near && (3.5..=6.0).contains(&t), "jittered / uniform {d} -> {t}");
            }
        }
        // seed share 0.5 x exact share 0.5 = 25% exact draws
        assert!((800..1200).contains(&exact) && other > 2500, "{exact} / {other}");
    }

    /// Chiefs' seed geometry: the three T5 seeds as in t5_seed_geometry.csv (straight line to the victim at the hit, bearing off
    /// Titan's standstill heading, elapsed time; straight-line speeds 422 / 1509 / 1142 uu/s), and an exact draw puts the target at
    /// that distance and +- that bearing off our nose.
    #[test]
    fn t5_seeds_match_chiefs_csv() {
        let s = t5_seeds();
        let want = [(1097.5f32, 160.5f32, 2.601f32, 422.0f32), (6991.7, -87.9, 4.634, 1508.6), (4983.6, -154.6, 4.366, 1141.5)];
        assert_eq!(s.len(), 3);
        for (x, (d, b, t, v)) in s.iter().zip(want) {
            assert!((x.dist - d).abs() < 0.05 && (x.bearing.unwrap().to_degrees() - b).abs() < 1e-3 && (x.time_s - t).abs() < 1e-4, "{x:?}");
            assert!((x.v_eff() - v).abs() < 1.0, "straight-line speed {} vs {v}", x.v_eff());
        }
        let cfg = DemoOffenseDrill { t5_seed_share: 1.0, t5_exact_share: 1.0, ..DemoOffenseDrill::default() };
        let mut rng = SmallRng::seed_from_u64(11);
        let mut checked = 0;
        for _ in 0..300 {
            let st = cfg.start(&mut rng, 5);
            let gap = (st.target.phys.pos - st.our.phys.pos).truncate().length();
            if (gap - st.d).abs() > 1.0 {
                continue; // clamped into the field
            }
            let seed = s.iter().find(|x| x.dist == st.d).expect("exact draw = a seed distance");
            let b = heading_err(st.our.phys.rot_mat.x_axis, st.target.phys.pos - st.our.phys.pos).abs();
            assert!((b - seed.bearing.unwrap().abs()).abs() < 1e-3, "bearing {} vs {:?}", b.to_degrees(), seed);
            assert!((st.timeout - cfg.t5_timeout_for(seed, st.d, true)).abs() < 1e-6);
            checked += 1;
        }
        assert!(checked > 200, "{checked}");
    }

    /// Emmett item 5: in 2v2 the two extra cars sit the drill out (demoed past the timeout), and only the scripted car's demo of our
    /// car (defense) / our car's demo of the target (offense) counts; a third car's demo ends it unpaid and is not a tier result.
    #[test]
    fn third_cars_parked_and_their_demos_do_not_count() {
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        let mut a = Arena::new(GameMode::Soccar);
        for t in [Team::Blue, Team::Orange, Team::Blue, Team::Orange] {
            a.add_car(t, CarBodyConfig::OCTANE);
        }
        a.reset_to_random_kickoff(Some(1));
        park_others(&mut a, 0, 1, 3.5);
        for _ in 0..(4 * 120) {
            a.step_tick();
        }
        let s = gs(&a);
        assert!((2..4).all(|i| s.cars[i].1.is_demoed), "still out after 4 s (> 3.5 s timeout)");
        assert!(!s.cars[0].1.is_demoed && !s.cars[1].1.is_demoed);
        // defense: car 3 (not the chaser, car 1) is the nearest to our car when it is demoed -> OtherDemo, no -120
        let mut base = gs(&a);
        for (i, x) in [(0, 0.0f32), (1, 3000.0), (2, -3000.0), (3, 150.0)] {
            base.cars[i].1.phys.pos = Vec3A::new(x, 0.0, 17.0);
            base.cars[i].1.is_demoed = false;
            base.cars[i].1.demo_respawn_timer = 0.0;
        }
        let mut ep = DemoEp::defense(&DemoDefenseDrill::default(), 0, 1, 0, 1);
        let mut s = base.clone();
        s.tick_count = 4;
        ep.update(&s);
        s.tick_count = 8;
        s.cars[0].1.is_demoed = true;
        ep.update(&s);
        assert_eq!((ep.bonus[0], ep.end), (0.0, Some(End::OtherDemo)));
        // ... and the chaser at 150 uu demoing it -> -120
        let mut ep = DemoEp::defense(&DemoDefenseDrill::default(), 0, 1, 0, 1);
        let mut s = base.clone();
        s.cars[1].1.phys.pos = Vec3A::new(-150.0, 0.0, 17.0);
        s.cars[3].1.phys.pos = Vec3A::new(2000.0, 0.0, 17.0);
        s.tick_count = 4;
        ep.update(&s);
        s.tick_count = 8;
        s.cars[0].1.is_demoed = true;
        ep.update(&s);
        assert_eq!((ep.bonus[0], ep.end), (-120.0, Some(End::Demoed)));
        // offense: the target (car 1) demoed by our teammate (car 2) next to it -> OtherDemo, no pay, no tier result
        let cfg = DemoOffenseDrill::default();
        let mut o = DemoEp::offense(&cfg, 0, 4.0, 0, 1, 0, 2);
        let mut t = base.clone();
        t.cars[0].1.phys.pos = Vec3A::new(-2000.0, 0.0, 17.0);
        t.cars[1].1.phys.pos = Vec3A::new(500.0, 0.0, 17.0);
        t.cars[2].1.phys.pos = Vec3A::new(400.0, 0.0, 17.0);
        t.tick_count = 4;
        o.update(&t);
        t.tick_count = 8;
        t.cars[1].1.is_demoed = true;
        o.update(&t);
        assert_eq!((o.bonus[0], o.end), (0.0, Some(End::OtherDemo)));
        assert!(o.offense_outcome().is_none(), "not counted for the tier");
    }

    /// Self-play fallback: without a frozen opponent the setters start no drill (a plain kickoff); with one, the scripted car is the
    /// opponent's car and our car is the other one.
    #[test]
    fn scripted_car_is_the_opponent_never_a_learner() {
        struct Si(Option<DemoEp>, SmallRng);
        impl SharedInfoRng for Si {
            type Rng = SmallRng;
            fn rng(&mut self) -> &mut SmallRng {
                &mut self.1
            }
        }
        impl SetterLog for Si {
            fn record_setter(&mut self, _c: &'static str, _l: &[&'static str]) {}
            fn start_demo_drill(&mut self, ep: DemoEp) {
                self.0 = Some(ep);
            }
        }
        let mut a = arena();
        let mut si = Si(None, SmallRng::seed_from_u64(1));
        DemoDefenseDrill::default().apply_with(&mut a, &mut si, None);
        DemoOffenseDrill::default().apply_with(&mut a, &mut si, None);
        assert!(si.0.is_none(), "self-play: no drill");
        for opp in [0usize, 1] {
            DemoDefenseDrill::default().apply_with(&mut a, &mut si, Some(opp));
            let e = si.0.take().expect("defense");
            assert_eq!((e.scripted, e.learner), (opp, 1 - opp));
            assert_eq!(a.get_car_state(opp).boost, 100.0);
            DemoOffenseDrill::default().apply_with(&mut a, &mut si, Some(opp));
            let e = si.0.take().expect("offense");
            assert_eq!((e.scripted, e.learner), (opp, 1 - opp));
            assert!(a.get_car_state(1 - opp).phys.vel.length() < 50.0);
        }
        // pre_physics stops scripting when the rollout has no frozen opponent on that team
        let s = gs(&a);
        let mut ep = DemoEp::defense(&DemoDefenseDrill::default(), 0, 1, 0, 1);
        if scripted_team() != Some(1) {
            a.set_car_controls(1, CarControls::DEFAULT);
            ep.pre_physics(&mut a, &s);
            assert_eq!(ep.end, Some(End::OppChanged));
            assert_eq!(*a.get_car_controls(1), CarControls::DEFAULT, "untouched");
        }
    }

    /// The scripted chaser (default knobs, 100 boost) demos a parked car from the synthetic starts: rate over 200 episodes.
    #[test]
    fn chaser_demos_a_stationary_car() {
        let mut a = arena();
        let cfg = DemoDefenseDrill { our_speed: [0.0, 0.0], ball_threat_share: 0.0, ..DemoDefenseDrill::default() };
        let mut rng = SmallRng::seed_from_u64(77);
        let (mut demos, mut t_sum, n) = (0, 0.0f32, 200);
        for k in 0..n {
            a.reset_to_random_kickoff(Some(k));
            let (our, ch, ball) = cfg.synth_start(&mut rng, 0);
            put(&mut a, 0, our);
            put(&mut a, 1, ch);
            a.set_ball_state(ball);
            let mut ep = DemoEp::defense(&cfg, 0, 1, a.tick_count(), k);
            run(&mut a, &mut ep);
            if ep.end == Some(End::Demoed) {
                demos += 1;
                t_sum += ep.end_s;
            }
        }
        let rate = f64::from(demos) / n as f64;
        eprintln!("chaser vs parked car: {demos}/{n} demos ({:.1}%), mean time {:.2} s", rate * 100.0, t_sum / demos.max(1) as f32);
        assert!(rate >= 0.6, "chaser demo rate {rate}");
    }
}



#[cfg(test)]
mod probe {
    use super::*;
    use rlgymppo_utils::rlgym::rocketsim::{CarBodyConfig, GameMode, Team, init};

    fn arena(n: usize) -> Arena {
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        let mut a = Arena::new(GameMode::Soccar);
        for k in 0..n {
            a.add_car(if k % 2 == 0 { Team::Blue } else { Team::Orange }, CarBodyConfig::OCTANE);
        }
        a
    }

    /// Car 0 drives into a parked car 1 at `speed` (set state, throttle + boost held so it stays at speed): demoed?
    fn ram(speed: f32) -> bool {
        let mut a = arena(2);
        a.reset_to_random_kickoff(Some(1));
        let mut c = grounded_car(Vec3A::new(0.0, -600.0, CAR_Z), Vec3A::Y, speed, 100.0);
        c.is_supersonic = speed >= 2200.0;
        put(&mut a, 0, c);
        put(&mut a, 1, grounded_car(Vec3A::new(0.0, 0.0, CAR_Z), Vec3A::X, 0.0, 0.0));
        // hold the speed with throttle only below 1410 / coast above (no boost so the speed stays where it was set)
        a.set_car_controls(0, CarControls { throttle: 1.0, ..CarControls::DEFAULT });
        for _ in 0..120 {
            a.step_tick();
            if a.get_car_state(1).is_demoed || a.get_car_state(1).demo_respawn_timer > 0.0 {
                return true;
            }
        }
        false
    }

    /// RocketSim (RocketGPU compat arena, the training physics): a demo needs the attacker supersonic (>= 2200 uu/s to enter,
    /// held down to 2100 with a grace timer); 2000 uu/s is a bump.
    #[test]
    fn demos_need_supersonic() {
        assert!(!ram(1400.0) && !ram(2000.0), "sub-supersonic hits bump");
        assert!(ram(2250.0), "supersonic hit demos");
    }

    /// Scripted runs from rest at TS4 (one control per 4 ticks). `flips`: a forward dodge cycle (jump 1 decision, release 1,
    /// jump + pitch -1, then wait for touchdown + 1 decision); boost held while the nose is level and boost lasts.
    /// Returns (s to 2200 uu/s = supersonic, s to demo-capable = supersonic and forward speed >= 2100, distance at that point).
    fn run(boost: f32, flips: bool, min_flip_speed: f32) -> (Option<f32>, Option<f32>, f32) {
        run_from(0.0, boost, flips, min_flip_speed)
    }

    /// [run] with our car already driving forward at `v0` uu/s.
    fn run_from(v0: f32, boost: f32, flips: bool, min_flip_speed: f32) -> (Option<f32>, Option<f32>, f32) {
        let mut a = arena(1);
        a.reset_to_random_kickoff(Some(2));
        put(&mut a, 0, grounded_car(Vec3A::new(0.0, -4000.0, CAR_Z), Vec3A::Y, v0, boost));
        a.set_ball_state(far_ball(Vec3A::new(-1.0, -1.0, 0.0), Vec3A::ZERO));
        let p0 = a.get_car_state(0).phys.pos;
        // no pad pickups: the car only spends its start boost
        let mut budget = boost;
        let (mut t_ss, mut t_demo, mut dist) = (None, None, 0.0);
        let mut phase = 0u32;
        for k in 0..(8 * 30) {
            let s = *a.get_car_state(0);
            let v = s.phys.vel.length();
            let fwd = s.phys.vel.dot(s.phys.rot_mat.x_axis);
            let t = k as f32 * 4.0 / 120.0;
            if t_ss.is_none() && s.is_supersonic {
                t_ss = Some(t);
            }
            if t_demo.is_none() && s.is_supersonic && fwd >= 2100.0 {
                t_demo = Some(t);
                dist = (s.phys.pos - p0).length();
                break;
            }
            let level = s.phys.rot_mat.x_axis.z.abs() < 0.2;
            let mut c = CarControls { throttle: 1.0, boost: level && s.boost > 0.0, ..CarControls::DEFAULT };
            if flips {
                phase = match phase {
                    0 if s.is_on_ground() && v >= min_flip_speed => { c.jump = true; 1 }
                    1 => 2,
                    2 => { c.jump = true; c.pitch = -1.0; 3 }
                    3 if s.is_on_ground() => 0,
                    p => p,
                };
                if phase == 3 && !s.is_on_ground() {
                    c.boost = false;
                }
            }
            a.set_car_controls(0, c);
            for _ in 0..4 {
                a.step_tick();
                let b = a.get_car_state(0).boost;
                if b > budget {
                    a.edit_car_state_full(0, |c| c.boost = budget);
                } else {
                    budget = b;
                }
            }
        }
        (t_ss, t_demo, dist)
    }

    /// Run: `cargo test --lib demo_drill::probe -- --ignored --nocapture`.
    #[test]
    #[ignore = "probe: prints time-to-supersonic numbers"]
    fn time_to_supersonic_from_rest() {
        for boost in [0.0f32, 10.0, 33.0, 100.0] {
            for (name, flips, min) in [("throttle+boost", false, 0.0), ("flips from rest", true, 0.0), ("flips from 1000", true, 1000.0), ("flips from 1400", true, 1400.0)] {
                let (ss, demo, d) = run(boost, flips, min);
                eprintln!("PROBE boost {boost:>5}: {name:<16} supersonic {ss:?} s, demo-capable {demo:?} s, at {d:.0} uu");
            }
        }
    }

    /// Emmett's T1+ starts: driving 1000-1500 uu/s on 0-33 boost. Run: `cargo test --lib demo_drill::probe -- --ignored --nocapture`.
    /// Emmett's item 6: T0's real starts (standstill, boost 0 / 25 / 50): time and distance to demo-capable, vs T0's 1000-2000 uu
    /// targets and min(6, 2 + d / 1500) = 2.67-3.33 s timeouts.
    #[test]
    #[ignore = "probe: prints numbers"]
    fn t0_standstill_starts() {
        for boost in [0.0f32, 25.0, 50.0] {
            for (name, flips) in [("throttle+boost", false), ("flips", true)] {
                let (ss, demo, d) = run_from(0.0, boost, flips, 0.0);
                eprintln!("PROBE T0 boost {boost:>4}: {name:<15} supersonic {ss:?} s, demo-capable {demo:?} s, at {d:.0} uu");
            }
        }
    }

    #[test]
    #[ignore = "probe: prints time-to-supersonic numbers"]
    fn time_to_supersonic_from_speed() {
        for v0 in [1000.0f32, 1250.0, 1500.0] {
            for boost in [0.0f32, 10.0, 20.0, 33.0] {
                for (name, flips) in [("throttle+boost", false), ("flips", true)] {
                    let (ss, demo, d) = run_from(v0, boost, flips, v0.min(1000.0));
                    eprintln!("PROBE v0 {v0:>5} boost {boost:>4}: {name:<15} supersonic {ss:?} s, demo-capable {demo:?} s, at {d:.0} uu");
                }
            }
        }
    }
}


