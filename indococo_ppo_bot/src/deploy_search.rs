//! Deploy entry + chain search for the RLBot pack (opt-in: `--chain-search`, `INDOCOCO_CHAIN_SEARCH=1` or a
//! `chain_search.on` file next to the exe). The same [`crate::chain_search`] code the offline A/B ran
//! (`indococo-train chain-search` with `CHAIN_SEARCH_ENTRY=1`), driven per physics frame from the agent's
//! [`rlgymppo_rlbot::TickHook`] on a copy of the enricher's shadow sim (stock RocketSim, `Clone`):
//!
//! * **Entry search**: when the policy starts a dash on a decision frame (the dash macro's 1-tick jump release, or a fresh
//!   dodge press right after a floor jump) and the arming gate passes, [`crate::chain_search::plan_entry`] picks the dodge
//!   direction + press delay (13 delays x 8 directions + the policy's own dash, 72-tick rollouts, touchdown pose score);
//!   its controls replace the policy's until the dodge lands or `ENTRY_HORIZON` ticks pass.
//! * **Chain search**: every armed (dash) landing opens [`crate::chain_search::Ctl`]'s 36-tick window; on its decision
//!   ticks [`crate::chain_search::plan`] searches the next link (press delay x direction x wait roll vs don't link).
//! * **Gate** ([`crate::chain_search::gate`], env `CHAIN_SEARCH_GATE*`): [`apply_default_gate`] sets the A/B-chosen default
//!   ([`DEFAULT_GATE`]) unless the env already sets one.
//!
//! Ticks are physics frame numbers. A press whose frame was skipped (the bot lagged) goes out on the next frame we see.
//! Every plan is timed; [`stats`] aggregates over all agents of the process (the self-test and the periodic console line).
use std::sync::{Mutex, OnceLock};

use rlgymppo_utils::rocketsim::{Arena, CarControls, Vec3A};

use crate::chain_search::{self as cs, Ctl, EntryCand, Scratch, Truth, Want, ENTRY_DELAYS, ENTRY_HORIZON, GROUND_DELAYS, GROUND_HORIZON, WAVEDASH};

/// Default arming gate for the pack: (ball distance uu, opponent-near-ball uu (0 = off), max closing speed uu/s).
/// Chosen from the Dec 11 offline A/B (replay-analysis/search_research/entry_search_ab_titan.md).
/// Chiefs' Titan closing-speed gate (ball >= 900 uu, closing speed <= 1700 uu/s, opponent term off): most chains
/// (4.4x plain in 1v1, 6.8x in 2v2) at a win-rate cost (43.2% / 40.7%). The safer d2500 gate (2500, 1000, inf) keeps
/// ~48% but only 1.6x chains in 1v1; Gene: chaining matters more. Override with CHAIN_SEARCH_GATE=1 CHAIN_SEARCH_GATE_*.
pub const DEFAULT_GATE: (f32, f32, f32) = (900.0, 0.0, 1700.0);

/// Is the deploy search on (`--chain-search` sets `INDOCOCO_CHAIN_SEARCH=1` before the agents start)?
#[must_use]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("INDOCOCO_CHAIN_SEARCH").is_ok_and(|v| v == "1"))
}

/// Sets `CHAIN_SEARCH_GATE*` to [`DEFAULT_GATE`] unless `CHAIN_SEARCH_GATE` is already set (then the env wins, e.g.
/// `CHAIN_SEARCH_GATE=0` for ungated). Call before any thread reads [`crate::chain_search::gate`].
pub fn apply_default_gate() {
    if std::env::var_os("CHAIN_SEARCH_GATE").is_some() {
        return;
    }
    let (d, o, c) = DEFAULT_GATE;
    // SAFETY: called from main before the agent threads start.
    unsafe {
        std::env::set_var("CHAIN_SEARCH_GATE", "1");
        std::env::set_var("CHAIN_SEARCH_GATE_DIST", d.to_string());
        std::env::set_var("CHAIN_SEARCH_GATE_OPP", o.to_string());
        if c.is_finite() {
            std::env::set_var("CHAIN_SEARCH_GATE_CLOSE", c.to_string());
        }
    }
}

/// Search threads shared by every agent of the process (`INDOCOCO_CHAIN_SEARCH_THREADS`, default min(8, cores)).
fn pool() -> &'static rayon::ThreadPool {
    static P: OnceLock<rayon::ThreadPool> = OnceLock::new();
    P.get_or_init(|| {
        let n = std::env::var("INDOCOCO_CHAIN_SEARCH_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get().min(8)));
        rayon::ThreadPoolBuilder::new().num_threads(n.max(1)).build().expect("chain search pool")
    })
}

#[must_use]
pub fn threads() -> usize {
    pool().current_num_threads()
}

/// Process-wide counters (all agents).
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub frames: usize,
    /// Dash intents seen on decision frames / blocked by the gate (ball near, opponent closing, closing too fast).
    pub entry_intents: usize,
    pub entry_blocked: [usize; 3],
    pub entry_plans: usize,
    /// Entry plans that replaced the policy's dash.
    pub entry_moved: usize,
    pub chain_plans: usize,
    /// Chain plans that committed a link.
    pub chain_links: usize,
    /// Dodges started while a search plan was in control (entry or chain).
    pub search_dodges: usize,
    /// Presses sent late because their frame was skipped.
    pub late_presses: usize,
    /// Every plan's wall time (ms), entry and chain.
    pub entry_ms: Vec<f64>,
    pub chain_ms: Vec<f64>,
}

fn stats_cell() -> &'static Mutex<Stats> {
    static S: OnceLock<Mutex<Stats>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(Stats::default()))
}

#[must_use]
pub fn stats() -> Stats {
    stats_cell().lock().map(|s| s.clone()).unwrap_or_default()
}

/// p-quantile (nearest rank) of a sample, NaN if empty.
#[must_use]
pub fn quantile(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s.get(((s.len() as f64 - 1.0).max(0.0) * p).round() as usize).copied().unwrap_or(f64::NAN)
}

/// One-line summary (console / self-test).
#[must_use]
pub fn summary(s: &Stats) -> String {
    let all: Vec<f64> = s.entry_ms.iter().chain(&s.chain_ms).copied().collect();
    format!(
        "chain_search: entry intents {} (blocked near/opp/fast {:?}), entry plans {} (moved {}), chain plans {} (link {}), \
         search dodges {}, late presses {}, plan ms p50 {:.1} p90 {:.1} p99 {:.1} max {:.1} (entry p99 {:.1}, chain p99 {:.1}), threads {}",
        s.entry_intents, s.entry_blocked, s.entry_plans, s.entry_moved, s.chain_plans, s.chain_links, s.search_dodges, s.late_presses,
        quantile(&all, 0.5), quantile(&all, 0.9), quantile(&all, 0.99), all.iter().copied().fold(f64::NAN, f64::max),
        quantile(&s.entry_ms, 0.99), quantile(&s.chain_ms, 0.99), threads()
    )
}

/// The policy started a dash: jump pressed with a forward / side dodge direction right after a floor jump (the
/// trainer's `fresh` intent; the macro-release intent comes in as `released`).
#[must_use]
fn fresh_dash(policy: &CarControls, prev_sent_jump: bool, st: &rlgymppo_utils::rocketsim::CarState) -> bool {
    let dodge = policy.pitch <= 0.0 && policy.pitch.abs() + policy.yaw.abs() + policy.roll.abs() >= 0.5;
    policy.jump
        && dodge
        && !prev_sent_jump
        && st.has_jumped
        && !st.has_flipped
        && !st.has_double_jumped
        && !st.is_on_ground()
        && !st.is_demoed
        && st.phys.pos.z < cs::DODGE_MAX_Z
}

/// Controls on tick `age` of an entry plan whose press may have been skipped: the press goes out on the first frame at or
/// after its delay (`pressed` tracks it), drive only otherwise. Returns (controls, pressed now, pressed late).
#[must_use]
pub fn entry_frame(c: EntryCand, age: usize, base: &CarControls, pressed: bool) -> (CarControls, bool, bool) {
    let at = ENTRY_DELAYS[c.delay];
    if !pressed && age >= at {
        (cs::entry_ctl(c, at, base), true, age > at)
    } else {
        // before or after the press: the policy's drive inputs only (entry_ctl off its press tick)
        (cs::entry_ctl(c, at + 1, base), false, false)
    }
}

/// The policy pressed a fresh ground jump while driving forward on flat floor (open-field / kickoff front-flip
/// intent, not an aerial lean-back or already supersonic).
#[must_use]
fn ground_flip_intent(policy: &CarControls, prev_sent_jump: bool, st: &rlgymppo_utils::rocketsim::CarState) -> bool {
    if !policy.jump || prev_sent_jump || policy.pitch > 0.1 {
        return false;
    }
    if !st.is_on_ground() || st.is_demoed || st.phys.pos.z >= 25.0 || st.phys.rot_mat.z_axis.z <= 0.9 {
        return false;
    }
    let fwd = st.phys.vel.dot(st.phys.rot_mat.x_axis);
    fwd >= 350.0 && st.phys.vel.length() < 2150.0
}

/// Low-speed acceleration trigger (Gene + Emmett): driving straight forward on flat floor at 350..=1400 uu/s with the
/// throttle on, not steering hard, not pitching and low boost. A chain dash is an acceleration mechanic, so this
/// starts the same hop + wavedash search without the policy having pressed jump. Boost is 0..100 (CarState.boost).
#[must_use]
fn low_vel_accel_intent(policy: &CarControls, st: &rlgymppo_utils::rocketsim::CarState) -> bool {
    st.is_on_ground() && low_vel_accel_ok(policy, st)
}

/// [low_vel_accel_intent] minus the ground-contact flag (a private cache field, so it can't be set in tests).
#[must_use]
fn low_vel_accel_ok(policy: &CarControls, st: &rlgymppo_utils::rocketsim::CarState) -> bool {
    if st.is_demoed || st.phys.pos.z >= 25.0 || st.phys.rot_mat.z_axis.z <= 0.9 {
        return false;
    }
    if !(policy.throttle > 0.5 && policy.steer.abs() < 0.3 && policy.pitch <= 0.1 && st.boost < 50.0) {
        return false;
    }
    let fwd = st.phys.vel.dot(st.phys.rot_mat.x_axis);
    fwd >= 350.0 && st.phys.vel.length() <= 1400.0
}

/// Stationary centre ball = a kickoff (the ground-entry search must never replace the kickoff flip).
#[must_use]
pub fn is_kickoff(ball_pos: Vec3A, ball_vel: Vec3A) -> bool {
    ball_pos.x.abs() < 10.0 && ball_pos.y.abs() < 10.0 && ball_vel.length() < 50.0
}

/// Ticks after a dodge landing during which no ground entry starts (0.5 s: the chain link window must finish first).
const LAND_LOCKOUT: usize = 60;
/// Ticks between low-velocity trigger plans (0.75 s) so a rejected / finished plan doesn't re-search every decision.
const LOW_VEL_COOLDOWN: usize = 90;
/// Extra ticks a ground-entry dodge press may wait for the car to sink to z <= GROUND_PRESS_Z (the 3 live pops that fired
/// at z 30-34.5 bounced mid-dodge; clean dashes pressed at z 25-28).
const GROUND_PRESS_WAIT: usize = 3;
const GROUND_PRESS_Z: f32 = 28.5;

/// Hold the ground-entry dodge press this tick (pre-dash lean continues)? Only while descending above GROUND_PRESS_Z, for at
/// most GROUND_PRESS_WAIT ticks past the planned press tick `at`.
#[must_use]
fn ground_press_wait(age: usize, at: usize, z: f32, vz: f32) -> bool {
    age >= at && age < at + GROUND_PRESS_WAIT && z > GROUND_PRESS_Z && vz < 0.0
}

/// Controls on tick `age` of a ground-jump entry plan: 1-tick tap jump at age 0, gentle nose-up hop, and wavedash
/// press on the first frame at or after GROUND_DELAYS[c.delay] (`pressed` tracks the dodge press).
#[must_use]
pub fn ground_entry_frame(c: EntryCand, age: usize, base: &CarControls, pressed: bool) -> (CarControls, bool, bool) {
    let at = GROUND_DELAYS[c.delay];
    if age == 0 {
        (cs::ground_entry_ctl(c, 0, base), false, false)
    } else if !pressed && age >= at {
        (cs::ground_entry_ctl(c, at, base), true, age > at)
    } else if age < at {
        (cs::ground_entry_ctl(c, age, base), false, false)
    } else {
        (cs::ground_entry_ctl(c, at + 1, base), false, false)
    }
}

/// Per-agent search state ([`rlgymppo_rlbot::TickHook`]).
#[derive(Default)]
pub struct DeploySearch {
    scratch: Scratch,
    truth: Option<Truth>,
    last_start: Option<usize>,
    ctl: Ctl,
    /// Entry plan in force: (candidate or None = keep the policy's dash, decision frame, policy controls, pressed, ground).
    entry: Option<(Option<EntryCand>, usize, CarControls, bool, bool)>,
    /// Chain commit bookkeeping: (decision frame, policy controls at the decision, press sent).
    chain: Option<(usize, CarControls, bool)>,
    prev_sent_jump: bool,
    /// Tick of the last dodge landing (post-dash lockout for ground entries).
    last_land: Option<usize>,
    /// Tick of the last low-velocity trigger plan (cooldown).
    last_low_vel_plan: Option<usize>,
    /// The current ground-entry press waited for z <= GROUND_PRESS_Z (not a skipped-frame late press).
    ground_waited: bool,
}

impl DeploySearch {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl rlgymppo_rlbot::TickHook for DeploySearch {
    fn tick(&mut self, frame: u32, arena: &Arena, car: usize, decided: bool, released: bool, policy: CarControls, send: &mut CarControls) {
        let t = frame as usize;
        let st = *arena.get_car_state(car);
        let mut st_add = Stats { frames: 1, ..Stats::default() };
        // Stage 0 truth on the state after the last tick (one truth step per frame seen)
        match self.truth.as_mut() {
            None => self.truth = Some(Truth::new(&st, false)),
            Some(tr) => {
                let (s, l) = tr.tick(&st);
                if s {
                    self.last_start = Some(t);
                    let entry_in_control = self.entry.is_some_and(|(c, _, _, p, _)| c.is_some() && p);
                    st_add.search_dodges += usize::from(entry_in_control || self.chain.is_some_and(|(_, _, p)| p));
                }
                let armed = l && self.last_start.is_some_and(|s0| t.saturating_sub(s0) <= WAVEDASH);
                if l {
                    (self.last_start, self.entry, self.last_land) = (None, None, Some(t));
                }
                self.ctl.observe(t, s, l, armed);
                if self.ctl.commit.is_none() {
                    self.chain = None;
                }
            }
        }
        let mut out: Option<CarControls> = None;
        // entry search on a dash intent (airborne wavedash or open-field ground jump) at a decision
        let entry_free = self.entry.is_none_or(|(_, t0, _, _, g)| t >= t0 + if g { GROUND_HORIZON } else { ENTRY_HORIZON });
        let air_intent = released || fresh_dash(&policy, self.prev_sent_jump, &st);
        // ground entries (policy jump or low-velocity trigger) wait out an open chain window and 0.5 s after any dodge landing
        let locked = !matches!(self.ctl.want(t), Want::Policy) || self.last_land.is_some_and(|l0| t.saturating_sub(l0) < LAND_LOCKOUT);
        let free_ground = !air_intent && self.ctl.commit.is_none() && !locked;
        let policy_ground = free_ground && ground_flip_intent(&policy, self.prev_sent_jump, &st);
        let low_vel = !policy_ground
            && free_ground
            && !policy.jump
            && self.last_low_vel_plan.is_none_or(|p| t.saturating_sub(p) >= LOW_VEL_COOLDOWN)
            && low_vel_accel_intent(&policy, &st);
        let ground_intent = policy_ground || low_vel;
        if decided && entry_free && (air_intent || ground_intent) {
            let a = arena.get_arena_state();
            // never hijack a kickoff (stationary centre ball)
            let kickoff = ground_intent && is_kickoff(a.ball.phys.pos, a.ball.phys.vel);
            st_add.entry_intents += usize::from(!kickoff);
            let team = a.cars.iter().find(|(i, _)| i.idx == car).map_or(a.cars[car].0.team, |(i, _)| i.team);
            let opps: Vec<_> = a.cars.iter().filter(|(i, _)| i.team != team).map(|(_, s)| (s.phys.pos, s.phys.vel)).collect();
            let why = cs::gate_block(&cs::gate(), (st.phys.pos, st.phys.vel), (a.ball.phys.pos, a.ball.phys.vel), &opps);
            if kickoff {
                // locked out: the policy's own kickoff runs
            } else if why == 0 {
                let c0 = std::time::Instant::now();
                let ep = if ground_intent {
                    cs::plan_ground_entry(arena, car, policy, pool(), &mut self.scratch)
                } else {
                    cs::plan_entry(arena, car, policy, released, pool(), &mut self.scratch)
                };
                st_add.entry_ms.push(c0.elapsed().as_secs_f64() * 1e3);
                st_add.entry_plans += 1;
                st_add.entry_moved += usize::from(ep.cand.is_some());
                self.entry = Some((ep.cand, t, policy, false, ground_intent));
                self.ground_waited = false;
                if low_vel {
                    self.last_low_vel_plan = Some(t);
                }
            } else {
                st_add.entry_blocked[usize::from(why).clamp(1, 3) - 1] += 1;
            }
        }
        if let Some((Some(c), t0, base, pressed, ground)) = self.entry
            && t < t0 + if ground { GROUND_HORIZON } else { ENTRY_HORIZON }
        {
            let (ctl, now, late) = if ground {
                let (age, at) = (t - t0, GROUND_DELAYS[c.delay]);
                if !pressed && ground_press_wait(age, at, st.phys.pos.z, st.phys.vel.z) {
                    // still above the clean-dash height: keep the pre-dash lean one more tick (no boost, no press)
                    self.ground_waited = true;
                    (cs::ground_entry_ctl(c, at - 1, &base), false, false)
                } else {
                    let (ctl, now, late) = ground_entry_frame(c, age, &base, pressed);
                    (ctl, now, late && !self.ground_waited)
                }
            } else {
                entry_frame(c, t - t0, &base, pressed)
            };
            st_add.late_presses += usize::from(late);
            self.entry = Some((Some(c), t0, base, pressed || now, ground));
            out = Some(ctl);
        } else {
            // chain search in an armed window
            let mut w = self.ctl.want(t);
            if let Want::Plan(md) = w {
                let c0 = std::time::Instant::now();
                let p = cs::plan(arena, car, policy, md, pool(), &mut self.scratch);
                st_add.chain_ms.push(c0.elapsed().as_secs_f64() * 1e3);
                st_add.chain_plans += 1;
                st_add.chain_links += usize::from(p.link.is_some());
                self.ctl.decide(t, &p, policy);
                self.chain = p.link.map(|_| (t, policy, false));
                w = self.ctl.want(t);
            }
            if let (Some((c, t0)), Some((_, base, sent))) = (self.ctl.commit, self.chain) {
                // the press goes out on the first frame at or after its delay (a skipped frame must not drop it)
                let age = t - t0;
                if !sent && age >= c.delay {
                    st_add.late_presses += usize::from(age > c.delay);
                    self.chain = Some((t0, base, true));
                    out = Some(cs::cand_ctl(c, c.delay, &base));
                } else if let Want::Ctl(ctl) = w {
                    out = Some(CarControls { jump: false, ..ctl });
                }
            } else if let Want::Ctl(ctl) = w {
                out = Some(ctl);
            }
        }
        if let Some(c) = out {
            *send = c;
        }
        self.prev_sent_jump = send.jump;
        if let Ok(mut s) = stats_cell().lock() {
            s.frames += st_add.frames;
            s.entry_intents += st_add.entry_intents;
            for k in 0..3 {
                s.entry_blocked[k] += st_add.entry_blocked[k];
            }
            s.entry_plans += st_add.entry_plans;
            s.entry_moved += st_add.entry_moved;
            s.chain_plans += st_add.chain_plans;
            s.chain_links += st_add.chain_links;
            s.search_dodges += st_add.search_dodges;
            s.late_presses += st_add.late_presses;
            s.entry_ms.extend(st_add.entry_ms);
            s.chain_ms.extend(st_add.chain_ms);
            let n = s.entry_plans + s.chain_plans;
            if n > 0 && (st_add.entry_plans + st_add.chain_plans) > 0 && n % 50 == 0 {
                eprintln!("indococo-rlbot: {}", summary(&s));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_press_is_never_dropped() {
        let base = CarControls { throttle: 1.0, ..CarControls::DEFAULT };
        let c = EntryCand { delay: 2, dir: 0 }; // press at tick 4
        let (a, now, late) = entry_frame(c, 1, &base, false);
        assert!(!a.jump && !now && !late); // before the press
        let (a, now, late) = entry_frame(c, 4, &base, false);
        assert!(a.jump && now && !late); // on time
        let (a, now, late) = entry_frame(c, 6, &base, false);
        assert!(a.jump && now && late); // frame 4 skipped: still pressed, once
        let (a, now, _) = entry_frame(c, 7, &base, true);
        assert!(!a.jump && !now); // after the press: drive only
        assert!((quantile(&[3.0, 1.0, 2.0], 0.5) - 2.0).abs() < 1e-9 && quantile(&[], 0.5).is_nan());
    }

    #[test]
    fn ground_entry_never_boosts_through_the_hop() {
        let base = CarControls { throttle: 1.0, boost: true, ..CarControls::DEFAULT };
        let c = EntryCand { delay: 1, dir: 2 };
        let at = GROUND_DELAYS[1];
        for t in [0, 1, 10, at - 1, at] {
            assert!(!cs::ground_entry_ctl(c, t, &base).boost, "boost on at hop tick {t}");
        }
        assert!(cs::ground_entry_ctl(c, at + 1, &base).boost); // policy drive resumes after the press
        assert!(!ground_entry_frame(c, at, &base, false).0.boost && !ground_entry_frame(c, 5, &base, false).0.boost);
    }

    #[test]
    fn kickoff_lockout_and_press_wait() {
        let v = Vec3A::new;
        assert!(is_kickoff(v(0.0, 0.0, 93.0), Vec3A::ZERO));
        assert!(!is_kickoff(v(0.0, 0.0, 93.0), v(0.0, 300.0, 0.0))); // moving ball
        assert!(!is_kickoff(v(500.0, 0.0, 93.0), Vec3A::ZERO)); // off-centre ball
        // press waits only while descending above 28.5, from the planned tick, for at most 3 ticks
        assert!(ground_press_wait(82, 82, 31.0, -50.0) && ground_press_wait(84, 82, 31.0, -50.0));
        assert!(!ground_press_wait(81, 82, 31.0, -50.0) && !ground_press_wait(85, 82, 31.0, -50.0));
        assert!(!ground_press_wait(82, 82, 28.0, -50.0) && !ground_press_wait(82, 82, 31.0, 20.0));
    }

    #[test]
    fn low_vel_accel_gate() {
        use rlgymppo_utils::rocketsim::{CarState, Mat3A};
        let car = |vx: f32, boost: f32| {
            let mut st = CarState::DEFAULT;
            (st.phys.pos, st.phys.vel, st.phys.rot_mat, st.boost) = (Vec3A::new(0.0, -3000.0, 17.0), Vec3A::new(vx, 0.0, 0.0), Mat3A::IDENTITY, boost);
            st
        };
        let p = CarControls { throttle: 1.0, ..CarControls::DEFAULT };
        assert!(low_vel_accel_ok(&p, &car(800.0, 20.0))); // slow straight low-boost drive
        assert!(!low_vel_accel_ok(&p, &car(1600.0, 20.0))); // too fast
        assert!(!low_vel_accel_ok(&p, &car(200.0, 20.0))); // too slow
        assert!(!low_vel_accel_ok(&p, &car(800.0, 80.0))); // high boost (0..100 scale)
        assert!(!low_vel_accel_ok(&CarControls { steer: 0.6, ..p }, &car(800.0, 20.0))); // sharp steer
        assert!(!low_vel_accel_ok(&CarControls { throttle: 0.2, ..p }, &car(800.0, 20.0))); // no throttle
        assert!(!low_vel_accel_ok(&CarControls { pitch: 0.5, ..p }, &car(800.0, 20.0))); // pitching
    }

    #[test]
    fn ground_entry_frame_fires_tap_then_dash() {
        let base = CarControls { jump: true, throttle: 1.0, ..CarControls::DEFAULT };
        let c = EntryCand { delay: 1, dir: 2 }; // press at GROUND_DELAYS[1] = 82
        let at = GROUND_DELAYS[1];
        let (a0, now0, late0) = ground_entry_frame(c, 0, &base, false);
        assert!(a0.jump && !now0 && !late0); // 1-tick tap jump
        let (a1, now1, late1) = ground_entry_frame(c, 10, &base, false);
        assert!(!a1.jump && a1.pitch > 0.0 && !now1 && !late1); // hop nose-up
        let (a_at, now_at, late_at) = ground_entry_frame(c, at, &base, false);
        assert!(a_at.jump && now_at && !late_at); // wavedash on time
        let (a_late, now_late, late_late) = ground_entry_frame(c, at + 2, &base, false);
        assert!(a_late.jump && now_late && late_late); // skipped frame still presses once
        let (a_after, now_after, _) = ground_entry_frame(c, at + 3, &base, true);
        assert!(!a_after.jump && !now_after); // after press: drive only
    }
}
