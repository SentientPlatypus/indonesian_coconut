//! Offline search-based chain-dash controller (Emmett's spec, 2026-12-10; replay-analysis/search_research/findings.md
//! "Stage 0"). Question: can a short open-loop search over dodge timing x direction x wait-roll, run on an exact clone
//! of the sim, chain Titan-style dodge-only links where the V2g2 policy alone does one link and stops?
//!
//! * **State cloning**: [`plan`] deep-copies the whole live arena into reusable scratch arenas ([`Scratch`]):
//!   RocketGPU's `Arena::clone` (FFI `rg_arena_clone` = `rocketgpu::compat::Arena::Clone`: every car's full state incl.
//!   wheel runtime / suspension, solver scratch, the ball, pads, timers) builds them once, then
//!   `Arena::copy_state_from` (`rg_arena_copy_state`, v2/patches/rocketgpu-chainsearch.patch: the same copy without
//!   re-creating the simulator, ~10x cheaper) refreshes them per decision. The test `clone_continues_bit_exact`
//!   checks a clone, a state copy and the source stay bit-identical through a dodge.
//! * **Trigger**: an armed landing (Stage 0 truth, [`crate::chain_stage0::Truth`]: >= 3 wheels and z < 40 <=
//!   [`crate::chain_stage0::WAVEDASH`] ticks after a dodge, or a chain_seed spawn) opens a window. While it is open the
//!   controller re-plans every decision step (8 ticks: age 0, 8, 16, 24 after the landing) until it commits a press,
//!   as long as the chain has < [`MAX_LINKS`] search links.
//! * **Candidates**: [`DELAYS`] (press 0, 2, .., 28 ticks from now) x [`DIRS`] (8 dodge directions) x [`ROLLS`]
//!   (roll 0 / -1 / +1 held during the wait) = 360, plus one *don't link* candidate (the car holds its current = the
//!   policy's controls). No PPO-logit pruning (prototype). Delays that would press past the 36-tick link window are
//!   skipped. Wait / post-press controls are Stage 0's neutral (throttle 0, handbrake) plus the roll / the dodge
//!   direction; the press is a jump edge + direction (dodge-only, no jump before it). Every other car holds its last
//!   input during the rollout.
//! * **Rollout**: [`HORIZON`] ticks open-loop from the decision tick. Hard rejects (link candidates): the car goes above
//!   z 40 before the dodge lands (pop-off, also during the wait) or loses the flip during the wait, the press does not
//!   start a dodge (3+ wheels down = ground jump), the dodge does not land by the horizon, or the flip is gone at the
//!   horizon (has_flipped / has_jumped still set).
//! * **Score**: ground velocity gained along the car's ground-velocity heading at the decision (forward axis below 100
//!   uu/s) over the horizon, + [`REARM_BONUS`] if a link candidate ends re-armed (its dodge landed as a dash, and at
//!   the horizon >= 2 wheels down, flip available, z <= 40). Highest score wins; the don't-link candidate wins ties.
//!
//! [`Ctl`] runs it closed-loop per car inside the env loop of `indococo-train chain-search` (src/bin/train.rs).
use rayon::prelude::*;
use rlgymppo::rlgym::rocketsim::{Arena, CarControls, CarState, Vec3A};

use crate::chain_stage0::{Truth, WAVEDASH};

/// Press delays (ticks from the decision tick).
pub const DELAYS: [usize; 15] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28];
/// Dodge directions (pitch, roll): fwd, fwd-diag x2, side x2, back-diag x2, back (pitch -1 = forward).
pub const DIRS: [(f32, f32); 8] = [(-1.0, 0.0), (-1.0, -1.0), (-1.0, 1.0), (0.0, -1.0), (0.0, 1.0), (1.0, -1.0), (1.0, 1.0), (1.0, 0.0)];
/// Roll input held while waiting for the press (0 first: on 3+ wheels roll does nothing, and ties keep the first).
pub const ROLLS: [f32; 3] = [0.0, -1.0, 1.0];
/// Rollout length (ticks): the latest press (28) + 20 ticks for its dodge to land.
pub const HORIZON: usize = 48;
/// Score bonus (uu/s) for a link candidate that ends re-armed.
pub const REARM_BONUS: f32 = 100.0;
/// Search links per chain before the controller hands back to the policy.
pub const MAX_LINKS: usize = 10;
/// A link must start within this many ticks of its armed landing (Stage 0's `V2F_LINK_WINDOW_TICKS`).
pub const LINK_WINDOW: usize = rlgymppo::dash_macro::V2F_LINK_WINDOW_TICKS as usize;
/// Last decision age (ticks after the window opened); decisions at 0, 8, 16, 24.
pub const LAST_DECISION: usize = 24;
/// z ceiling for the floor pose / pop-off.
pub const POP_Z: f32 = 40.0;

/// One link candidate: press after `delay` ticks, dodge direction index into [`DIRS`], wait roll index into [`ROLLS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cand {
    pub delay: usize,
    pub dir: usize,
    pub roll: usize,
}

/// A search decision. `link: None` = don't link (the policy keeps driving).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    pub link: Option<Cand>,
    pub score: f32,
    /// Link candidates evaluated / passing the hard rejects / ending re-armed.
    pub n_cands: usize,
    pub n_valid: usize,
    pub n_rearmed: usize,
}

#[must_use]
pub fn wheels(st: &CarState) -> usize {
    st.wheels_with_contact().iter().filter(|w| w.is_some()).count()
}

/// Flip available (no jump / flip used), not demoed, z <= 40.
#[must_use]
pub fn flip_ready(st: &CarState) -> bool {
    !st.has_jumped && !st.has_flipped && !st.has_double_jumped && !st.is_demoed && st.phys.pos.z <= POP_Z
}

/// Stage 0's neutral (throttle 0, handbrake) with a roll input.
#[must_use]
pub fn wait_ctl(roll: f32) -> CarControls {
    CarControls { throttle: 0.0, handbrake: true, roll, ..CarControls::DEFAULT }
}

/// Controls on tick `t` (counted from the decision) of a link candidate.
#[must_use]
pub fn cand_ctl(c: Cand, t: usize) -> CarControls {
    let (pitch, roll) = DIRS[c.dir];
    if t < c.delay {
        wait_ctl(ROLLS[c.roll])
    } else {
        CarControls { jump: t == c.delay, pitch, roll, ..wait_ctl(0.0) }
    }
}

/// Unit ground heading the score is measured along: ground velocity, or the forward axis below 100 uu/s.
#[must_use]
pub fn heading(st: &CarState) -> Vec3A {
    let v = Vec3A::new(st.phys.vel.x, st.phys.vel.y, 0.0);
    if v.length() >= 100.0 {
        return v.normalize();
    }
    Vec3A::new(st.phys.rot_mat.x_axis.x, st.phys.rot_mat.x_axis.y, 0.0).normalize_or_zero()
}

/// Outcome of one link candidate (None = rejected).
#[derive(Clone, Copy, Debug)]
struct Outcome {
    score: f32,
    rearmed: bool,
}

/// Continues a link candidate on `a` (already advanced `from` ticks, nothing rejected so far) to the horizon.
fn finish(a: &mut Arena, car: usize, c: Cand, from: usize, mut truth: Truth, u: Vec3A, v0: f32) -> Option<Outcome> {
    let (mut start, mut land): (Option<usize>, Option<usize>) = (None, None);
    for t in from..HORIZON {
        a.set_car_controls(car, cand_ctl(c, t));
        a.step_tick();
        let st = a.get_car_state(car);
        let (s, l) = truth.tick(st);
        if s && start.is_none() {
            start = Some(t);
        }
        if t == c.delay && start.is_none() {
            return None; // the press did not dodge (ground jump / no flip)
        }
        if l && start.is_some() && land.is_none() {
            land = Some(t);
        }
        if land.is_none() && st.phys.pos.z > POP_Z {
            return None; // pop-off
        }
    }
    let (s0, l0) = (start?, land?); // not landed by the horizon: the flip is not back
    let st = a.get_car_state(car);
    if st.has_flipped || st.has_jumped {
        return None; // lost flip
    }
    let rearmed = l0 - s0 <= WAVEDASH && wheels(st) >= 2 && flip_ready(st);
    let gain = st.phys.vel.dot(u) - v0;
    Some(Outcome { score: gain + if rearmed { REARM_BONUS } else { 0.0 }, rearmed })
}

/// One (roll, delay) task: wait `delay` ticks with that roll on `a` (a copy of the root), then branch every direction
/// on `b` (re-copied from `a` per direction).
fn task(a: &mut Arena, b: &mut Arena, car: usize, roll: usize, delay: usize, u: Vec3A, v0: f32) -> Vec<(Cand, Option<Outcome>)> {
    let mut truth = Truth::new(a.get_car_state(car), false);
    for _ in 0..delay {
        a.set_car_controls(car, wait_ctl(ROLLS[roll]));
        a.step_tick();
        let st = a.get_car_state(car);
        truth.tick(st);
        if !flip_ready(st) {
            return (0..DIRS.len()).map(|dir| (Cand { delay, dir, roll }, None)).collect(); // popped / lost the flip waiting
        }
    }
    (0..DIRS.len())
        .map(|dir| {
            let c = Cand { delay, dir, roll };
            b.copy_state_from(a);
            (c, finish(b, car, c, delay, truth, u, v0))
        })
        .collect()
}

/// Score of the don't-link candidate: hold `hold` (the policy's current controls) for the horizon.
fn hold_score(a: &mut Arena, car: usize, hold: CarControls, u: Vec3A, v0: f32) -> f32 {
    for _ in 0..HORIZON {
        a.set_car_controls(car, hold);
        a.step_tick();
    }
    a.get_car_state(car).phys.vel.dot(u) - v0
}

/// Reusable arenas for [`plan`] (one per searching thread): per (roll, delay) task a wait arena and a rollout arena,
/// plus the don't-link arena. Built by cloning the first root (`Arena::clone` re-creates the simulator, ~0.2-2 ms);
/// every later decision copies state into them (`Arena::copy_state_from`, the same deep copy without the re-create).
#[derive(Default)]
pub struct Scratch {
    tasks: Vec<(Arena, Arena)>,
    hold: Option<Arena>,
}

impl Scratch {
    fn fit(&mut self, root: &Arena, n: usize) {
        if !self.hold.as_ref().is_some_and(|h| h.num_cars() == root.num_cars()) {
            (self.tasks, self.hold) = (Vec::new(), Some(root.clone()));
        }
        while self.tasks.len() < n {
            self.tasks.push((root.clone(), root.clone()));
        }
    }
}

/// Searches one decision for `car` on copies of `root` (every other car holds its current controls). `max_delay` caps
/// the press delay (link window); `hold` = the policy's controls for the don't-link candidate. The (roll, delay) tasks
/// and the don't-link rollout run on `pool`; the result does not depend on the pool size.
#[must_use]
pub fn plan(root: &Arena, car: usize, hold: CarControls, max_delay: usize, pool: &rayon::ThreadPool, scratch: &mut Scratch) -> Plan {
    let st = root.get_car_state(car);
    let u = heading(st);
    let v0 = st.phys.vel.dot(u);
    let jobs: Vec<(usize, usize)> = (0..ROLLS.len()).flat_map(|r| DELAYS.iter().filter(move |&&d| d <= max_delay).map(move |&d| (r, d))).collect();
    // Arena is Send but not Sync: every read of the root happens here, on the caller's thread.
    scratch.fit(root, jobs.len());
    let Scratch { tasks, hold: hold_arena } = scratch;
    let hold_arena = hold_arena.as_mut().expect("fit");
    for (a, _) in tasks.iter_mut().take(jobs.len()) {
        a.copy_state_from(root);
    }
    hold_arena.copy_state_from(root);
    let (outs, keep): (Vec<Vec<(Cand, Option<Outcome>)>>, f32) = pool.install(|| {
        rayon::join(
            || tasks[..jobs.len()].par_iter_mut().zip(jobs.par_iter()).map(|((a, b), &(roll, delay))| task(a, b, car, roll, delay, u, v0)).collect(),
            || hold_score(hold_arena, car, hold, u, v0),
        )
    });
    let mut best = Plan { link: None, score: keep, n_cands: 0, n_valid: 0, n_rearmed: 0 };
    for (c, o) in outs.into_iter().flatten() {
        best.n_cands += 1;
        let Some(o) = o else { continue };
        best.n_valid += 1;
        best.n_rearmed += usize::from(o.rearmed);
        if o.score > best.score {
            (best.link, best.score) = (Some(c), o.score);
        }
    }
    best
}

/// Per-car closed-loop controller. Tick indices are the env's per-car trace indices: tick `t` is the next one to be
/// simulated; [`Ctl::observe`] gets the truth events of the tick just simulated.
#[derive(Clone, Debug, Default)]
pub struct Ctl {
    /// First actionable tick of the open window (the tick after the armed landing).
    win: Option<usize>,
    /// Committed link: (candidate, decision tick).
    pub commit: Option<(Cand, usize)>,
    /// The committed press started its dodge (waiting for the landing).
    pressed: bool,
    /// Search presses in the current chain.
    pub chain: usize,
}

/// What the controller wants on a tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Want {
    Policy,
    /// Search now (a decision tick of an open window) with this max press delay.
    Plan(usize),
    Ctl(CarControls),
}

impl Ctl {
    /// Opens a window whose first actionable tick is `t` (a chain_seed spawn counts as an armed landing).
    pub fn open(&mut self, t: usize) {
        (self.win, self.commit, self.pressed) = (Some(t), None, false);
    }

    /// Truth events of tick `t - 1`: `dodge` start, `land` (any dodge landing), `armed` (that landing is a dash's).
    pub fn observe(&mut self, t: usize, dodge: bool, land: bool, armed: bool) {
        if land {
            (self.commit, self.pressed) = (None, false);
            self.win = armed.then_some(t);
            if !armed {
                self.chain = 0;
            }
            return;
        }
        if dodge {
            if self.commit.is_some() {
                self.pressed = true;
                self.chain += 1;
            } else {
                self.chain = 0; // the policy dodged on its own
            }
            self.win = None;
        }
        if let Some(w) = self.win
            && t >= w + LINK_WINDOW
        {
            (self.win, self.commit, self.chain) = (None, None, 0); // window over, no link
        }
        if let Some((c, t0)) = self.commit {
            // the press did not start a dodge (the live game left the rollout) / a dodge that never lands
            if (!self.pressed && t > t0 + c.delay + 1) || t > t0 + HORIZON + 60 {
                (self.commit, self.pressed) = (None, false);
            }
        }
    }

    #[must_use]
    pub fn want(&self, t: usize) -> Want {
        if let (Some((c, t0)), true) = (self.commit, self.pressed) {
            return Want::Ctl(cand_ctl(c, t - t0));
        }
        if let Some(w) = self.win {
            let age = t - w;
            if age <= LAST_DECISION && age % 8 == 0 && self.chain < MAX_LINKS {
                return Want::Plan(LINK_WINDOW - 1 - age);
            }
        }
        match self.commit {
            Some((c, t0)) => Want::Ctl(cand_ctl(c, t - t0)),
            None => Want::Policy,
        }
    }

    /// Stores the decision taken at tick `t` (a don't-link plan drops any earlier commit).
    pub fn decide(&mut self, t: usize, p: &Plan) {
        self.commit = p.link.map(|c| (c, t));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlgymppo::rlgym::rocketsim::{init, CarBodyConfig, GameMode, Team};

    fn arena_with_seed() -> (Arena, usize) {
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        let mut a = Arena::new(GameMode::Soccar);
        let c = a.add_car(Team::Blue, CarBodyConfig::OCTANE);
        a.sleep_ball();
        a.edit_ball_state(|b| b.phys.pos = Vec3A::new(3500.0, 4500.0, 93.0));
        let s = crate::chain_seed::link_seeds().iter().find(|s| !s.pre).expect("a land seed");
        a.set_car_state_full(c, crate::chain_stage0::link_car(s, None));
        a.step_tick();
        (a, c)
    }

    /// The clone keeps every hidden field: a clone and its source, given the same inputs through a dodge, stay
    /// bit-identical for 60 ticks; a search on a Titan link seed sees all 360 candidates, finds a valid link, and gives
    /// the same plan on 1 and 4 threads.
    #[test]
    fn clone_continues_bit_exact() {
        let (mut a, c) = arena_with_seed();
        let mut b = a.clone();
        // a state copy into an arena that has drifted away (40 ticks of other inputs)
        let mut d = a.clone();
        for _ in 0..40 {
            d.set_car_controls(c, CarControls { throttle: 1.0, steer: 1.0, ..CarControls::DEFAULT });
            d.step_tick();
        }
        d.copy_state_from(&a);
        for t in 0..60 {
            let ctl = CarControls { jump: t == 3, pitch: -1.0, roll: 1.0, ..wait_ctl(0.0) };
            for x in [&mut a, &mut b, &mut d] {
                x.set_car_controls(c, ctl);
                x.step_tick();
            }
            for y in [&b, &d] {
                let (x, y) = (a.get_car_state(c), y.get_car_state(c));
                assert_eq!(x.phys.pos.to_array().map(f32::to_bits), y.phys.pos.to_array().map(f32::to_bits), "tick {t}");
                assert_eq!(x.phys.vel.to_array().map(f32::to_bits), y.phys.vel.to_array().map(f32::to_bits), "tick {t}");
                assert_eq!((x.has_flipped, wheels(x)), (y.has_flipped, wheels(y)), "tick {t}");
            }
        }
        let (a, c) = arena_with_seed();
        let pool = |n| rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("pool");
        let (mut s1, mut s4) = (Scratch::default(), Scratch::default());
        let p1 = plan(&a, c, wait_ctl(0.0), 28, &pool(1), &mut s1);
        let p4 = plan(&a, c, wait_ctl(0.0), 28, &pool(4), &mut s4);
        // a second decision on warm scratch arenas gives the same plan
        assert_eq!(p1, plan(&a, c, wait_ctl(0.0), 28, &pool(1), &mut s1));
        eprintln!("{p1:?}");
        assert_eq!(p1, p4);
        assert_eq!(p1.n_cands, 360);
        assert!(p1.n_valid > 0, "no valid link from a Titan link seed");
    }

    /// `cargo test --release ... chain_search::tests::clone_and_tick_cost -- --ignored --nocapture`: µs per arena clone
    /// and per physics tick (1 car + ball), the two costs a decision is made of.
    #[test]
    #[ignore]
    fn clone_and_tick_cost() {
        let (a, c) = arena_with_seed();
        let t0 = std::time::Instant::now();
        let v: Vec<Arena> = (0..200).map(|_| a.clone()).collect();
        let clone_us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
        let mut b = v.into_iter().next().expect("clone");
        let t2 = std::time::Instant::now();
        for _ in 0..1000 {
            b.copy_state_from(&a);
        }
        eprintln!("copy_state_from {:.1} us", t2.elapsed().as_secs_f64() * 1e6 / 1000.0);
        let t1 = std::time::Instant::now();
        for _ in 0..12_000 {
            b.set_car_controls(c, wait_ctl(0.0));
            b.step_tick();
        }
        eprintln!("clone {clone_us:.1} us, tick {:.2} us", t1.elapsed().as_secs_f64() * 1e6 / 12_000.0);
    }
}
