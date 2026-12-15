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
//! * **Trigger**: an armed landing (Stage 0 truth, [`Truth`]: >= 3 wheels and z < 40 <=
//!   [`WAVEDASH`] ticks after a dodge, or a chain_seed spawn) opens a window. While it is open the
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
// rlgymppo_utils::rocketsim is the trainer's RocketGPU crate in train builds and stock RocketSim (vendor/rocketsim) in
// the RLBot pack (v2/build_rlbot.sh), so this module builds for both.
use rlgymppo_utils::rocketsim::{Arena, CarControls, CarState, Vec3A};

/// Dodge -> landing within 0.25 s = a wavedash (the V2c metric / Chiefs' proxy).
pub const WAVEDASH: usize = 30;
/// Dodge starts above this z are not dashes (= `rlgymppo::dash_macro::MAX_Z`, checked in the tests).
pub const DODGE_MAX_Z: f32 = 150.0;

/// Tick-exact dodge / landing detector for one car (see the module doc).
#[derive(Clone, Copy, Debug, Default)]
pub struct Truth {
    prev_flipped: bool,
    dodge_air: bool,
}

impl Truth {
    /// `in_dash`: the car is mid-dash (dodged, not landed yet), e.g. a `chain_seed` spawn.
    #[must_use]
    pub fn new(st: &CarState, in_dash: bool) -> Self {
        Self { prev_flipped: st.has_flipped, dodge_air: in_dash }
    }

    /// (dodge start, landing) after one physics tick.
    pub fn tick(&mut self, st: &CarState) -> (bool, bool) {
        let wheels = st.wheels_with_contact().iter().filter(|w| w.is_some()).count();
        self.tick_raw(st.has_flipped, wheels, st.phys.pos.z)
    }

    /// [`Self::tick`] from the raw fields (any simulator).
    pub fn tick_raw(&mut self, has_flipped: bool, wheels: usize, z: f32) -> (bool, bool) {
        let start = has_flipped && !self.prev_flipped && z < DODGE_MAX_Z;
        self.prev_flipped = has_flipped;
        if has_flipped && wheels < 3 {
            self.dodge_air = true;
        }
        let land = self.dodge_air && wheels >= 3 && z < 40.0;
        if land {
            self.dodge_air = false;
        }
        (start, land)
    }
}

/// Deep state copy into an existing arena (scratch reuse). Trainer (RocketGPU): `Arena::copy_state_from` (FFI, no
/// simulator re-create). RLBot pack (stock RocketSim, no in-place copy): `Clone::clone_from`.
// shortcut: the pack's copy re-allocates the Bullet world per copy; upgrade with an in-place copy in vendor/rocketsim if
// the deploy self-test's search latency gets close to its budget.
pub trait CopyState {
    fn copy_state(&mut self, src: &Self);
    fn n_cars(&self) -> usize;
}

#[cfg(feature = "train")]
impl CopyState for Arena {
    fn copy_state(&mut self, src: &Self) {
        self.copy_state_from(src);
    }
    fn n_cars(&self) -> usize {
        self.num_cars()
    }
}

#[cfg(not(feature = "train"))]
impl CopyState for Arena {
    fn copy_state(&mut self, src: &Self) {
        self.clone_from(src);
    }
    fn n_cars(&self) -> usize {
        self.get_arena_state().cars.len()
    }
}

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
pub const LINK_WINDOW: usize = 36; // = rlgymppo::dash_macro::V2F_LINK_WINDOW_TICKS (checked in the tests)
/// Last decision age (ticks after the window opened); decisions at 0, 8, 16, 24.
pub const LAST_DECISION: usize = 24;
/// z ceiling for the floor pose / pop-off.
pub const POP_Z: f32 = 40.0;

/// Variant toggles (env, read once; defaults = the 2026-12-10 baseline). CHAIN_SEARCH_DRIVE=1: while waiting for the
/// press the policy's throttle / steer / boost / handbrake drive (rolled out and executed) instead of Stage 0's coast.
/// CHAIN_SEARCH_ZALL=1: z <= 40 is rejected on every tick of the rollout (also after the dodge landed).
#[derive(Clone, Copy, Debug, Default)]
pub struct Opts {
    pub drive: bool,
    pub zall: bool,
    /// CHAIN_SEARCH_ENTRY_SAFE=1: an entry dodge may only be pressed on descent (z <= 60, vz <= 0) and a plan whose z
    /// exceeds 40 after the dodge is rejected.
    pub entry_safe: bool,
}

#[must_use]
pub fn opts() -> Opts {
    static O: std::sync::OnceLock<Opts> = std::sync::OnceLock::new();
    *O.get_or_init(|| {
        let on = |k: &str| std::env::var(k).is_ok_and(|v| v == "1");
        Opts { drive: on("CHAIN_SEARCH_DRIVE"), zall: on("CHAIN_SEARCH_ZALL"), entry_safe: on("CHAIN_SEARCH_ENTRY_SAFE") }
    })
}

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

/// The neutral drive part of a link candidate's controls: Stage 0's coast, or (CHAIN_SEARCH_DRIVE=1) the policy's
/// throttle / steer / boost / handbrake held from the decision.
#[must_use]
fn drive_ctl(base: &CarControls) -> CarControls {
    if opts().drive {
        CarControls { throttle: base.throttle, steer: base.steer, boost: base.boost, handbrake: base.handbrake, ..CarControls::DEFAULT }
    } else {
        wait_ctl(0.0)
    }
}

/// Controls on tick t (counted from the decision) of a link candidate; base = the policy's controls at the decision.
#[must_use]
pub fn cand_ctl(c: Cand, t: usize, base: &CarControls) -> CarControls {
    let (pitch, roll) = DIRS[c.dir];
    if t < c.delay {
        CarControls { roll: ROLLS[c.roll], ..drive_ctl(base) }
    } else {
        CarControls { jump: t == c.delay, pitch, roll, ..drive_ctl(base) }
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
fn finish(a: &mut Arena, car: usize, c: Cand, base: &CarControls, from: usize, mut truth: Truth, u: Vec3A, v0: f32) -> Option<Outcome> {
    let (mut start, mut land): (Option<usize>, Option<usize>) = (None, None);
    let zall = opts().zall;
    for t in from..HORIZON {
        a.set_car_controls(car, cand_ctl(c, t, base));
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
        if (zall || land.is_none()) && st.phys.pos.z > POP_Z {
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
fn task(a: &mut Arena, b: &mut Arena, car: usize, base: &CarControls, roll: usize, delay: usize, u: Vec3A, v0: f32) -> Vec<(Cand, Option<Outcome>)> {
    let mut truth = Truth::new(a.get_car_state(car), false);
    for _ in 0..delay {
        a.set_car_controls(car, CarControls { roll: ROLLS[roll], ..drive_ctl(base) });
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
            b.copy_state(a);
            (c, finish(b, car, c, base, delay, truth, u, v0))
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
        if !self.hold.as_ref().is_some_and(|h| h.n_cars() == root.n_cars()) {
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
        a.copy_state(root);
    }
    hold_arena.copy_state(root);
    let (outs, keep): (Vec<Vec<(Cand, Option<Outcome>)>>, f32) = pool.install(|| {
        rayon::join(
            || tasks[..jobs.len()].par_iter_mut().zip(jobs.par_iter()).map(|((a, b), &(roll, delay))| task(a, b, car, &hold, roll, delay, u, v0)).collect(),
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

// ---- pre-landing air-roll search (Emmett 2026-12-10): in the last ~0.3 s of a dash dodge's descent, search roll / pitch
// inputs so the car touches down in Titan's link pose, then the chain search takes over at the armed landing.

/// Air-roll / pitch input levels searched (each axis).
pub const AIR_AXES: [f32; 5] = [-1.0, -0.5, 0.0, 0.5, 1.0];
/// Ticks the (roll, pitch) input is held before it is released to zero.
pub const AIR_HOLDS: [usize; 6] = [4, 8, 12, 16, 24, 32];
/// Rollout length, and ticks after the landing at which the pose is scored (the car rocks onto two wheels).
pub const AIR_HORIZON: usize = 64;
pub const AIR_SETTLE: usize = 8;
/// Decision cadence (ticks) while the trigger holds.
pub const AIR_EVERY: usize = 4;
/// Trigger: z below this, falling, dodge flipped within AIR_FLIP_TIME seconds (a landing later than the wavedash
/// window after the dodge is not an armed landing, so there is nothing to hand off).
pub const AIR_Z: f32 = 150.0;
pub const AIR_FLIP_TIME: f32 = 0.30;
/// Titan's link pose: |roll| and pitch (degrees; negative = nose down).
pub const TITAN_ROLL: f32 = 17.5;
pub const TITAN_PITCH: f32 = -8.0;

/// One air candidate: hold (roll, pitch) = (AIR_AXES[roll], AIR_AXES[pitch]) for AIR_HOLDS[hold] ticks, then zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AirCand {
    pub roll: usize,
    pub pitch: usize,
    pub hold: usize,
}

/// An air decision. cand None = keep the policy's controls. score / noop: pose score of the best candidate / of keeping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AirPlan {
    pub cand: Option<AirCand>,
    pub score: f32,
    pub noop: f32,
    pub n_cands: usize,
}

/// Controls on tick t of an air candidate: the policy's drive inputs, no jump, no yaw.
#[must_use]
pub fn air_ctl(c: AirCand, t: usize, base: &CarControls) -> CarControls {
    let on = t < AIR_HOLDS[c.hold];
    CarControls {
        pitch: if on { AIR_AXES[c.pitch] } else { 0.0 },
        roll: if on { AIR_AXES[c.roll] } else { 0.0 },
        yaw: 0.0,
        jump: false,
        ..*base
    }
}

/// The air search runs while the car is in the descent of a recent dodge.
#[must_use]
pub fn air_trigger(st: &CarState) -> bool {
    wheels(st) == 0 && st.phys.pos.z < AIR_Z && st.phys.vel.z < 0.0 && st.has_flipped && st.flip_time <= AIR_FLIP_TIME && !st.is_demoed
}

/// (|roll|, pitch) in degrees (pitch negative = nose down).
#[must_use]
pub fn pose_deg(st: &CarState) -> (f32, f32) {
    let m = &st.phys.rot_mat;
    (m.y_axis.z.atan2(m.z_axis.z).to_degrees().abs(), m.x_axis.z.clamp(-1.0, 1.0).asin().to_degrees())
}

/// Titan-pose score (<= 0, 0 = exact): squared roll / pitch error in tolerance units, -6 each for not being on exactly
/// two wheels and for no flip.
#[must_use]
pub fn pose_score(st: &CarState) -> f32 {
    let (roll, pitch) = pose_deg(st);
    let (er, ep) = ((roll - TITAN_ROLL) / 6.0, (pitch - TITAN_PITCH) / 4.0);
    -(er * er + ep * ep) - if wheels(st) == 2 { 0.0 } else { 6.0 } - if flip_ready(st) { 0.0 } else { 6.0 }
}

/// Does this pose count as Titan's (|roll| 10-25, nose down 2-14 degrees, two wheels, flip available)?
#[must_use]
pub fn pose_ok(st: &CarState) -> bool {
    let (roll, pitch) = pose_deg(st);
    wheels(st) == 2 && flip_ready(st) && (10.0..=25.0).contains(&roll) && (-14.0..=-2.0).contains(&pitch)
}

/// Rolls one air candidate (None = keep base) on a (state-copied) arena; pose score AIR_SETTLE ticks after the landing,
/// -1000 if it does not land inside AIR_HORIZON.
fn air_rollout(a: &mut Arena, car: usize, c: Option<AirCand>, base: &CarControls) -> f32 {
    let mut truth = Truth::new(a.get_car_state(car), true);
    let mut land: Option<usize> = None;
    for t in 0..AIR_HORIZON {
        let ctl = c.map_or(CarControls { jump: false, ..*base }, |c| air_ctl(c, t, base));
        a.set_car_controls(car, ctl);
        a.step_tick();
        let st = a.get_car_state(car);
        if land.is_none() && truth.tick(st).1 {
            land = Some(t);
        }
        if land.is_some_and(|l| t == l + AIR_SETTLE) {
            return pose_score(st);
        }
    }
    -1000.0
}

/// Searches one air decision for car on copies of root (every other car holds its current controls); candidates are
/// chunked over scratch arenas on pool. Ties keep the policy. The result does not depend on the pool size.
#[must_use]
pub fn plan_air(root: &Arena, car: usize, base: CarControls, pool: &rayon::ThreadPool, scratch: &mut Scratch) -> AirPlan {
    let cands: Vec<AirCand> = (0..AIR_AXES.len())
        .flat_map(|roll| (0..AIR_AXES.len()).flat_map(move |pitch| (0..AIR_HOLDS.len()).map(move |hold| AirCand { roll, pitch, hold })))
        .collect();
    let per = cands.len().div_ceil(pool.current_num_threads().max(1) * 2);
    let chunks: Vec<&[AirCand]> = cands.chunks(per).collect();
    scratch.fit(root, chunks.len());
    let Scratch { tasks, .. } = scratch;
    // Arena is Send but not Sync: the root is read here, on the caller's thread; a = pristine copy, b = rollout arena.
    for (a, _) in tasks.iter_mut().take(chunks.len()) {
        a.copy_state(root);
    }
    let scored: Vec<(Option<AirCand>, f32)> = pool.install(|| {
        tasks[..chunks.len()]
            .par_iter_mut()
            .zip(chunks.par_iter())
            .flat_map_iter(|((a, b), ch)| {
                ch.iter()
                    .map(|&c| {
                        b.copy_state(a);
                        (Some(c), air_rollout(b, car, Some(c), &base))
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    });
    let (a, b) = &mut tasks[0];
    b.copy_state(a);
    let noop = air_rollout(b, car, None, &base);
    let mut best = AirPlan { cand: None, score: noop, noop, n_cands: scored.len() };
    for (c, sc) in scored {
        if sc > best.score {
            (best.cand, best.score) = (c, sc);
        }
    }
    best
}

// ---- entry-dash search (Emmett 2026-12-10, primary landing variant): when the policy starts a dash (the V2 macro's jump
// release, i.e. a dodge intent right after a floor jump), search the dodge's direction and its timing on the way down so
// the car touches down softly in Titan's pose (Chiefs: |roll| ~15, roll rate ~4 rad/s with the dodge torque's sign,
// vz ~ 0, two wheels, flip available), then the armed landing opens the normal chain-search window.

/// Dodge press delays (ticks after the decision tick). Delay 0 is the policy's own fresh press; when the V2 macro is
/// releasing jump (held = true: jump was held the tick before) a press at delay 0 has no edge and does not dodge.
pub const ENTRY_DELAYS: [usize; 13] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24];
/// Rollout length: the latest press (24) + the wavedash window (30) + settle + margin.
pub const ENTRY_HORIZON: usize = 72;
/// The pose is scored this many ticks after the landing (the car is still in the flip, rocking onto two wheels).
pub const ENTRY_SETTLE: usize = 2;
/// Titan's touchdown targets (Chiefs, titan_chain_entry_landing.md): |roll| deg, |roll rate| rad/s; vz target 0 uu/s.
pub const ENTRY_ROLL: f32 = 15.0;
pub const ENTRY_RATE: f32 = 4.0;

/// One entry candidate: press the dodge after delay ENTRY_DELAYS[delay] ticks in direction DIRS[dir].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntryCand {
    pub delay: usize,
    pub dir: usize,
}

/// An entry decision. cand None = keep the policy's dash. score / noop: pose score of the best candidate / of the policy's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntryPlan {
    pub cand: Option<EntryCand>,
    pub score: f32,
    pub noop: f32,
    pub n_cands: usize,
    /// Candidates that landed armed (within the wavedash window of the dodge).
    pub n_armed: usize,
}

/// The policy's drive inputs (no jump, no rotation).
fn policy_drive(base: &CarControls) -> CarControls {
    CarControls { throttle: base.throttle, steer: base.steer, boost: base.boost, handbrake: base.handbrake, ..CarControls::DEFAULT }
}

/// Controls on tick t of an entry candidate: jump released, a press + direction at the delay, then drive only.
#[must_use]
pub fn entry_ctl(c: EntryCand, t: usize, base: &CarControls) -> CarControls {
    let d = policy_drive(base);
    if t == ENTRY_DELAYS[c.delay] {
        let (pitch, roll) = DIRS[c.dir];
        CarControls { jump: true, pitch, roll, ..d }
    } else {
        d
    }
}

/// The policy's own dash: its controls held for the 8-tick step (jump released on the first tick when it was held, as
/// the V2 macro does), then drive only (shortcut: the policy's later steps are unknown; upgrade by rolling the policy).
fn entry_noop_ctl(t: usize, base: &CarControls, held: bool) -> CarControls {
    match t {
        0 => CarControls { jump: base.jump && !held, ..*base },
        1..=7 => *base,
        _ => policy_drive(base),
    }
}

/// Touchdown score (<= 0, 0 = Titan's): squared |roll| / roll-rate / vz errors in tolerance units (the roll rate must have
/// the dodge torque's sign), -6 for not exactly two wheels, -6 for no flip, -40 for an unarmed landing.
#[must_use]
pub fn entry_score(st: &CarState, vz_land: f32, torque_x: f32, armed: bool) -> f32 {
    let (roll, _) = pose_deg(st);
    let rate = st.phys.ang_vel.dot(st.phys.rot_mat.x_axis);
    let rate_err = if torque_x.abs() < 0.1 { 3.0 } else { (rate * torque_x.signum() - ENTRY_RATE) / 1.5 };
    let (er, ev) = ((roll - ENTRY_ROLL) / 6.0, vz_land / 60.0);
    -(er * er + rate_err * rate_err + ev * ev)
        - if wheels(st) == 2 { 0.0 } else { 6.0 }
        - if flip_ready(st) { 0.0 } else { 6.0 }
        - if armed { 0.0 } else { 40.0 }
}

/// Rolls one entry candidate (None = the policy's) on a state-copied arena. Returns (score, armed landing).
fn entry_rollout(a: &mut Arena, car: usize, c: Option<EntryCand>, base: &CarControls, held: bool) -> (f32, bool) {
    let mut truth = Truth::new(a.get_car_state(car), false);
    let (mut start, mut land, mut vz, mut tq): (Option<usize>, Option<usize>, f32, f32) = (None, None, 0.0, 0.0);
    let safe = opts().entry_safe && c.is_some();
    for t in 0..ENTRY_HORIZON {
        if safe && c.is_some_and(|c| t == ENTRY_DELAYS[c.delay]) {
            let st = a.get_car_state(car);
            if st.phys.pos.z > 60.0 || st.phys.vel.z > 0.0 {
                return (-1000.0, false); // pressed off a rise / too high
            }
        }
        a.set_car_controls(car, c.map_or_else(|| entry_noop_ctl(t, base, held), |c| entry_ctl(c, t, base)));
        a.step_tick();
        let st = a.get_car_state(car);
        if safe && start.is_some() && land.is_none() && st.phys.pos.z > POP_Z {
            return (-1000.0, false); // pops above 40 after the dodge
        }
        let (s, l) = truth.tick(st);
        if s && start.is_none() {
            (start, tq) = (Some(t), st.flip_rel_torque.x);
        }
        if l && start.is_some() && land.is_none() {
            (land, vz) = (Some(t), st.phys.vel.z);
        }
        if let (Some(l0), Some(s0)) = (land, start)
            && t == l0 + ENTRY_SETTLE
        {
            let armed = l0 - s0 <= WAVEDASH;
            return (entry_score(st, vz, tq, armed), armed);
        }
    }
    (-1000.0, false)
}

/// Searches one entry decision for car on copies of root (the plan_air layout: candidates chunked over scratch arenas,
/// ties keep the policy, independent of the pool size). base = the policy's controls at the decision, held = it held jump.
#[must_use]
pub fn plan_entry(root: &Arena, car: usize, base: CarControls, held: bool, pool: &rayon::ThreadPool, scratch: &mut Scratch) -> EntryPlan {
    let cands: Vec<EntryCand> = (0..ENTRY_DELAYS.len()).flat_map(|delay| (0..DIRS.len()).map(move |dir| EntryCand { delay, dir })).collect();
    let per = cands.len().div_ceil(pool.current_num_threads().max(1) * 2);
    let chunks: Vec<&[EntryCand]> = cands.chunks(per).collect();
    scratch.fit(root, chunks.len());
    let Scratch { tasks, .. } = scratch;
    for (a, _) in tasks.iter_mut().take(chunks.len()) {
        a.copy_state(root);
    }
    let scored: Vec<(EntryCand, f32, bool)> = pool.install(|| {
        tasks[..chunks.len()]
            .par_iter_mut()
            .zip(chunks.par_iter())
            .flat_map_iter(|((a, b), ch)| {
                ch.iter()
                    .map(|&c| {
                        b.copy_state(a);
                        let (sc, armed) = entry_rollout(b, car, Some(c), &base, held);
                        (c, sc, armed)
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    });
    let (a, b) = &mut tasks[0];
    b.copy_state(a);
    let (noop, _) = entry_rollout(b, car, None, &base, held);
    let mut best = EntryPlan { cand: None, score: noop, noop, n_cands: scored.len(), n_armed: scored.iter().filter(|x| x.2).count() };
    for (c, sc, _) in scored {
        if sc > best.score {
            (best.cand, best.score) = (Some(c), sc);
        }
    }
    best
}

/// Ground-jump interception delays (ticks after a 1-tick floor tap jump at t = 0). A 1-tick tap jump has
/// ~292 uu/s upward impulse under -650 uu/s^2 gravity, peaking around tick 54 and returning near the floor
/// around ticks 84..112.
pub const GROUND_DELAYS: [usize; 10] = [78, 82, 86, 90, 94, 98, 102, 106, 110, 114];
/// Rollout length for ground-jump entry search: latest press (114) + wavedash window (30) + settle.
pub const GROUND_HORIZON: usize = 148;
/// Only forward and side dodge directions (indices 0..5 of DIRS) are tried when intercepting a forward ground jump.
pub const GROUND_DIRS: usize = 5;
/// Minimum touchdown score required to replace the policy's ground jump with a hop-wavedash entry.
pub const GROUND_MIN_SCORE: f32 = -20.0;

/// Controls on tick t of a ground-jump entry candidate: 1-tick tap jump at t = 0, gentle nose-up during the hop,
/// wavedash dodge at GROUND_DELAYS[c.delay], then policy drive. Boost is off through the hop and the dodge press
/// (t <= at): boosting while pitched nose-up floats the car above DODGE_MAX_Z so the dodge fires as a mid-air tumble
/// (live replays: 0/8 dashes with boost held vs 8/11 without); it resumes after the press.
#[must_use]
pub fn ground_entry_ctl(c: EntryCand, t: usize, base: &CarControls) -> CarControls {
    let at = GROUND_DELAYS[c.delay];
    let d = CarControls { boost: base.boost && t > at, ..policy_drive(base) };
    let (pitch_dir, roll_dir) = DIRS[c.dir];
    if t == 0 {
        CarControls { jump: true, ..d }
    } else if t == at {
        CarControls { jump: true, pitch: pitch_dir, roll: roll_dir, ..d }
    } else if t < at {
        // Gentle nose-up in the first half of the hop and a slight roll lean into the dodge direction right before
        // pressing so the wavedash lands tilted on two wheels (~15 deg roll) ready for immediate chain links.
        let pitch = if t <= 40 { 0.3 } else { 0.0 };
        let roll = if t >= at.saturating_sub(24) && roll_dir != 0.0 { roll_dir * 0.45 } else { 0.0 };
        CarControls { pitch, roll, ..d }
    } else {
        d
    }
}

/// Rolls one ground-jump entry candidate on a state-copied arena. Returns (score, armed landing).
// shortcut: fixed 0.3 nose-up pitch for ticks 1..=40; upgrade by adding hop-tilt to the search grid if wall/ramp hops miss.
fn ground_entry_rollout(a: &mut Arena, car: usize, c: EntryCand, base: &CarControls) -> (f32, bool) {
    let mut truth = Truth::new(a.get_car_state(car), false);
    let (mut start, mut land, mut vz, mut tq): (Option<usize>, Option<usize>, f32, f32) = (None, None, 0.0, 0.0);
    let at = GROUND_DELAYS[c.delay];
    for t in 0..GROUND_HORIZON {
        if t == at {
            let st = a.get_car_state(car);
            if st.is_on_ground() || st.phys.pos.z > 65.0 || st.phys.vel.z > 0.0 {
                return (-1000.0, false); // already landed, too high, or still rising
            }
        }
        a.set_car_controls(car, ground_entry_ctl(c, t, base));
        a.step_tick();
        let st = a.get_car_state(car);
        let (s, l) = truth.tick(st);
        if s && start.is_none() {
            (start, tq) = (Some(t), st.flip_rel_torque.x);
        }
        if l && start.is_some() && land.is_none() {
            (land, vz) = (Some(t), st.phys.vel.z);
        }
        if let (Some(l0), Some(s0)) = (land, start)
            && t == l0 + ENTRY_SETTLE
        {
            let armed = l0 - s0 <= WAVEDASH;
            return (entry_score(st, vz, tq, armed), armed);
        }
    }
    (-1000.0, false)
}

/// Searches a low 1-tick hop + wavedash entry when the policy starts a ground jump on open floor (e.g. a normal
/// front flip). Only commits when a candidate lands armed with score >= GROUND_MIN_SCORE; otherwise returns cand None
/// so the policy's own jump runs unchanged.
#[must_use]
pub fn plan_ground_entry(root: &Arena, car: usize, base: CarControls, pool: &rayon::ThreadPool, scratch: &mut Scratch) -> EntryPlan {
    let cands: Vec<EntryCand> = (0..GROUND_DELAYS.len()).flat_map(|delay| (0..GROUND_DIRS).map(move |dir| EntryCand { delay, dir })).collect();
    let per = cands.len().div_ceil(pool.current_num_threads().max(1) * 2);
    let chunks: Vec<&[EntryCand]> = cands.chunks(per).collect();
    scratch.fit(root, chunks.len());
    let Scratch { tasks, .. } = scratch;
    for (a, _) in tasks.iter_mut().take(chunks.len()) {
        a.copy_state(root);
    }
    let scored: Vec<(EntryCand, f32, bool)> = pool.install(|| {
        tasks[..chunks.len()]
            .par_iter_mut()
            .zip(chunks.par_iter())
            .flat_map_iter(|((a, b), ch)| {
                ch.iter()
                    .map(|&c| {
                        b.copy_state(a);
                        let (sc, armed) = ground_entry_rollout(b, car, c, &base);
                        (c, sc, armed)
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    });
    let mut best = EntryPlan {
        cand: None,
        score: GROUND_MIN_SCORE,
        noop: GROUND_MIN_SCORE,
        n_cands: scored.len(),
        n_armed: scored.iter().filter(|x| x.2).count(),
    };
    for (c, sc, armed) in scored {
        if armed && sc > best.score {
            (best.cand, best.score) = (Some(c), sc);
        }
    }
    best
}

/// Entry-search arming gate (Emmett 2026-12-10), CHAIN_SEARCH_GATE=1: the search arms only when the car is at least
/// CHAIN_SEARCH_GATE_DIST (default 1500) uu from the ball and no opponent is within CHAIN_SEARCH_GATE_OPP (default
/// 1000) uu of the ball while closing on it. Off = always armed (the 2026-12-10 baseline).
#[derive(Clone, Copy, Debug)]
pub struct Gate {
    pub on: bool,
    pub dist: f32,
    pub opp: f32,
    /// Titan-derived arm (CHAIN_SEARCH_GATE_CLOSE=<uu/s>): block when the car closes on the ball faster than this along the
    /// line of sight (relative velocity). Default off (infinity).
    pub close: f32,
}

#[must_use]
pub fn gate() -> Gate {
    static G: std::sync::OnceLock<Gate> = std::sync::OnceLock::new();
    *G.get_or_init(|| {
        let f = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        Gate { on: std::env::var("CHAIN_SEARCH_GATE").is_ok_and(|v| v == "1"), dist: f("CHAIN_SEARCH_GATE_DIST", 1500.0), opp: f("CHAIN_SEARCH_GATE_OPP", 1000.0), close: f("CHAIN_SEARCH_GATE_CLOSE", f32::INFINITY) }
    })
}

/// Why the gate blocks an entry search: 0 = armed, 1 = ball closer than the gate distance, 2 = an opponent is near the
/// ball and closing on it, 3 = the car closes on the ball faster than `close`. car / ball = (position, velocity); opps =
/// (position, velocity) of every opposing car.
#[must_use]
pub fn gate_block(g: &Gate, car: (Vec3A, Vec3A), ball: (Vec3A, Vec3A), opps: &[(Vec3A, Vec3A)]) -> u8 {
    let ((car_pos, car_vel), (ball_pos, ball_vel)) = (car, ball);
    if !g.on {
        return 0;
    }
    if (car_pos - ball_pos).length() < g.dist {
        return 1;
    }
    let los = (ball_pos - car_pos).normalize_or_zero();
    if (car_vel - ball_vel).dot(los) > g.close {
        return 3;
    }
    let closing = |&(p, v): &(Vec3A, Vec3A)| {
        let d = ball_pos - p;
        d.length() < g.opp && v.dot(d) > 0.0
    };
    if opps.iter().any(closing) { 2 } else { 0 }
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
    /// The policy's controls at the decision (the drive part of the candidate, CHAIN_SEARCH_DRIVE=1).
    base: CarControls,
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
            return Want::Ctl(cand_ctl(c, t - t0, &self.base));
        }
        if let Some(w) = self.win {
            let age = t - w;
            if age <= LAST_DECISION && age % 8 == 0 && self.chain < MAX_LINKS {
                return Want::Plan(LINK_WINDOW - 1 - age);
            }
        }
        match self.commit {
            Some((c, t0)) => Want::Ctl(cand_ctl(c, t - t0, &self.base)),
            None => Want::Policy,
        }
    }

    /// Stores the decision taken at tick `t` (a don't-link plan drops any earlier commit).
    pub fn decide(&mut self, t: usize, p: &Plan, base: CarControls) {
        (self.commit, self.base) = (p.link.map(|c| (c, t)), base);
    }
}

#[cfg(all(test, feature = "train"))]
mod tests {
    #[test]
    fn deploy_constants_match_the_trainer() {
        assert_eq!(LINK_WINDOW, rlgymppo::dash_macro::V2F_LINK_WINDOW_TICKS as usize);
        assert_eq!(DODGE_MAX_Z, rlgymppo::dash_macro::MAX_Z);
    }

    #[test]
    fn gate_reasons() {
        let g = Gate { on: true, dist: 1500.0, opp: 1000.0, close: 600.0 };
        let (z, car) = (Vec3A::ZERO, (Vec3A::new(0.0, -3000.0, 17.0), Vec3A::new(0.0, 500.0, 0.0)));
        let ball = (Vec3A::new(0.0, 0.0, 93.0), Vec3A::ZERO);
        assert_eq!(gate_block(&g, car, ball, &[]), 0); // far, slow closing, no opponent
        assert_eq!(gate_block(&g, (Vec3A::new(0.0, -1000.0, 17.0), car.1), ball, &[]), 1); // too near
        assert_eq!(gate_block(&g, (car.0, Vec3A::new(0.0, 900.0, 0.0)), ball, &[]), 3); // closing too fast
        // an opponent 600 uu from the ball driving at it blocks; one driving away does not
        assert_eq!(gate_block(&g, car, ball, &[(Vec3A::new(600.0, 0.0, 17.0), Vec3A::new(-800.0, 0.0, 0.0))]), 2);
        assert_eq!(gate_block(&g, car, ball, &[(Vec3A::new(600.0, 0.0, 17.0), Vec3A::new(800.0, 0.0, 0.0))]), 0);
        assert_eq!(gate_block(&Gate { on: false, ..g }, (Vec3A::new(0.0, -10.0, 17.0), z), ball, &[]), 0); // off = always armed
    }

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

    /// The entry timing is exact (press only at the delay, jump released before it) and the entry plan from a floor pose
    /// sees all 104 candidates and is the same on 1 and 4 threads.
    #[test]
    fn entry_plan_is_exact_and_thread_independent() {
        let c = EntryCand { delay: 2, dir: 1 };
        let base = CarControls { jump: true, throttle: 1.0, ..CarControls::DEFAULT };
        let jumps: Vec<usize> = (0..ENTRY_HORIZON).filter(|&t| entry_ctl(c, t, &base).jump).collect();
        assert_eq!(jumps, vec![ENTRY_DELAYS[2]]);
        assert!(!entry_noop_ctl(0, &base, true).jump && entry_noop_ctl(0, &base, false).jump && entry_noop_ctl(1, &base, true).jump && !entry_noop_ctl(8, &base, true).jump);
        let (a, car) = arena_with_seed();
        let pool = |n| rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("pool");
        let (mut s1, mut s4) = (Scratch::default(), Scratch::default());
        let (p1, p4) = (plan_entry(&a, car, base, false, &pool(1), &mut s1), plan_entry(&a, car, base, false, &pool(4), &mut s4));
        assert_eq!(p1, p4);
        assert_eq!(p1.n_cands, ENTRY_DELAYS.len() * DIRS.len());
    }

    /// Ground-jump interception converts a flat floor drive jump into a low tap-hop + armed wavedash entry,
    /// deterministically across 1 and 4 threads.
    #[test]
    fn ground_entry_lands_armed_from_flat_drive() {
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        let mut a = Arena::new(GameMode::Soccar);
        let car = a.add_car(Team::Blue, CarBodyConfig::OCTANE);
        let mut st = *a.get_car_state(car);
        st.phys.pos = Vec3A::new(0.0, -2000.0, 17.01);
        st.phys.vel = Vec3A::new(0.0, 900.0, 0.0);
        st.phys.rot_mat = rlgymppo_utils::rocketsim::Mat3A::from_cols(Vec3A::Y, Vec3A::NEG_X, Vec3A::Z);
        a.set_car_state_full(car, st);
        for _ in 0..8 {
            a.set_car_controls(car, CarControls { throttle: 1.0, ..CarControls::DEFAULT });
            a.step_tick();
        }
        let base = CarControls { jump: true, throttle: 1.0, ..CarControls::DEFAULT };
        let pool = |n| rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("pool");
        let (mut s1, mut s4) = (Scratch::default(), Scratch::default());
        let (p1, p4) = (plan_ground_entry(&a, car, base, &pool(1), &mut s1), plan_ground_entry(&a, car, base, &pool(4), &mut s4));
        eprintln!("ground_entry: {p1:?}");
        assert_eq!(p1, p4);
        assert_eq!(p1.n_cands, GROUND_DELAYS.len() * GROUND_DIRS);
        assert!(p1.n_armed > 0, "expected at least one armed hop-wavedash from flat drive: {p1:?}");
        assert!(p1.cand.is_some(), "expected ground entry to beat GROUND_MIN_SCORE: {p1:?}");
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
