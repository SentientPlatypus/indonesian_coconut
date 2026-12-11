//! V2g Stage 0 (Emmett's final spec, Gene-approved 2026-12-07; Chiefs' chain_curriculum/proposal.md §2 "0a"): can the
//! ts8 dash macro (as deploy runs it for 270-wide models: V2 1-tick release, no link trigger) produce chain links on purpose? A scripted controller drives one car from Titan dash
//! landings (`assets/chain_seed/titan_land.csv`, 1500 "land" rows: z, vel, ang vel, quat) on the training sim
//! (RocketGPU compat arena: the same kernel trigger as training), stepped exactly like the trainer (8-tick steps, the
//! V2 1-tick release, the kernel trigger per tick). Boostless, throttle 1, heading rotated to +y, ball parked far away.
//!
//! Seeds (2026-12-07, Chiefs' `titan_link_controls.md`): Titan link states (`assets/chain_seed/titan_link_seeds.csv`,
//! 1488 `land` rows = first floor-pose frame after a dash, 1488 `pre` rows = the frame before the link dodge), full
//! replay orientation (rocked onto two wheels, |roll| ~17 deg, nose-down ~8 deg, z 26-30), flags and timers clear, no
//! written wheel contacts; the next dodge's direction from its DodgeTorque. A Titan link is DODGE-ONLY: a jump press
//! with < 3 wheels down and the flip unused flips straight from the 2-wheel pose (no jump before it). Schedules (all
//! dodges = jump + the seed's direction, roll sign flipping each dodge; otherwise neutral: throttle 0, handbrake):
//!  * `Alternate`: press on every other step; `Cycle3`: press, press, release; `Hold`: press every step;
//!  * `Oracle`: press exactly on the steps that START in the link pose (< 3 wheels, flags clear) - the best a ts8 policy
//!    can do through the deploy macro (a fresh press at a step start is a tick-0 rising edge);
//!  * `TickOracle`: 120 Hz, no macro: press on the first tick in the link pose (Titan's controller; physics bound).
//! `STAGE0_OLD=1` runs the old falling `titan_land` seeds.
//!
//! Tick-exact truth (`Truth`, per physics tick): dodge start = `has_flipped` rising edge below MAX_Z (150); landing = the
//! first tick with >= 3 wheels in contact and z < 40 after a dodge; a *dash landing* (armed) = a landing <= 30 ticks
//! (0.25 s) after its dodge started (or the seed's own landing: the seed is a dash about to land). A *link* = the next
//! dodge starting within `V2F_LINK_WINDOW_TICKS` (36, 0.3 s) of an armed landing, before any other landing: the same
//! rule as Chiefs' `ReplayProxyDash` at tick resolution. A *wavedash link* (strict) also lands as a dash itself
//! (<= 30 ticks), so it re-arms the next link. A chain = consecutive links, each starting from the previous link's
//! dash landing. (Before 2026-12-07 the scorer armed on ANY landing after a dodge, including 0.6 s floats, and only
//! counted strict links: that, plus a seed spawned on the floor whose landing never registered, gave 0.000.)
//! Gate G0 (Emmett / Chiefs): links per armed landing >= 0.7, median link start-to-start <= 24 ticks, >= 4
//! consecutive links from a 1400 uu/s seed; reported for both link definitions.
//! Run: `STAGE0=1 cargo test --release --features train,ripple --lib chain_stage0 -- --nocapture --test-threads 1`
//! (`STAGE0_TRIGGER=1` arms the V2f link trigger for comparison; the quick unit tests below always run).
use rlgymppo::dash_macro;
use rlgymppo::rlgym::rocketsim::{init, Arena, CarBodyConfig, CarControls, CarState, GameMode, Team, Vec3A};

/// Dodge -> landing within 0.25 s = a wavedash (the V2c metric / Chiefs' proxy).
pub const WAVEDASH: usize = 30;
const WINDOW: usize = rlgymppo::dash_macro::V2F_LINK_WINDOW_TICKS as usize;
pub(crate) use crate::chain_seed::{TitanLand, titan_lands};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    Alternate,
    /// The best legal ts8 cycle without re-edge: jump + forward for 2 steps (ground jump, then the V2 1-tick release
    /// dodge), release 1 step.
    Cycle3,
    Hold,
    /// The best a ts8 policy can do with the step-level macro: jump + direction exactly on the steps that start in the
    /// link pose (< 3 wheels down, jump / flip flags clear, z < MAX_Z), else neutral (throttle 0, handbrake, as Titan).
    Oracle,
    /// Physics upper bound, no macro, 120 Hz: jump + direction on the first tick in the link pose with jump not applied
    /// last tick (Titan's dodge-only link, keyed to wheel count), else neutral.
    TickOracle,
}

/// How the seed arms the first link window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    /// The seed is a dash about to land: its landing arms (old `titan_land` seeds).
    Landing,
    /// The seed is already landed (Titan link `land` / `pre` rows): tick 0 is an armed landing.
    AtStart,
}

/// A dodge direction (pitch, roll); the roll sign flips after each dodge (Titan's chains alternate).
#[derive(Clone, Copy, Debug)]
pub struct Dir {
    pub pitch: f32,
    pub roll: f32,
}

/// Per-seed result.
#[derive(Clone, Debug, Default)]
pub struct Run {
    /// Landings after a dodge (any air time).
    pub dash_landings: usize,
    /// Armed landings (dash landings <= WAVEDASH after their dodge, or the seed's) not in the last WINDOW ticks.
    pub armed_counted: usize,
    /// ... followed by a link inside the window.
    pub armed_with_link: usize,
    /// ... followed by a link that itself lands as a dash.
    pub armed_with_strict: usize,
    /// Start-to-start ticks between consecutive links of a chain.
    pub gaps: Vec<usize>,
    pub max_links_in_chain: usize,
    pub max_strict_chain: usize,
    /// Links per chain (every chain, in order; a chain = consecutive links, each from the previous link's own armed
    /// landing). `chain_search` reports mean / median / max from it.
    pub chain_lens: Vec<usize>,
    pub speed_end: f32,
    /// `ReplayProxyDash` (h2h eval counter) floor dashes / links, per 8-tick step.
    pub proxy_dashes: usize,
    pub proxy_links: usize,
    /// Armed landing -> next dodge start (ticks), every armed landing followed by a dodge within 2 windows.
    pub land_to_dodge: Vec<usize>,
    /// Link start ticks (for cross-checks against the proxy).
    pub link_ticks: Vec<usize>,
    /// Chain position of every link (parallel to link_ticks): 0 = single (chain of 1), 1 = first of a longer chain,
    /// 2 = mid (followed by another link), 3 = last of a longer chain.
    pub link_pos: Vec<u8>,
    /// Wheels in contact after the warm-up tick(s) (2 = Titan's rocked link pose; 4 = the seed's z / roll is wrong).
    pub wheels_after_warmup: usize,
}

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
        let start = has_flipped && !self.prev_flipped && z < dash_macro::MAX_Z;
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

/// The seed as the training `chain_seed` setter spawns it (a dash about to land: 25 uu up, falling, nose-down 11 deg, spin
/// clamped to 4 rad/s), heading +y at (0, -4000); `speed` overrides |v_xy| if set.
pub fn seed_car(s: &TitanLand, speed: Option<f32>) -> CarState {
    let mut c = crate::chain_seed::seeded_car(s, Vec3A::new(0.0, -4000.0, 17.0), Vec3A::Y, 11f32.to_radians(), 4.0, 0.0);
    if let Some(sp) = speed {
        let h = (c.phys.vel.x * c.phys.vel.x + c.phys.vel.y * c.phys.vel.y).sqrt().max(1.0);
        c.phys.vel.x *= sp / h;
        c.phys.vel.y *= sp / h;
    }
    c
}

/// A Titan link seed (`land` / `pre` row) at (0, -4000) heading +y; `speed` overrides |v_xy| if set.
pub fn link_car(s: &crate::chain_seed::LinkSeed, speed: Option<f32>) -> CarState {
    let mut c = crate::chain_seed::link_seed_car(s, Vec3A::new(0.0, -4000.0, 0.0), Vec3A::Y, 0.0);
    if let Some(sp) = speed {
        let h = (c.phys.vel.x * c.phys.vel.x + c.phys.vel.y * c.phys.vel.y).sqrt().max(1.0);
        c.phys.vel.x *= sp / h;
        c.phys.vel.y *= sp / h;
    }
    c
}

/// Physics ticks with no input (throttle only) after the spawn, before the schedule acts (Emmett: the spawn must
/// really land in sim first).
pub const WARMUP_TICKS: usize = 2;

/// Drives one seed for `ticks` physics ticks with the given schedule (trigger armed for Blue if `STAGE0_TRIGGER=1`).
/// `STAGE0_TRACE=1` prints every tick (stderr).
pub fn drive(car: CarState, schedule: Schedule, ticks: usize, dir0: Dir, arm: Arm) -> Run {
    init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
    // V2g starts from V2d (270-wide): the V2f link trigger is off in training and deploy, so Stage 0 runs without it
    // (STAGE0_TRIGGER=1 arms it for Blue, for comparison only).
    Arena::v2f_set_link_teams(i32::from(std::env::var("STAGE0_TRIGGER").is_ok_and(|v| v == "1")));
    let mut a = Arena::new(GameMode::Soccar);
    Arena::v2f_set_link_teams(-1);
    let c = a.add_car(Team::Blue, CarBodyConfig::OCTANE);
    a.sleep_ball();
    a.edit_ball_state(|b| b.phys.pos = Vec3A::new(3500.0, 4500.0, 93.0));
    a.set_car_state_full(c, car);
    let mut dir = dir0;
    let neutral = CarControls { throttle: 0.0, handbrake: true, ..CarControls::DEFAULT };
    let ctl = |jump: bool, d: Dir| if jump { CarControls { jump, pitch: d.pitch, roll: d.roll, ..neutral } } else { neutral };
    let tr = std::env::var("STAGE0_TRACE").is_ok_and(|v| v == "1");
    // The seed is a dash about to land: its landing arms the first link window (truth and proxy).
    let mut truth = Truth::new(&car, arm == Arm::Landing && car.has_flipped);
    let mut trace = Vec::<(bool, bool)>::with_capacity(ticks + WARMUP_TICKS);
    // Chiefs' replay proxy (`ReplayProxyDash`, the h2h eval counter since f7ae752), sampled once per 8-tick step. Reset
    // on a view with `has_flipped` off so the seed's dodge registers on the first step (the proxy arms on a dodge).
    let mut proxy = crate::rewards::chain_dash::ReplayProxyDash::default();
    let view = |a: &Arena| crate::state::StateView::from_game_state(&rlgymppo::rlgym::GameState {
        game_mode: GameMode::Soccar,
        tick_count: a.tick_count(),
        ball: *a.get_ball_state(),
        cars: vec![(*a.get_car_info(0), *a.get_car_state(0))],
        boost_pads: Vec::new(),
        events: Vec::new(),
    });
    let mut v0 = view(&a);
    v0.cars[0].has_flipped = false;
    proxy.reset(&v0);
    let (mut pdash, mut plink) = (0usize, 0usize);
    let mut log = |a: &Arena, trace: &mut Vec<(bool, bool)>, truth: &mut Truth, step: isize, k: usize| {
        let st = a.get_car_state(c);
        let (start, land) = truth.tick(&st);
        if tr {
            let w = st.wheels_with_contact().iter().filter(|w| w.is_some()).count();
            let ct = a.get_car_controls(c);
            eprintln!(
                "t{} step{step} k{k} jump{} pitch{:+.0} z{:.1} vz{:+.0} w{w} ground{} hj{} hf{} hdj{} ft{:.3} jt{} isj{} isf{} atsj{:.3} start{} land{}",
                trace.len(), u8::from(ct.jump), ct.pitch, st.phys.pos.z, st.phys.vel.z, u8::from(st.is_on_ground()),
                u8::from(st.has_jumped), u8::from(st.has_flipped), u8::from(st.has_double_jumped), st.flip_time,
                st.jump_ticks, u8::from(st.is_jumping), u8::from(st.is_flipping), st.air_time_since_jump, u8::from(start), u8::from(land)
            );
        }
        trace.push((start, land));
    };
    a.set_car_controls(c, neutral);
    let warm = if arm == Arm::Landing { WARMUP_TICKS } else { 1 };
    for k in 0..warm {
        a.step_tick();
        log(&a, &mut trace, &mut truth, -1, k);
    }
    if arm == Arm::AtStart {
        trace[0].1 = true;
    }
    let warm_wheels = a.get_car_state(c).wheels_with_contact().iter().filter(|w| w.is_some()).count();
    let pose = |st: &CarState| {
        let w = st.wheels_with_contact().iter().filter(|w| w.is_some()).count();
        w < 3 && !st.has_jumped && !st.has_flipped && !st.has_double_jumped && !st.is_demoed && st.phys.pos.z < dash_macro::MAX_Z
    };
    if schedule == Schedule::TickOracle {
        let mut prev_jump = false;
        for k in 0..ticks {
            let st = a.get_car_state(c);
            let press = pose(&st) && !prev_jump;
            a.set_car_controls(c, ctl(press, dir));
            prev_jump = press;
            a.step_tick();
            let n0 = trace.len();
            log(&a, &mut trace, &mut truth, (k / 8) as isize, k % 8);
            if trace[n0].0 {
                dir.roll = -dir.roll;
            }
            if k % 8 == 7 {
                if let Some(e) = proxy.step(&view(&a)).first() {
                    pdash += usize::from(e.dash);
                    plink += usize::from(e.link);
                }
            }
        }
        let st = a.get_car_state(c);
        let mut r = score(&trace, true);
        (r.proxy_dashes, r.proxy_links, r.wheels_after_warmup) = (pdash, plink, warm_wheels);
        r.speed_end = (st.phys.vel.x * st.phys.vel.x + st.phys.vel.y * st.phys.vel.y).sqrt();
        return r;
    }
    let steps = ticks / crate::consts::TICK_SKIP as usize;
    let mut last_press = false;
    for step in 0..steps {
        let now = match schedule {
            Schedule::Hold => ctl(true, dir),
            Schedule::Alternate => {
                last_press = !last_press;
                ctl(last_press, dir)
            }
            Schedule::Cycle3 => ctl(step % 3 != 0, dir),
            Schedule::Oracle | Schedule::TickOracle => ctl(pose(&a.get_car_state(c)), dir),
        };
        // The dash macro exactly as training / deploy run it for 270-wide models: the V2 1-tick release.
        a.set_car_controls(c, now);
        let released = dash_macro::release(&mut a);
        for k in 0..crate::consts::TICK_SKIP as usize {
            a.step_tick();
            if k == 0 {
                dash_macro::restore(&mut a, &released);
            }
            let n0 = trace.len();
            log(&a, &mut trace, &mut truth, step as isize, k);
            if trace[n0].0 {
                dir.roll = -dir.roll;
            }
        }
        if let Some(e) = proxy.step(&view(&a)).first() {
            pdash += usize::from(e.dash);
            plink += usize::from(e.link);
            if tr && (e.dash || e.link) {
                eprintln!("  proxy step{step}: dash {} link {}", e.dash, e.link);
            }
        }
    }
    let st = a.get_car_state(c);
    let mut r = score(&trace, true);
    (r.proxy_dashes, r.proxy_links, r.wheels_after_warmup) = (pdash, plink, warm_wheels);
    r.speed_end = (st.phys.vel.x * st.phys.vel.x + st.phys.vel.y * st.phys.vel.y).sqrt();
    r
}

/// Links, gaps and chain lengths from a per-tick (dodge start, landing) trace. `seed_armed`: the first landing with
/// no dodge before it is the seed's dash landing (armed).
#[must_use]
pub fn score(trace: &[(bool, bool)], seed_armed: bool) -> Run {
    let n = trace.len();
    let mut r = Run::default();
    // (landing tick, armed)
    let mut lands: Vec<(usize, bool)> = Vec::new();
    let mut last_start: Option<usize> = None;
    let mut first = true;
    for (t, &(start, land)) in trace.iter().enumerate() {
        if start {
            last_start = Some(t);
        }
        if land {
            let armed = match last_start {
                Some(s0) => t - s0 <= WAVEDASH,
                None => seed_armed && first,
            };
            lands.push((t, armed));
            last_start = None;
            first = false;
        }
    }
    r.dash_landings = lands.len();
    let starts: Vec<usize> = (0..n).filter(|&t| trace[t].0).collect();
    // links: (start tick, armed landing index it came from, its own landing is armed)
    let mut links: Vec<(usize, usize, bool)> = Vec::new();
    for (i, &(l, armed)) in lands.iter().enumerate() {
        if !armed {
            continue;
        }
        let next_land = lands.get(i + 1).map(|x| x.0);
        let next = starts.iter().copied().find(|&s0| s0 > l && next_land.is_none_or(|nl| s0 < nl));
        let link = next.filter(|&s0| s0 <= l + WINDOW);
        let strict = link.is_some() && lands.get(i + 1).is_some_and(|&(_, a2)| a2);
        if l + WINDOW < n {
            r.armed_counted += 1;
            r.armed_with_link += usize::from(link.is_some());
            r.armed_with_strict += usize::from(strict);
        }
        if let Some(s0) = link {
            links.push((s0, i, strict));
        }
        if let Some(s0) = next.filter(|&s0| s0 <= l + 2 * WINDOW) {
            r.land_to_dodge.push(s0 - l);
        }
    }
    r.link_ticks = links.iter().map(|x| x.0).collect();
    // chain = consecutive links, each from the previous link's own (armed) landing
    let (mut cur, mut cur_strict) = (0usize, 0usize);
    let mut prev: Option<(usize, usize, bool)> = None;
    let mut chain_starts: Vec<usize> = Vec::new();
    for (k, &(s0, li, strict)) in links.iter().enumerate() {
        match prev {
            Some((ps, pli, pstrict)) if pstrict && li == pli + 1 => {
                r.gaps.push(s0 - ps);
                cur += 1;
            }
            _ => {
                if cur > 0 {
                    r.chain_lens.push(cur);
                }
                cur = 1;
                chain_starts.push(k);
            }
        }
        cur_strict = if strict { cur_strict + 1 } else { 0 };
        r.max_links_in_chain = r.max_links_in_chain.max(cur);
        r.max_strict_chain = r.max_strict_chain.max(cur_strict);
        prev = Some((s0, li, strict));
    }
    if cur > 0 {
        r.chain_lens.push(cur);
    }
    for (c, &a) in chain_starts.iter().enumerate() {
        let b = chain_starts.get(c + 1).copied().unwrap_or(links.len());
        for k in a..b {
            r.link_pos.push(if b - a == 1 { 0 } else if k == a { 1 } else if k == b - 1 { 3 } else { 2 });
        }
    }
    r
}

/// Gate G0 summary over runs: (links per armed landing, wavedash links per armed landing, median gap, gaps).
#[must_use]
pub fn summary(runs: &[Run]) -> (f64, f64, f64, usize) {
    let counted: usize = runs.iter().map(|r| r.armed_counted).sum();
    let linked: usize = runs.iter().map(|r| r.armed_with_link).sum();
    let strict: usize = runs.iter().map(|r| r.armed_with_strict).sum();
    let mut gaps: Vec<usize> = runs.iter().flat_map(|r| r.gaps.iter().copied()).collect();
    gaps.sort_unstable();
    let med = if gaps.is_empty() { f64::NAN } else { gaps[gaps.len() / 2] as f64 };
    let d = counted.max(1) as f64;
    (linked as f64 / d, strict as f64 / d, med, gaps.len())
}

/// Press-delay sweep (Chiefs, 2026-12-07): per-tick oracle on the `pre` link seeds that waits `delay` ticks after the
/// last landing (`from_rock`: after the first < 3-wheel tick that follows it) and presses on the first link-pose tick
/// after that (`contact`: only with 1-2 wheels down). Every mid-chain press (2nd dodge on) is logged with the press-tick
/// pose and its outcome. Suspension needs `INDOCOCO_V2E_CHAIN=1` (else NaN). Returns one JSON row.
#[must_use]
pub fn delay_sweep(seeds: &[&crate::chain_seed::LinkSeed], delay: u64, from_rock: bool, contact: bool, ticks: u64) -> serde_json::Value {
    init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
    #[derive(Default)]
    struct Acc { n: f64, pop: f64, clean: f64, w: [f64; 3], vz: f64, roll: f64, rr: f64, susp: f64, gap: Vec<u64> }
    let mut acc = Acc::default();
    let mut chains = Vec::new();
    for s in seeds {
        Arena::v2f_set_link_teams(0);
        let mut a = Arena::new(GameMode::Soccar);
        Arena::v2f_set_link_teams(-1);
        let c = a.add_car(Team::Blue, CarBodyConfig::OCTANE);
        a.sleep_ball();
        a.edit_ball_state(|b| b.phys.pos = Vec3A::new(3500.0, 4500.0, 93.0));
        a.set_car_state_full(c, link_car(s, None));
        let mut dir = Dir { pitch: s.dodge_pitch, roll: s.dodge_roll };
        let neutral = CarControls { throttle: 0.0, handbrake: true, ..CarControls::DEFAULT };
        let mut truth = Truth::new(&a.get_car_state(c), false);
        let (mut land_t, mut rock_t): (u64, Option<u64>) = (0, None);
        let (mut presses, mut links, mut prev_jump) = (0usize, 0usize, false);
        let mut open: Option<(u64, f32, Option<u64>)> = None;
        let mut armed: Option<u64> = Some(0);
        // open dodge: (dodge tick, max z over 12 ticks, landing tick); pend: per mid-chain press (max z, clean landing)
        let mut pend: Vec<(f32, bool)> = Vec::new();
        let mut cur: Option<usize> = None;
        for t in 0..ticks {
            let st = *a.get_car_state(c);
            let w = st.wheels_with_contact().iter().filter(|x| x.is_some()).count();
            if rock_t.is_none() && w < 3 && t >= land_t {
                rock_t = Some(t);
            }
            let base = if from_rock { rock_t } else { Some(land_t) };
            let pose = w < 3 && (!contact || w >= 1) && !st.has_jumped && !st.has_flipped && !st.has_double_jumped && st.phys.pos.z < dash_macro::MAX_Z;
            let press = !prev_jump && pose && base.is_some_and(|b| t >= b + delay);
            if press && presses >= 1 {
                let v = a.v2e_cars();
                acc.n += 1.0;
                acc.w[w.min(2)] += 1.0;
                acc.vz += f64::from(st.phys.vel.z);
                let m = st.phys.rot_mat;
                acc.roll += f64::from((-m.y_axis.z).atan2(m.z_axis.z).to_degrees().abs());
                acc.rr += f64::from(st.phys.ang_vel.dot(m.x_axis).abs());
                acc.susp += v.get(c).map_or(f64::NAN, |x| f64::from(x.susp_comp_uu.iter().cloned().fold(0.0f32, f32::max)));
                acc.gap.push(t - land_t);
                pend.push((st.phys.pos.z, false));
                cur = Some(pend.len() - 1);
            } else if press {
                cur = None;
            }
            a.set_car_controls(c, if press { CarControls { jump: true, pitch: dir.pitch, roll: dir.roll, ..neutral } } else { neutral });
            prev_jump = press;
            a.step_tick();
            let st = *a.get_car_state(c);
            let (start, land) = truth.tick(&st);
            let tt = t + 1;
            if start {
                let link = armed.is_some_and(|x| tt - x <= 36);
                if link {
                    links += 1;
                }
                presses += 1;
                dir.roll = -dir.roll;
                armed = None;
                open = Some((tt, st.phys.pos.z, None));
            }
            if let (Some(i), Some((t0, mz, landed))) = (cur, open.as_mut()) {
                if tt - *t0 <= 12 {
                    *mz = mz.max(st.phys.pos.z);
                    pend[i].0 = *mz;
                }
                if land && landed.is_none() {
                    *landed = Some(tt);
                    pend[i].1 = tt - *t0 <= 30;
                }
            }
            if land {
                land_t = tt;
                rock_t = None;
                if open.is_some_and(|(t0, _, _)| tt - t0 <= 30) {
                    armed = Some(tt);
                }
            }
        }
        chains.push(links);
        for (mz, clean) in &pend {
            acc.pop += f64::from(u8::from(*mz > 40.0));
            acc.clean += f64::from(u8::from(*clean));
        }
    }
    chains.sort_unstable();
    acc.gap.sort_unstable();
    let n = acc.n.max(1.0);
    serde_json::json!({"delay": delay, "from_rock": from_rock, "contact": contact, "mid_presses": acc.n,
        "popoff_rate": acc.pop / n, "clean_rate": acc.clean / n, "wheels_0_1_2": acc.w, "vz": acc.vz / n,
        "abs_roll_deg": acc.roll / n, "abs_roll_rate": acc.rr / n, "susp_max_uu": acc.susp / n,
        "land_to_press_p50": acc.gap.get(acc.gap.len() / 2), "links_per_seed_p50": chains.get(chains.len() / 2),
        "links_per_seed_mean": chains.iter().sum::<usize>() as f64 / chains.len().max(1) as f64})
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `STAGE0_DELAY=1`: the press-delay sweep (0-24 ticks, after landing / after the first rock, any / 1-2 wheels).
    #[test]
    fn stage0_delay_sweep() {
        if std::env::var("STAGE0_DELAY").ok().as_deref() != Some("1") {
            eprintln!("skipped: set STAGE0_DELAY=1");
            return;
        }
        let n: usize = std::env::var("STAGE0_N").ok().and_then(|v| v.parse().ok()).unwrap_or(400);
        let seeds: Vec<_> = crate::chain_seed::link_seeds().iter().filter(|s| s.pre).take(n).collect();
        for from_rock in [false, true] {
            for contact in [false, true] {
                for d in (0..=24).step_by(2) {
                    println!("DELAY {}", delay_sweep(&seeds, d, from_rock, contact, 360));
                }
            }
        }
    }


    #[test]
    fn titan_seeds_load_and_rotate_to_plus_y() {
        let s = titan_lands();
        assert_eq!(s.len(), 1500);
        let mut hs: Vec<f32> = s.iter().map(|x| (x.vel.x * x.vel.x + x.vel.y * x.vel.y).sqrt()).collect();
        hs.sort_by(f32::total_cmp);
        assert!((1900.0..2100.0).contains(&hs[750]), "median hspeed {}", hs[750]);
        let c = seed_car(&s[0], Some(1400.0));
        assert!(c.phys.vel.x.abs() < 1.0 && (c.phys.vel.y - 1400.0).abs() < 1.0, "{:?}", c.phys.vel);
        // forward roughly along the velocity (Chiefs: mean cos 0.93 on the replay frames)
        assert!(c.phys.rot_mat.x_axis.y > 0.5, "fwd {:?}", c.phys.rot_mat.x_axis);
    }

    #[test]
    fn score_counts_links_gaps_and_chains() {
        let mut t = vec![(false, false); 300];
        t[5].1 = true; // the seed's dash landing (armed, no dodge before it)
        t[20].0 = true; // link 15 ticks later ...
        t[30].1 = true; // ... that lands as a dash (10 ticks): strict, re-arms
        t[45].0 = true; // link, gap 25 ...
        t[100].1 = true; // ... that floats (55 ticks): a link, not strict, not armed
        t[110].0 = true; // a dodge after an unarmed landing: no link
        t[120].1 = true; // dash landing (10 ticks after its dodge): armed, no link follows
        let r = score(&t, true);
        assert_eq!((r.dash_landings, r.armed_counted, r.armed_with_link, r.armed_with_strict), (4, 3, 2, 1));
        assert_eq!(r.gaps, vec![25]);
        assert_eq!((r.max_links_in_chain, r.max_strict_chain), (2, 1));
        assert_eq!(r.link_ticks, vec![20, 45]);
        assert_eq!(r.link_pos.len(), r.link_ticks.len());
        // without the seed arm the first landing is not a dash landing (no dodge seen)
        assert_eq!(score(&t, false).armed_counted, 2);
    }

    /// `STAGE0_DIR` = seed (default: the seed's next-dodge torque) | fwd | diag | side (roll toward the seed's roll side).
    fn dir_for(s: &crate::chain_seed::LinkSeed) -> Dir {
        let side = if s.dodge_roll == 0.0 { 1.0 } else { s.dodge_roll };
        match std::env::var("STAGE0_DIR").ok().as_deref() {
            Some("fwd") => Dir { pitch: -1.0, roll: 0.0 },
            Some("diag") => Dir { pitch: -1.0, roll: side },
            Some("side") => Dir { pitch: 0.0, roll: side },
            _ => Dir { pitch: s.dodge_pitch, roll: s.dodge_roll },
        }
    }

    /// The Stage 0 gate run (`STAGE0=1`): Titan link seeds (`STAGE0_ROWS=pre|land`, default both) at their own speed
    /// for 3 s, plus at 1400 uu/s; `STAGE0_OLD=1` runs the old falling `titan_land` seeds instead.
    #[test]
    fn stage0_gate() {
        if std::env::var("STAGE0").ok().as_deref() != Some("1") {
            eprintln!("skipped: set STAGE0=1");
            return;
        }
        let n: usize = std::env::var("STAGE0_N").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
        let old = std::env::var("STAGE0_OLD").is_ok_and(|v| v == "1");
        let rows: Vec<&str> = match std::env::var("STAGE0_ROWS").ok().as_deref() {
            Some("pre") => vec!["pre"],
            Some("land") => vec!["land"],
            _ => vec!["pre", "land"],
        };
        let scheds = [Schedule::Alternate, Schedule::Cycle3, Schedule::Hold, Schedule::Oracle, Schedule::TickOracle];
        for row in if old { vec!["old"] } else { rows } {
            // (car at own speed, car at 1400, first dodge direction, arm)
            let seeds: Vec<(CarState, CarState, Dir, Arm)> = if row == "old" {
                titan_lands().iter().take(n).map(|s| (seed_car(s, None), seed_car(s, Some(1400.0)), Dir { pitch: -1.0, roll: 0.0 }, Arm::Landing)).collect()
            } else {
                crate::chain_seed::link_seeds()
                    .iter()
                    .filter(|s| s.pre == (row == "pre"))
                    .take(n)
                    .map(|s| (link_car(s, None), link_car(s, Some(1400.0)), dir_for(s), Arm::AtStart))
                    .collect()
            };
            let n = seeds.len();
            for sched in scheds {
                let runs: Vec<Run> = seeds.iter().map(|(c, _, d, arm)| drive(*c, sched, 360, *d, *arm)).collect();
                let (lpl, spl, med, ng) = summary(&runs);
                let r1400: Vec<Run> = seeds.iter().map(|(_, c, d, arm)| drive(*c, sched, 360, *d, *arm)).collect();
                let (lpl14, spl14, med14, _) = summary(&r1400);
                let armed: usize = runs.iter().map(|r| r.armed_counted).sum();
                let mut wh = [0usize; 5];
                for r in &runs {
                    wh[r.wheels_after_warmup.min(4)] += 1;
                }
                let ge4 = r1400.iter().filter(|r| r.max_links_in_chain >= 4).count();
                let mut chains: Vec<usize> = r1400.iter().map(|r| r.max_links_in_chain).collect();
                chains.sort_unstable();
                let mut sch: Vec<usize> = r1400.iter().map(|r| r.max_strict_chain).collect();
                sch.sort_unstable();
                let (best, med_chain) = (chains.last().copied().unwrap_or(0), chains[chains.len() / 2]);
                let land: usize = runs.iter().map(|r| r.dash_landings).sum();
                let (pd, pl): (usize, usize) = runs.iter().fold((0, 0), |a, r| (a.0 + r.proxy_dashes, a.1 + r.proxy_links));
                let mut l2d: Vec<usize> = runs.iter().flat_map(|r| r.land_to_dodge.iter().copied()).collect();
                l2d.sort_unstable();
                let pct = |q: f64| l2d.get(((l2d.len() as f64 - 1.0) * q) as usize).copied().unwrap_or(0);
                let pass = lpl >= 0.7 && med <= 24.0 && med_chain >= 4;
                let pass_strict = spl >= 0.7 && med <= 24.0 && sch[sch.len() / 2] >= 4;
                println!(
                    "STAGE0 rows={row} dir={} trigger={} {sched:?}: seeds {n} wheels after warm-up 0/1/2/3/4 {wh:?} | landings {land} armed {armed} \
                     links/armed {lpl:.3} wavedash links/armed {spl:.3} median gap {med} ticks (n {ng}) | proxy dashes {pd} links {pl} | \
                     armed landing->next dodge p25/p50/p75 {}/{}/{} | @1400: links/armed {lpl14:.3} wavedash links/armed {spl14:.3} \
                     median gap {med14} median chain {med_chain} median wavedash chain {} seeds >=4 links {ge4}/{n} best chain {best} best \
                     wavedash chain {} | G0 {} G0-strict {}",
                    std::env::var("STAGE0_DIR").unwrap_or_else(|_| "seed".into()),
                    std::env::var("STAGE0_TRIGGER").is_ok_and(|v| v == "1"),
                    pct(0.25), pct(0.5), pct(0.75),
                    sch[sch.len() / 2],
                    sch[sch.len() - 1],
                    if pass { "PASS" } else { "FAIL" },
                    if pass_strict { "PASS" } else { "FAIL" }
                );
            }
        }
    }
}

/// Same TickOracle on the CPU RocketSim crate (`rocketsim_cpu`, v3 port; `--features kwi45_cpu_pred`), to tell a
/// RocketGPU artifact from RocketSim physics: `STAGE0_CPU=1 cargo test --release --features train,ripple,kwi45_cpu_pred
/// --lib chain_stage0::cpu -- --nocapture`.
#[cfg(all(test, feature = "kwi45_cpu_pred"))]
mod cpu {
    use super::*;
    use rocketsim_cpu as rs;

    fn v(x: Vec3A) -> rs::Vec3A {
        rs::Vec3A::new(x.x, x.y, x.z)
    }

    fn run(c0: &CarState, dir0: Dir, ticks: usize) -> Run {
        rs::init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        let mut a = rs::Arena::new(rs::GameMode::Soccar);
        let c = a.add_car(rs::Team::Blue, rs::CarBodyConfig::OCTANE);
        a.sleep_ball();
        a.edit_ball_state(|b| b.phys.pos = rs::Vec3A::new(3500.0, 4500.0, 93.0));
        let mut core = rs::CarCore::DEFAULT;
        core.phys.pos = v(c0.phys.pos);
        core.phys.vel = v(c0.phys.vel);
        core.phys.ang_vel = v(c0.phys.ang_vel);
        let m = c0.phys.rot_mat;
        core.phys.rot_mat = rs::Mat3A::from_cols(v(m.x_axis), v(m.y_axis), v(m.z_axis));
        core.boost = 0.0;
        a.set_car_state(c, core);
        a.refresh_car_contacts(c);
        let neutral = rs::CarControls { throttle: 0.0, handbrake: true, ..rs::CarControls::DEFAULT };
        let (mut dir, mut truth, mut trace, mut prev_jump) = (dir0, Truth::default(), Vec::with_capacity(ticks + 1), false);
        a.set_car_controls(c, neutral);
        a.step_tick();
        trace.push((false, true)); // the seed is landed: tick 0 is an armed landing
        for _ in 0..ticks {
            let st = a.get_car_state(c);
            let w = st.wheels_with_contact().iter().filter(|w| w.is_some()).count();
            let pose = w < 3 && !st.has_jumped && !st.has_flipped && !st.has_double_jumped && st.phys.pos.z < dash_macro::MAX_Z;
            let press = pose && !prev_jump;
            a.set_car_controls(c, if press { rs::CarControls { jump: true, pitch: dir.pitch, roll: dir.roll, ..neutral } } else { neutral });
            prev_jump = press;
            a.step_tick();
            let st = a.get_car_state(c);
            let w = st.wheels_with_contact().iter().filter(|w| w.is_some()).count();
            let ev = truth.tick_raw(st.has_flipped, w, st.phys.pos.z);
            if ev.0 {
                dir.roll = -dir.roll;
            }
            trace.push(ev);
        }
        score(&trace, true)
    }

    #[test]
    fn stage0_cpu_tick_oracle() {
        if std::env::var("STAGE0_CPU").ok().as_deref() != Some("1") {
            eprintln!("skipped: set STAGE0_CPU=1");
            return;
        }
        for pre in [true, false] {
            let seeds: Vec<_> = crate::chain_seed::link_seeds().iter().filter(|s| s.pre == pre).collect();
            let runs: Vec<Run> = seeds.iter().map(|s| run(&link_car(s, None), Dir { pitch: s.dodge_pitch, roll: s.dodge_roll }, 360)).collect();
            let (lpl, spl, med, ng) = summary(&runs);
            let mut ch: Vec<usize> = runs.iter().map(|r| r.max_links_in_chain).collect();
            ch.sort_unstable();
            let mut sc: Vec<usize> = runs.iter().map(|r| r.max_strict_chain).collect();
            sc.sort_unstable();
            println!(
                "STAGE0_CPU rows={} TickOracle: seeds {} links/armed {lpl:.3} wavedash links/armed {spl:.3} median gap {med} (n {ng}) median chain {} best {} median wavedash chain {} best {}",
                if pre { "pre" } else { "land" }, seeds.len(), ch[ch.len() / 2], ch[ch.len() - 1], sc[sc.len() / 2], sc[sc.len() - 1]
            );
        }
    }
}

/// Emmett (Dec 7): does the V2g chain_dash link pay / 2nd+ link bonus fire on jump-then-dodge hops, in real sim
/// physics? A car on the floor at 1000 uu/s does three hops in a row: ground jump (1 tick), `release` ticks with jump
/// up, then jump + pitch forward (the dodge press, `release + 1` ticks after the jump press), lands, and hops again 2
/// ticks after the floor landing (inside the 0.3 s link window). The tracker runs once per 8-tick decision on the
/// RocketGPU per-tick trace, exactly as training does. Needs the trace on: `INDOCOCO_V2E_CHAIN=1 cargo test --release
/// --features train,ripple --lib chain_stage0::hop_physics -- --nocapture` (skipped otherwise: the env is read once
/// per process and would change other tests).
#[cfg(test)]
mod hop_physics {
    use super::*;
    use crate::rewards::chain_dash::{samples_from_trace, ChainDashParams, ChainDashTracker};

    #[derive(Debug, Default)]
    struct Hops {
        /// physics ticks from the jump press to the dodge start, per hop (None = no dodge happened)
        dodge_after_jump: Vec<Option<u64>>,
        /// ticks from the last floor landing to the dodge start, per hop
        gap: Vec<Option<u64>>,
        links: u32,
        link_pay: f64,
    }

    fn run(release: usize, p: ChainDashParams) -> Hops {
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        Arena::v2f_set_link_teams(0);
        let mut a = Arena::new(GameMode::Soccar);
        Arena::v2f_set_link_teams(-1);
        let c = a.add_car(Team::Blue, CarBodyConfig::OCTANE);
        a.sleep_ball();
        a.edit_ball_state(|b| b.phys.pos = Vec3A::new(3500.0, 4500.0, 93.0));
        let mut st = *a.get_car_state(c);
        st.phys.pos = Vec3A::new(0.0, -3000.0, 17.0);
        st.phys.vel = Vec3A::new(0.0, 1000.0, 0.0);
        st.phys.rot_mat = rlgymppo::rlgym::rocketsim::Mat3A::from_cols(Vec3A::Y, -Vec3A::X, Vec3A::Z);
        st.boost = 0.0;
        a.set_car_state_full(c, st);
        let drive = CarControls { throttle: 1.0, ..CarControls::DEFAULT };
        let view = |a: &Arena| crate::state::StateView::from_game_state(&rlgymppo::rlgym::GameState {
            game_mode: GameMode::Soccar,
            tick_count: a.tick_count(),
            ball: *a.get_ball_state(),
            cars: vec![(*a.get_car_info(0), *a.get_car_state(0))],
            boost_pads: Vec::new(),
            events: Vec::new(),
        });
        let mut t = ChainDashTracker::new(p);
        let mut h = Hops::default();
        // schedule relative to `t0` (2 ticks after the last floor landing): jump press at t0, dodge press at t0+release+1
        let (mut t0, mut hop, mut flying, mut prev_floor, mut prev_flipped, mut last_land) = (40u64, 0usize, false, true, false, 0u64);
        for k in 0..600u64 {
            let mut ct = drive;
            if hop < 3 && !flying {
                if k == t0 {
                    ct.jump = true;
                } else if k == t0 + release as u64 + 1 {
                    ct.jump = true;
                    ct.pitch = -1.0;
                    flying = true;
                    h.dodge_after_jump.push(None);
                    h.gap.push(None);
                }
            }
            a.set_car_controls(c, ct);
            a.step_tick();
            let s = a.get_car_state(c);
            let floor = s.is_on_ground() && s.phys.pos.z < 40.0;
            if std::env::var("HOP_TRACE").is_ok_and(|v| v == "1") && k + 3 >= t0 && k < t0 + 8 && hop < 3 {
                let w = s.wheels_with_contact().iter().filter(|w| w.is_some()).count();
                eprintln!("r{release} hop{hop} k{k} +{} jump{} ft{:.3} z{:.1} w{w} ground{} hj{} hf{} isj{}", k - t0, u8::from(ct.jump), s.flip_time, s.phys.pos.z,
                    u8::from(s.is_on_ground()), u8::from(s.has_jumped), u8::from(s.has_flipped), u8::from(s.is_jumping));
            }
            if s.has_flipped && !prev_flipped {
                *h.dodge_after_jump.last_mut().unwrap() = Some(k - t0);
                *h.gap.last_mut().unwrap() = Some(k - last_land);
            }
            if floor && !prev_floor {
                last_land = k;
                if flying {
                    flying = false;
                    hop += 1;
                    t0 = k + 6;
                }
            }
            (prev_floor, prev_flipped) = (floor, s.has_flipped);
            if k % 8 == 7 {
                let v = view(&a);
                let smp = samples_from_trace(&crate::v2e::V2eStep::from_arena(&a), 0, v.tick_count);
                if k == 7 {
                    t.reset(&v);
                }
                h.link_pay += t.step_v2e(&v, &[smp]).iter().map(|x| x.links).sum::<f64>();
            }
        }
        h.links = t.v2e_chain_links(0);
        h
    }

    /// Positive control: Titan `land` link seeds (a dash about to land) re-dodged from the 2-wheel pose with no jump
    /// (TickOracle press), the tracker reset with the seed's dodge unseen so it opens the chain. Returns (links, pay).
    fn rock(p: ChainDashParams) -> (u32, f64) {
        let (mut links, mut pay) = (0u32, 0.0f64);
        for sd in crate::chain_seed::link_seeds().iter().filter(|s| !s.pre) {
            init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
            Arena::v2f_set_link_teams(0);
            let mut a = Arena::new(GameMode::Soccar);
            Arena::v2f_set_link_teams(-1);
            let c = a.add_car(Team::Blue, CarBodyConfig::OCTANE);
            a.sleep_ball();
            a.edit_ball_state(|b| b.phys.pos = Vec3A::new(3500.0, 4500.0, 93.0));
            a.set_car_state_full(c, link_car(sd, None));
            let neutral = CarControls { throttle: 0.0, handbrake: true, ..CarControls::DEFAULT };
            let view = |a: &Arena| crate::state::StateView::from_game_state(&rlgymppo::rlgym::GameState {
                game_mode: GameMode::Soccar,
                tick_count: a.tick_count(),
                ball: *a.get_ball_state(),
                cars: vec![(*a.get_car_info(0), *a.get_car_state(0))],
                boost_pads: Vec::new(),
                events: Vec::new(),
            });
            let mut t = ChainDashTracker::new(p.clone());
            let mut v0 = view(&a);
            v0.cars[0].has_flipped = false;
            t.reset(&v0);
            let (mut dir, mut prev_jump) = (Dir { pitch: sd.dodge_pitch, roll: sd.dodge_roll }, false);
            for k in 0..240u64 {
                let st = *a.get_car_state(c);
                let w = st.wheels_with_contact().iter().filter(|w| w.is_some()).count();
                let pose = w < 3 && !st.has_jumped && !st.has_flipped && !st.has_double_jumped && st.phys.pos.z < dash_macro::MAX_Z;
                let press = pose && !prev_jump;
                a.set_car_controls(c, if press { CarControls { jump: true, pitch: dir.pitch, roll: dir.roll, ..neutral } } else { neutral });
                prev_jump = press;
                a.step_tick();
                if press {
                    dir.roll = -dir.roll;
                }
                if std::env::var("HOP_TRACE").is_ok_and(|v| v == "2") && links == 0 {
                    let s = a.get_car_state(c);
                    let w = s.wheels_with_contact().iter().filter(|w| w.is_some()).count();
                    eprintln!("rock k{k} press{} z{:.1} w{w} hj{} hf{} hdj{} links{}", u8::from(press), s.phys.pos.z, u8::from(s.has_jumped), u8::from(s.has_flipped), u8::from(s.has_double_jumped), t.v2e_chain_links(0));
                }
                if k % 8 == 7 {
                    let v = view(&a);
                    let smp = samples_from_trace(&crate::v2e::V2eStep::from_arena(&a), 0, v.tick_count);
                    pay += t.step_v2e(&v, &[smp]).iter().map(|x| x.links).sum::<f64>();
                }
            }
            links += t.v2e_chain_links(0);
        }
        (links, pay)
    }

    /// Emmett (2026-12-07): the press pose each Titan `land` seed reaches in sim: first tick where a dodge press is
    /// possible (< 3 wheels, flags clear, z < MAX_Z), no input before it. (tick, |roll| deg, z, roll rate rad/s about
    /// forward). None if it never gets there in 30 ticks.
    pub(super) fn press_pose(sd: &crate::chain_seed::LinkSeed) -> Option<(u32, f32, f32, f32)> {
        press_pose_car(link_car(sd, None))
    }

    fn press_pose_car(car: CarState) -> Option<(u32, f32, f32, f32)> {
        init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
        Arena::v2f_set_link_teams(0);
        let mut a = Arena::new(GameMode::Soccar);
        Arena::v2f_set_link_teams(-1);
        let c = a.add_car(Team::Blue, CarBodyConfig::OCTANE);
        a.sleep_ball();
        a.edit_ball_state(|b| b.phys.pos = Vec3A::new(3500.0, 4500.0, 93.0));
        a.set_car_state_full(c, car);
        a.set_car_controls(c, CarControls { throttle: 0.0, handbrake: true, ..CarControls::DEFAULT });
        for k in 0..30u32 {
            a.step_tick();
            let st = *a.get_car_state(c);
            let w = st.wheels_with_contact().iter().filter(|w| w.is_some()).count();
            if w < 3 && !st.has_jumped && !st.has_flipped && !st.has_double_jumped && st.phys.pos.z < dash_macro::MAX_Z {
                let m = st.phys.rot_mat;
                let roll = (-m.y_axis.z).atan2(m.z_axis.z).to_degrees().abs();
                return Some((k, roll, st.phys.pos.z, st.phys.ang_vel.dot(m.x_axis)));
            }
        }
        None
    }

    /// `PRESS_OUT=<csv> INDOCOCO_V2E_CHAIN=1 cargo test ... chain_stage0::hop_physics::land_seed_press_poses`: one row
    /// per seed of `link_seeds()` (pre rows empty) for `assets/chain_seed/titan_link_seed_press.csv`.
    #[test]
    fn land_seed_press_poses() {
        let Ok(out) = std::env::var("PRESS_OUT") else {
            eprintln!("skipped: set PRESS_OUT");
            return;
        };
        let mut t = String::from("idx,press_tick,abs_roll_deg,z,roll_rate\n");
        for (i, sd) in crate::chain_seed::link_seeds().iter().enumerate() {
            match (sd.pre, press_pose(sd)) {
                (false, Some((k, r, z, rr))) => t += &format!("{i},{k},{r:.2},{z:.2},{rr:.3}\n"),
                _ => t += &format!("{i},,,,\n"),
            }
        }
        std::fs::write(out, t).unwrap();
    }

    /// Press pose of the V2g2 chain_seed draw (press_roll filter + roll shift), post warm-up in sim: `PRESS_SHIFT=1`.
    #[test]
    fn press_pose_shift() {
        if std::env::var("PRESS_SHIFT").ok().as_deref() != Some("1") {
            eprintln!("skipped: set PRESS_SHIFT=1");
            return;
        }
        for (lo, hi, shift) in [(0.0f32, 90.0f32, 0.0f32), (12.0, 26.0, 0.0), (12.0, 26.0, 5.0), (12.0, 26.0, 8.0), (12.0, 26.0, 10.0), (12.0, 26.0, 12.0)] {
            let mut rs = Vec::new();
            let (mut rr, mut zs, mut n) = (Vec::new(), Vec::new(), 0usize);
            for i in crate::chain_seed::press_filtered([lo, hi]) {
                n += 1;
                let sd = &crate::chain_seed::link_seeds()[i];
                let car = crate::chain_seed::roll_toward_flat(link_car(sd, None), shift);
                if let Some((_, r, z, w)) = press_pose_car(car) {
                    rs.push(r);
                    zs.push(z);
                    rr.push(w.abs());
                }
            }
            for v in [&mut rs, &mut zs, &mut rr] {
                v.sort_by(f32::total_cmp);
            }
            let q = |v: &Vec<f32>, p: f64| v.get(((v.len() as f64 - 1.0) * p) as usize).copied().unwrap_or(f32::NAN);
            println!("PRESS roll [{lo},{hi}] shift {shift}: seeds {n} pressed {} |roll| p25 {:.1} p50 {:.1} p75 {:.1} z p50 {:.1} |rr| p50 {:.2}",
                rs.len(), q(&rs, 0.25), q(&rs, 0.5), q(&rs, 0.75), q(&zs, 0.5), q(&rr, 0.5));
        }
    }

    /// Trace vs arena around a wavedash landing: `TRACE_DODGE=1` prints per tick the trace sample (has_flipped,
    /// flip_time, floor) and the arena's has_flipped, for the first Titan land seed re-dodged once.
    #[test]
    fn trace_dodge_flags() {
        if std::env::var("TRACE_DODGE").ok().as_deref() != Some("1") {
            eprintln!("skipped: set TRACE_DODGE=1");
            return;
        }
        let mut tr = ChainDashTracker::new(v2g());
        for sd in crate::chain_seed::link_seeds().iter().filter(|s| !s.pre).take(3) {
            init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
            Arena::v2f_set_link_teams(0);
            let mut a = Arena::new(GameMode::Soccar);
            Arena::v2f_set_link_teams(-1);
            let c = a.add_car(Team::Blue, CarBodyConfig::OCTANE);
            a.sleep_ball();
            a.set_car_state_full(c, link_car(sd, None));
            let neutral = CarControls { throttle: 0.0, handbrake: true, ..CarControls::DEFAULT };
            let view = |a: &Arena| crate::state::StateView::from_game_state(&rlgymppo::rlgym::GameState {
                game_mode: GameMode::Soccar, tick_count: a.tick_count(), ball: *a.get_ball_state(),
                cars: vec![(*a.get_car_info(0), *a.get_car_state(0))], boost_pads: Vec::new(), events: Vec::new(),
            });
            tr.reset(&view(&a));
            let mut ar = Vec::new();
            for k in 0..96u64 {
                let press = k == 1 && std::env::var("TRACE_NOPRESS").is_err();
                a.set_car_controls(c, if press { CarControls { jump: true, pitch: -1.0, ..neutral } } else { neutral });
                a.step_tick();
                let st = *a.get_car_state(c);
                ar.push((st.has_flipped, st.flip_time, st.wheels_with_contact().iter().filter(|w| w.is_some()).count()));
                if k % 8 == 7 {
                    let v = view(&a);
                    let smp = samples_from_trace(&crate::v2e::V2eStep::from_arena(&a), 0, v.tick_count);
                    for (j, x) in smp.iter().enumerate() {
                        let (hf, ft, w) = ar[(k - 7) as usize + j];
                        println!("TD k{} tick{} trace hf{} ft{:.3} floor{} pose{} | arena hf{} ft{:.3} w{}", k - 7 + j as u64, x.tick, u8::from(x.has_flipped), x.flip_time, u8::from(x.on_floor), u8::from(x.floor_pose), u8::from(hf), ft, w);
                    }
                    let p = tr.step_v2e(&v, &[smp]);
                    println!("TD decision end k{k}: dodged {} links {:.3} chain links {}", p[0].dodged, p[0].links, tr.v2e_chain_links(0));
                }
            }
        }
    }

    fn v2g() -> ChainDashParams {
        ChainDashParams {
            v2f_link_bonus: 1.0,
            v2f_link_bonus_cap: 6.0,
            v2f_link_min_gain: 50.0,
            v2f_link_max_speed: 2200.0,
            v2f_clawback_drop: 200.0,
            ..ChainDashParams::default()
        }
    }

    #[test]
    fn jump_then_dodge_hops_link_pay() {
        if std::env::var("INDOCOCO_V2E_CHAIN").ok().as_deref() != Some("1") {
            eprintln!("skipped: set INDOCOCO_V2E_CHAIN=1");
            return;
        }
        for release in 1usize..=7 {
            let g = run(release, v2g());
            let g2 = run(release, ChainDashParams { v2g2_bonus_max_z: 40.0, ..v2g() });
            println!("HOP release {release}: V2g {g:?}\nHOP release {release}: V2g2 {g2:?}");
            assert_eq!(g2.link_pay, 0.0, "V2g2 pays no hop link: {g2:?}");
            if release <= 3 {
                // jump press, 1-3 ticks up, dodge press: the car is still on >= 3 wheels at the press for the 1- and
                // 2-tick cases (no dodge at all); any dodge that does start is airborne (0 floor wheels), so no link
                assert_eq!((g.links, g.link_pay), (0, 0.0), "V2g pays no link on a jump-then-dodge hop: {g:?}");
            }
        }
        let wide = ChainDashParams { v2e_chain_start_max: 3000.0, ..v2g() };
        let r = rock(wide.clone());
        let r2 = rock(ChainDashParams { v2g2_bonus_max_z: 40.0, ..wide });
        println!("HOP rock control (Titan land seeds, 2-wheel no-jump re-dodges): V2g links {} pay {:.3} | V2g2 links {} pay {:.3}", r.0, r.1, r2.0, r2.1);
        assert!(r.0 > 0 && r.1 > 0.0, "rock links must pay in V2g (control): {r:?}");
        assert!(r2.0 > 0 && r2.1 > 0.0, "rock links must still pay in V2g2: {r2:?}");
    }
}
