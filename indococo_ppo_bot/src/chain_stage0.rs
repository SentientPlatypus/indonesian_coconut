//! V2g Stage 0 (Emmett's final spec, Gene-approved 2026-12-07; Chiefs' chain_curriculum/proposal.md §2 "0a"): can the
//! ts8 dash macro (as deploy runs it for 270-wide models: V2 1-tick release, no link trigger) produce chain links on purpose? A scripted controller drives one car from Titan dash
//! landings (`assets/chain_seed/titan_land.csv`, 1500 "land" rows: z, vel, ang vel, quat) on the training sim
//! (RocketGPU compat arena: the same kernel trigger as training), stepped exactly like the trainer (8-tick steps, the
//! V2 1-tick release, the kernel trigger per tick). Boostless, throttle 1, heading rotated to +y, ball parked far away.
//!
//! Spawn = the training `chain_seed` pose (just landed, flip left, < 3 wheels down, nose down 11 deg). Schedules:
//!  * `Alternate`: release on one step, jump + forward on the next;
//!  * `Cycle3`: jump + forward, jump + forward, release (24-tick cycle);
//!  * `Hold`: jump + forward held every step;
//!  * `Oracle`: jump + forward exactly on steps that start in the link pose (the best a ts8 policy can do).
//! Plus `stage0_sweep` (`STAGE0_SWEEP=1`): a per-tick (120 Hz) greedy controller with no macro at all, the physics upper
//! bound for any macro.
//!
//! Tick-exact truth (same rules as `chain_truth`): dodge = `has_flipped` rising edge; dash landing = first tick with
//! >= 3 wheels in contact and z < 40 after a dodge; a link = a dodge that starts at z < 40 within
//! `V2F_LINK_WINDOW_TICKS` (36) of the previous dash landing, below the macro's MAX_Z (150), and lands within 30 ticks
//! (0.25 s, a wavedash). Gate G0 (Emmett / Chiefs): links per armed landing >= 0.7,
//! median link start-to-start <= 24 ticks, >= 4 consecutive links from a 1400 uu/s seed.
//! Run: `STAGE0=1 cargo test --release --features train,ripple --lib chain_stage0 -- --nocapture --test-threads 1`
//! (`STAGE0_TRIGGER=1` arms the V2f link trigger for comparison; the quick unit tests below always run).
use rlgymppo::dash_macro;
use rlgymppo::rlgym::rocketsim::{init, Arena, CarBodyConfig, CarControls, CarState, GameMode, Team, Vec3A};

/// Dodge -> landing within 0.25 s = a wavedash (the V2c metric / Chiefs' proxy).
const WAVEDASH: usize = 30;
const WINDOW: usize = rlgymppo::dash_macro::V2F_LINK_WINDOW_TICKS as usize;
pub(crate) use crate::chain_seed::{TitanLand, titan_lands};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Schedule {
    Alternate,
    /// The best legal ts8 cycle without re-edge: jump + forward for 2 steps (ground jump, then the V2 1-tick release
    /// dodge), release 1 step.
    Cycle3,
    Hold,
    /// The best a ts8 policy can do with the step-level macro: jump + forward exactly on the steps that start with the
    /// flip available low and < 3 wheels down (`has_jumped` false: the rocking post-landing link pose), else drive.
    Oracle,
}

/// Per-seed result.
#[derive(Clone, Debug, Default)]
pub(crate) struct Run {
    pub dash_landings: usize,
    /// Dash landings followed by a link inside the window (excluding landings in the last WINDOW ticks).
    pub armed_with_link: usize,
    pub armed_counted: usize,
    /// Start-to-start ticks between consecutive linked dodges.
    pub gaps: Vec<usize>,
    pub max_links_in_chain: usize,
    pub speed_end: f32,
    /// `ReplayProxyDash` (h2h eval counter) floor dashes / links, per 8-tick step.
    pub proxy_dashes: usize,
    pub proxy_links: usize,
    /// Dash landing -> next dodge start (ticks), every landing followed by a dodge within 2 windows.
    pub land_to_dodge: Vec<usize>,
}

/// The seed as the training `chain_seed` setter spawns it (pre-armed: just landed from a dodge, nose-down 11 deg, spin
/// clamped to 4 rad/s), heading +y at (0, -4000); `speed` overrides |v_xy| if set.
pub(crate) fn seed_car(s: &TitanLand, speed: Option<f32>) -> CarState {
    let mut c = crate::chain_seed::seeded_car(s, Vec3A::new(0.0, -4000.0, 17.0), Vec3A::Y, 11f32.to_radians(), 4.0, 0.0);
    if let Some(sp) = speed {
        let h = (c.phys.vel.x * c.phys.vel.x + c.phys.vel.y * c.phys.vel.y).sqrt().max(1.0);
        c.phys.vel.x *= sp / h;
        c.phys.vel.y *= sp / h;
    }
    c
}

/// Drives one seed for `ticks` physics ticks with the given schedule (trigger armed for Blue).
pub(crate) fn drive(car: CarState, schedule: Schedule, ticks: usize) -> Run {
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
    // wheel contacts of the seeded pose (else tick 0 reads the default state's contacts: the Raxx pitfall)
    a.refresh_car_contacts(c);
    let ctl = |jump: bool, pitch: f32| CarControls { jump, pitch, throttle: 1.0, ..CarControls::DEFAULT };
    let steps = ticks / crate::consts::TICK_SKIP as usize;
    let (mut trace, mut prev_flipped) = (Vec::<(bool, bool)>::with_capacity(ticks), car.has_flipped); // (dodge start, dash landing)
    let (mut dodge_air, mut last_press) = (false, false);
    // Chiefs' replay proxy (`ReplayProxyDash`, the h2h eval counter since f7ae752), sampled once per 8-tick step.
    let mut proxy = crate::rewards::chain_dash::ReplayProxyDash::default();
    let view = |a: &Arena| crate::state::StateView::from_game_state(&rlgymppo::rlgym::GameState {
        game_mode: GameMode::Soccar,
        tick_count: a.tick_count(),
        ball: *a.get_ball_state(),
        cars: vec![(*a.get_car_info(0), *a.get_car_state(0))],
        boost_pads: Vec::new(),
        events: Vec::new(),
    });
    proxy.reset(&view(&a));
    let (mut pdash, mut plink) = (0usize, 0usize);
    let tr = std::env::var("STAGE0_TRACE").is_ok_and(|v| v == "1");
    for step in 0..steps {
        let now = match (step, schedule) {
            (_, Schedule::Hold) => ctl(true, -1.0),
            (_, Schedule::Alternate) => {
                last_press = !last_press;
                ctl(last_press, -1.0)
            }
            (_, Schedule::Cycle3) => ctl(step % 3 != 0, -1.0),
            (_, Schedule::Oracle) => {
                let st = a.get_car_state(c);
                let w = st.wheels_with_contact().iter().filter(|w| w.is_some()).count();
                let pose = w < 3 && !st.has_jumped && !st.has_flipped && !st.has_double_jumped && st.phys.pos.z < dash_macro::MAX_Z;
                ctl(pose, -1.0)
            }
        };
        // The dash macro exactly as training / deploy run it for 270-wide models: the V2 1-tick release.
        a.set_car_controls(c, now);
        let released = dash_macro::release(&mut a);
        for k in 0..crate::consts::TICK_SKIP {
            a.step_tick();
            if k == 0 {
                dash_macro::restore(&mut a, &released);
            }
            let st = a.get_car_state(c);
            let start = st.has_flipped && !prev_flipped && st.phys.pos.z < dash_macro::MAX_Z;
            prev_flipped = st.has_flipped;
            let wheels = st.wheels_with_contact().iter().filter(|w| w.is_some()).count();
            if st.has_flipped && wheels < 3 {
                dodge_air = true;
            }
            let land = dodge_air && wheels >= 3 && st.phys.pos.z < 40.0;
            if land {
                dodge_air = false;
            }
            if tr {
                eprintln!(
                    "t{} step{step} k{k} jump{} z{:.1} w{wheels} hj{} hf{} ft{:.3} start{start} land{land}",
                    trace.len(), u8::from(a.get_car_controls(c).jump), st.phys.pos.z, u8::from(st.has_jumped), u8::from(st.has_flipped), st.flip_time
                );
            }
            trace.push((start, land));
        }
        if let Some(e) = proxy.step(&view(&a)).first() {
            pdash += usize::from(e.dash);
            plink += usize::from(e.link);
        }
    }
    let st = a.get_car_state(c);
    let mut r = score(&trace);
    (r.proxy_dashes, r.proxy_links) = (pdash, plink);
    r.speed_end = (st.phys.vel.x * st.phys.vel.x + st.phys.vel.y * st.phys.vel.y).sqrt();
    r
}

/// Per-tick (120 Hz) greedy chain policy for the physics feasibility sweep: no macro, no step granularity.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Greedy {
    /// Dodge pitch (-1 = forward).
    pub pitch: f32,
    /// Ground jump hold (ticks) when the car is on >= 3 wheels.
    pub jump_ticks: usize,
    /// Dodge once descending below this z (uu) after a ground jump.
    pub z_dodge: f32,
    /// Air pitch while waiting for the dodge (+ = nose up, the classic wavedash tilt).
    pub tilt: f32,
}

/// The best a per-tick controller can do (upper bound for any macro): from the link pose (< 3 wheels, flip left) dodge at
/// once; on >= 3 wheels ground-jump `jump_ticks`, tilt, and dodge when falling below `z_dodge`.
pub(crate) fn drive_greedy(car: CarState, g: Greedy, ticks: usize) -> Run {
    init(concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"), true).expect("collision meshes");
    let mut a = Arena::new(GameMode::Soccar);
    let c = a.add_car(Team::Blue, CarBodyConfig::OCTANE);
    a.sleep_ball();
    a.edit_ball_state(|b| b.phys.pos = Vec3A::new(3500.0, 4500.0, 93.0));
    a.set_car_state_full(c, car);
    a.refresh_car_contacts(c);
    let (mut trace, mut prev_flipped, mut dodge_air) = (Vec::with_capacity(ticks), car.has_flipped, false);
    let (mut hold, mut prev_jump) = (0usize, false);
    for _ in 0..ticks {
        let st = a.get_car_state(c);
        let w = st.wheels_with_contact().iter().filter(|w| w.is_some()).count();
        let flip_left = !st.has_flipped && !st.has_double_jumped;
        let mut ctl = CarControls { throttle: 1.0, ..CarControls::DEFAULT };
        if hold > 0 {
            hold -= 1;
            ctl.jump = true;
        } else if w >= 3 {
            if !prev_jump {
                ctl.jump = true;
                hold = g.jump_ticks.saturating_sub(1);
            }
        } else if flip_left && st.phys.pos.z < dash_macro::MAX_Z && (!st.has_jumped || (st.phys.vel.z < 0.0 && st.phys.pos.z < g.z_dodge)) {
            ctl.jump = !prev_jump;
            ctl.pitch = g.pitch;
        } else {
            ctl.pitch = g.tilt;
        }
        prev_jump = ctl.jump;
        a.set_car_controls(c, ctl);
        a.step_tick();
        let st = a.get_car_state(c);
        let start = st.has_flipped && !prev_flipped && st.phys.pos.z < dash_macro::MAX_Z;
        prev_flipped = st.has_flipped;
        let wheels = st.wheels_with_contact().iter().filter(|w| w.is_some()).count();
        if st.has_flipped && wheels < 3 {
            dodge_air = true;
        }
        let land = dodge_air && wheels >= 3 && st.phys.pos.z < 40.0;
        if land {
            dodge_air = false;
        }
        trace.push((start, land));
    }
    let st = a.get_car_state(c);
    let mut r = score(&trace);
    r.speed_end = (st.phys.vel.x * st.phys.vel.x + st.phys.vel.y * st.phys.vel.y).sqrt();
    r
}

/// Links, gaps and chain lengths from a per-tick (dodge start, dash landing) trace.
pub(crate) fn score(trace: &[(bool, bool)]) -> Run {
    let n = trace.len();
    let mut r = Run::default();
    let lands: Vec<usize> = (0..n).filter(|&t| trace[t].1).collect();
    let starts: Vec<usize> = (0..n).filter(|&t| trace[t].0).collect();
    r.dash_landings = lands.len();
    let mut links: Vec<usize> = Vec::new(); // start ticks of linked dodges
    for &l in &lands {
        // a link: the next dodge starts inside the window and is a wavedash (its dash landing within WAVEDASH ticks)
        let link = starts
            .iter()
            .copied()
            .find(|&s| s > l && !lands.iter().any(|&l2| l2 > l && l2 < s))
            .filter(|&s| s <= l + WINDOW && lands.iter().any(|&l2| l2 > s && l2 <= s + WAVEDASH));
        if l + WINDOW < n {
            r.armed_counted += 1;
            r.armed_with_link += usize::from(link.is_some());
        }
        if let Some(s) = link {
            links.push(s);
        }
        if let Some(&s) = starts.iter().find(|&&s| s > l && s <= l + 2 * WINDOW) {
            r.land_to_dodge.push(s - l);
        }
    }
    // chain = consecutive links whose start-to-start gap is <= 2 windows (one landing between them)
    let mut cur = 0usize;
    let mut prev: Option<usize> = None;
    for &s in &links {
        match prev {
            Some(p) if s - p <= 2 * WINDOW => {
                r.gaps.push(s - p);
                cur += 1;
            }
            _ => cur = 1,
        }
        r.max_links_in_chain = r.max_links_in_chain.max(cur);
        prev = Some(s);
    }
    r
}

/// Gate G0 summary over runs.
pub(crate) fn summary(runs: &[Run]) -> (f64, f64, usize) {
    let counted: usize = runs.iter().map(|r| r.armed_counted).sum();
    let linked: usize = runs.iter().map(|r| r.armed_with_link).sum();
    let mut gaps: Vec<usize> = runs.iter().flat_map(|r| r.gaps.iter().copied()).collect();
    gaps.sort_unstable();
    let med = if gaps.is_empty() { f64::NAN } else { gaps[gaps.len() / 2] as f64 };
    (linked as f64 / counted.max(1) as f64, med, gaps.len())
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let mut t = vec![(false, false); 200];
        t[10].1 = true; // dash landing
        t[20].0 = true; // link 10 ticks later
        t[30].1 = true;
        t[45].0 = true; // link, gap 25
        t[60].1 = true; // last landing: no link but counted (60 + 36 < 200)
        t[100].0 = true; // a dodge with no landing after it (not a wavedash), not after a landing window either
        let r = score(&t);
        assert_eq!((r.dash_landings, r.armed_counted, r.armed_with_link), (3, 3, 2));
        assert_eq!(r.gaps, vec![25]);
        assert_eq!(r.max_links_in_chain, 2);
    }

    /// The Stage 0 gate run (`STAGE0=1`): all 1500 seeds at their own speed for 3 s, plus every seed at 1400 uu/s.
    #[test]
    fn stage0_gate() {
        if std::env::var("STAGE0").ok().as_deref() != Some("1") {
            eprintln!("skipped: set STAGE0=1");
            return;
        }
        let seeds = titan_lands();
        let n: usize = std::env::var("STAGE0_N").ok().and_then(|v| v.parse().ok()).unwrap_or(seeds.len());
        for sched in [Schedule::Alternate, Schedule::Cycle3, Schedule::Hold, Schedule::Oracle] {
            let runs: Vec<Run> = seeds.iter().take(n).map(|s| drive(seed_car(s, None), sched, 360)).collect();
            let (lpl, med, ng) = summary(&runs);
            let r1400: Vec<Run> = seeds.iter().take(n).map(|s| drive(seed_car(s, Some(1400.0)), sched, 360)).collect();
            let (lpl14, med14, _) = summary(&r1400);
            let ge4 = r1400.iter().filter(|r| r.max_links_in_chain >= 4).count();
            let mut chains: Vec<usize> = r1400.iter().map(|r| r.max_links_in_chain).collect();
            chains.sort_unstable();
            let (best, med_chain) = (chains.last().copied().unwrap_or(0), chains[chains.len() / 2]);
            let land: usize = runs.iter().map(|r| r.dash_landings).sum();
            let (pd, pl): (usize, usize) = runs.iter().fold((0, 0), |a, r| (a.0 + r.proxy_dashes, a.1 + r.proxy_links));
            let mut l2d: Vec<usize> = runs.iter().flat_map(|r| r.land_to_dodge.iter().copied()).collect();
            l2d.sort_unstable();
            let le = |g: usize| l2d.iter().filter(|&&x| x <= g).count() as f64 / l2d.len().max(1) as f64;
            let pct = |q: f64| l2d.get(((l2d.len() as f64 - 1.0) * q) as usize).copied().unwrap_or(0);
            let pass = lpl >= 0.7 && med <= 24.0 && med_chain >= 4;
            println!(
                "STAGE0 trigger={} {sched:?}: seeds {n} dash landings {land} links/armed landing {lpl:.3} median gap {med} ticks (n {ng}) | \
                 proxy (8-tick) dashes {pd} links {pl} links/dash {:.3} | landing->next dodge ticks p25/p50/p75 {}/{}/{} share <=12 {:.2} <=20 {:.2} <=28 {:.2} | \
                 @1400: links/armed {lpl14:.3} median gap {med14} median chain {med_chain} seeds with >=4 links {ge4}/{n} best chain {best} | G0 {}",
                std::env::var("STAGE0_TRIGGER").is_ok_and(|v| v == "1"),
                pl as f64 / pd.max(1) as f64,
                pct(0.25), pct(0.5), pct(0.75), le(12), le(20), le(28),
                if pass { "PASS" } else { "FAIL" }
            );
        }
    }

    /// Physics feasibility (`STAGE0_SWEEP=1`): the per-tick greedy controller over a small grid, 100 seeds at 1400 uu/s.
    #[test]
    fn stage0_sweep() {
        if std::env::var("STAGE0_SWEEP").ok().as_deref() != Some("1") {
            eprintln!("skipped: set STAGE0_SWEEP=1");
            return;
        }
        let seeds = titan_lands();
        for pitch in [-1.0f32, -0.5] {
            for jump_ticks in [1usize, 3] {
                for z_dodge in [25.0f32, 35.0] {
                    for tilt in [0.0f32, 0.5, 1.0] {
                        let g = Greedy { pitch, jump_ticks, z_dodge, tilt };
                        let runs: Vec<Run> = seeds.iter().take(100).map(|s| drive_greedy(seed_car(s, Some(1400.0)), g, 360)).collect();
                        let (lpl, med, ng) = summary(&runs);
                        let land: usize = runs.iter().map(|r| r.dash_landings).sum();
                        let mut ch: Vec<usize> = runs.iter().map(|r| r.max_links_in_chain).collect();
                        ch.sort_unstable();
                        let sp: f32 = runs.iter().map(|r| r.speed_end).sum::<f32>() / runs.len() as f32;
                        println!(
                            "SWEEP {g:?}: landings {land} links/armed {lpl:.3} median gap {med} (n {ng}) median chain {} best {} end speed {sp:.0}",
                            ch[ch.len() / 2], ch[ch.len() - 1]
                        );
                    }
                }
            }
        }
    }
}
