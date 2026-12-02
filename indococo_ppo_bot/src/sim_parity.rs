//! V2c step 0: the GPU-sim demo repro. Two cars, the hitter supersonic and nose-first into a parked victim, stepped
//! (a) tick by tick on the compat `Arena` (the CPU path evals use) and (b) through the `GpuBatch` the trainer uses
//! for `rocketgpu_cuda` (same shim code on a CPU RocketGPU build; the CUDA build swaps only the step kernel).
//! Root cause found with it: RocketGPU's demo branch returned before setting the hitter's bump cooldown, so the
//! trainer (which credits a demo via the hitter's `bump_cooldown_victim`) saw demos_against but never demos.
//! Run: `cargo test --release --features torch,ripple --lib sim_parity -- --nocapture` (KWI47_NOEVENTS=1 for the
//! trainer's event-derive path), or on any built binary `indococo-train sim-parity` (the same check via
//! [`supersonic_demo_check`]; on a CUDA build the batch path runs the CUDA step kernel, so it is the few-second GPU
//! smoke without a separate test build).
use crate::events::StepEvents;
use crate::state::StateView;
use rlgymppo::rlgym::GameState;
use rlgymppo::rlgym::rocketsim::{init_from_default, Arena, ArenaEvent, CarBodyConfig, CarControls, CarState, GameMode, GpuBatch, Team};

const TICKS: u32 = 8;

/// Hitter (blue, idx 0) at x0 driving +x at `speed` (boost held) into the parked orange victim (idx 1) at the origin.
fn setup(x0: f32, speed: f32) -> Arena {
    init_from_default(true).expect("load collision meshes");
    let mut a = Arena::new(GameMode::Soccar);
    a.add_car(Team::Blue, CarBodyConfig::OCTANE);
    a.add_car(Team::Orange, CarBodyConfig::OCTANE);
    let mut b = a.get_ball_state().clone();
    b.phys.pos = rlgymppo::rlgym::rocketsim::Vec3A::new(0.0, 3000.0, 93.0);
    a.set_ball_state(b);
    let mut h = CarState::default();
    h.phys.pos = rlgymppo::rlgym::rocketsim::Vec3A::new(x0, 0.0, 17.0);
    h.phys.vel = rlgymppo::rlgym::rocketsim::Vec3A::new(speed, 0.0, 0.0);
    h.boost = 100.0;
    a.set_car_state(0, h.core());
    let mut v = CarState::default();
    v.phys.pos = rlgymppo::rlgym::rocketsim::Vec3A::new(0.0, 0.0, 17.0);
    a.set_car_state(1, v.core());
    let ctl = CarControls { throttle: 1.0, boost: true, ..CarControls::DEFAULT };
    a.set_car_controls(0, ctl);
    a
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Outcome {
    pub demo_events: u32,
    pub bump_events: u32,
    pub victim_demoed: bool,
    pub supersonic_at_contact: bool,
    pub max_speed: f32,
    /// The trainer's hitter credit: `StepEvents::between(..)[0].demo` (what `demo` rewards, the training
    /// `demos` metric and mid-eval `demos_a/b` count).
    pub trainer_demo: u32,
    /// `StepEvents::between(..)[1].demoed` (what `demos_against_*` count).
    pub trainer_demoed: u32,
    /// The hitter's `bump_cooldown_victim` / timer right after the demo step.
    pub hitter_victim_after: Option<usize>,
    pub hitter_cooldown_after: f32,
}

fn view(a: &Arena, events: &[ArenaEvent]) -> StateView {
    let gs = GameState {
        game_mode: GameMode::Soccar,
        tick_count: a.tick_count(),
        ball: *a.get_ball_state(),
        cars: (0..a.num_cars()).map(|i| { let (info, s) = a.get_car_info_and_state(i); (*info, *s) }).collect(),
        boost_pads: (0..a.num_boost_pads()).map(|i| (*a.get_boost_pad_config(i), a.get_boost_pad_state(i))).collect(),
        events: events.to_vec(),
    };
    StateView::from_game_state(&gs)
}

fn credit(prev: &StateView, cur: &StateView, a: &Arena, o: &mut Outcome) {
    let e = StepEvents::between(prev, cur);
    o.trainer_demo += u32::from(e[0].demo);
    o.trainer_demoed += u32::from(e[1].demoed);
    if e[1].demoed {
        let h = a.get_car_state(0);
        o.hitter_victim_after = h.bump_cooldown_victim;
        o.hitter_cooldown_after = h.bump_cooldown_timer;
    }
}

fn observe(a: &Arena, o: &mut Outcome) {
    for e in a.get_last_step_events() {
        if let ArenaEvent::CarHitCar(h) = e {
            if h.is_demo { o.demo_events += 1 } else { o.bump_events += 1 }
        }
    }
    let h = a.get_car_state(0);
    o.max_speed = o.max_speed.max(h.phys.vel.length());
    if !o.victim_demoed && a.get_car_state(1).is_demoed {
        o.victim_demoed = true;
        o.supersonic_at_contact = h.is_supersonic;
    }
}

/// `steps` decisions of `TICKS` ticks on the compat arena.
pub fn run_arena(x0: f32, speed: f32, steps: u32) -> Outcome {
    let mut a = setup(x0, speed);
    let mut o = Outcome::default();
    let mut prev = view(&a, &[]);
    for _ in 0..steps {
        let mut ev = Vec::new();
        for _ in 0..TICKS {
            ev.extend_from_slice(a.step_tick());
        }
        let cur = view(&a, &ev);
        credit(&prev, &cur, &a, &mut o);
        prev = cur;
        for e in ev {
            if let ArenaEvent::CarHitCar(h) = e {
                if h.is_demo { o.demo_events += 1 } else { o.bump_events += 1 }
            }
        }
        observe_state(&a, &mut o);
    }
    o
}

fn observe_state(a: &Arena, o: &mut Outcome) {
    let h = a.get_car_state(0);
    o.max_speed = o.max_speed.max(h.phys.vel.length());
    if !o.victim_demoed && a.get_car_state(1).is_demoed {
        o.victim_demoed = true;
        o.supersonic_at_contact = h.is_supersonic;
    }
}

/// The trainer's batch path (`RgpuBackend`): set_env once, then step + write_back per decision.
pub fn run_batch(x0: f32, speed: f32, steps: u32, trace: bool) -> Outcome {
    let mut a = setup(x0, speed);
    let mut b = GpuBatch::new(&a, 1, 256);
    b.set_env(0, &mut a);
    let mut o = Outcome::default();
    let mut prev = view(&a, &[]);
    for s in 0..steps {
        b.set_controls(0, &a);
        b.step(TICKS);
        b.write_back(0, &mut a, TICKS);
        observe(&a, &mut o);
        let cur = view(&a, a.get_last_step_events());
        credit(&prev, &cur, &a, &mut o);
        prev = cur;
        if trace {
            let (h, v) = (a.get_car_state(0), a.get_car_state(1));
            eprintln!(
                "  batch step {s:2}: hitter x {:7.1} speed {:6.1} ss {} | victim x {:7.1} demoed {} timer {:.2}",
                h.phys.pos.x, h.phys.vel.length(), h.is_supersonic, v.phys.pos.x, v.is_demoed, v.demo_respawn_timer
            );
        }
    }
    o
}

/// `sim_parity_supersonic_demo`'s assertions as a callable check (the `sim-parity` subcommand): Ok(report) when both
/// scenarios demo on the arena and batch paths and the hitter is credited, Err(report) otherwise.
pub fn supersonic_demo_check() -> Result<String, String> {
    let noev = std::env::var("KWI47_NOEVENTS").unwrap_or_default();
    let mut rep = String::new();
    let mut ok = true;
    for &(x0, speed, steps) in &[(-1200.0f32, 2290.0f32, 8u32), (-4000.0, 1400.0, 30)] {
        let ar = run_arena(x0, speed, steps);
        let ba = run_batch(x0, speed, steps, std::env::var("SIM_PARITY_TRACE").is_ok());
        rep += &format!("x0 {x0} v0 {speed} KWI47_NOEVENTS={noev:?}\n  arena {ar:?}\n  batch {ba:?}\n");
        ok &= ar.victim_demoed && ar.victim_demoed == ba.victim_demoed;
        for o in [ar, ba] {
            ok &= o.trainer_demo == 1 && o.trainer_demoed == 1 && o.hitter_victim_after == Some(1);
        }
    }
    if ok { Ok(rep) } else { Err(rep) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Per-tick hitter contact trace on RocketGPU's compat arena and (with `kwi45_cpu_pred`) RocketSim CPU.
    macro_rules! tick_trace {
        ($rs:path, $name:expr) => {{
            use $rs as rs;
            rs::init_from_default(true).expect("meshes");
            for &(x0, speed) in &[(-600.0f32, 2290.0f32), (-400.0, 1200.0)] {
                let mut a = rs::Arena::new(rs::GameMode::Soccar);
                a.add_car(rs::Team::Blue, rs::CarBodyConfig::OCTANE);
                a.add_car(rs::Team::Orange, rs::CarBodyConfig::OCTANE);
                let mut b = a.get_ball_state().clone();
                b.phys.pos = rs::Vec3A::new(0.0, 3000.0, 93.0);
                a.set_ball_state(b);
                let mut h = rs::CarState::default();
                h.phys.pos = rs::Vec3A::new(x0, 0.0, 17.0);
                h.phys.vel = rs::Vec3A::new(speed, 0.0, 0.0);
                h.boost = 100.0;
                a.set_car_state(0, h.core());
                let mut v = rs::CarState::default();
                v.phys.pos = rs::Vec3A::new(0.0, 0.0, 17.0);
                a.set_car_state(1, v.core());
                a.set_car_controls(0, rs::CarControls { throttle: 1.0, boost: true, ..rs::CarControls::DEFAULT });
                let mut hit = None;
                for t in 0..60 {
                    let n = a.step_tick().iter().filter(|e| matches!(e, rs::ArenaEvent::CarHitCar(_))).count();
                    let (h, v) = (a.get_car_state(0).clone(), a.get_car_state(1).clone());
                    if n > 0 { hit = Some(t); }
                    if hit.is_some_and(|k| t >= k.max(1) - 1 && t <= k + 3) || n > 0 {
                        eprintln!("{} v0 {speed} tick {t:2}: hx {:7.1} |v| {:6.1} ss {} cd {:.3} victim {:?} | victim demoed {} hits {n}",
                            $name, h.phys.pos.x, h.phys.vel.length(), h.is_supersonic, h.bump_cooldown_timer,
                            h.bump_cooldown_victim, v.is_demoed);
                    }
                }
            }
        }};
    }

    #[test]
    fn sim_parity_tick_trace() {
        if std::env::var("SIM_PARITY_TRACE").is_err() { return; }
        tick_trace!(rlgymppo::rlgym::rocketsim, "rocketgpu");
        #[cfg(feature = "kwi45_cpu_pred")]
        tick_trace!(rocketsim_cpu, "rocketsim");
    }

    #[test]
    fn sim_parity_supersonic_demo() {
        let noev = std::env::var("KWI47_NOEVENTS").unwrap_or_default();
        for &(x0, speed, steps) in &[(-1200.0f32, 2290.0f32, 8u32), (-4000.0, 1400.0, 30)] {
            let ar = run_arena(x0, speed, steps);
            let ba = run_batch(x0, speed, steps, std::env::var("SIM_PARITY_TRACE").is_ok());
            eprintln!("x0 {x0} v0 {speed} KWI47_NOEVENTS={noev:?}\n  arena {ar:?}\n  batch {ba:?}");
            assert!(ar.victim_demoed, "compat arena: no demo (scenario broken)");
            assert_eq!(ar.victim_demoed, ba.victim_demoed, "batch path lost the demo");
            // V2c step 0: RocketSim credits the demoer (bump cooldown victim set on a demo); RocketGPU 1.4.1 did not,
            // so StepEvents.demo (demo reward, demos metric, mid-eval demos_a/b) never fired on RocketGPU.
            for (name, o) in [("arena", ar), ("batch", ba)] {
                assert_eq!(o.trainer_demo, 1, "{name}: hitter not credited with the demo");
                assert_eq!(o.trainer_demoed, 1, "{name}: victim demoed count");
                assert_eq!(o.hitter_victim_after, Some(1), "{name}: hitter bump_cooldown_victim after the demo");
            }
        }
    }
}
