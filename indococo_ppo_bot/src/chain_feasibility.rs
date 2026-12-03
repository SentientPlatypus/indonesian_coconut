//! V2c step 3: can a scripted controller chain wavedashes at tick skip 8 (6 and 4 for comparison) with the V2 dash
//! macro and only the 90-entry action table? Grid-searches a jump / tilt / dodge cycle per tick skip on the training
//! sim (RocketGPU compat arena) and reports the trainer's own `ChainDashTracker` counts and the boostless speed.
//! Run: `CHAIN_FEAS=1 cargo test --release --features torch,ripple --lib chain_feas -- --nocapture`.
use crate::action::LookupNoMask;
use crate::rewards::chain_dash::{ChainDashParams, ChainDashTracker};
use crate::state::StateView;
use rlgymppo::dash_macro;
use rlgymppo::rlgym::GameState;
use rlgymppo::rlgym::rocketsim::{
    init_from_default, Arena, CarBodyConfig, CarControls, CarState, GameMode, Team, Vec3A,
};

pub(crate) const SECONDS: f64 = 30.0;
const V0: f32 = 1400.0;

pub(crate) fn view(a: &Arena) -> StateView {
    let gs = GameState {
        game_mode: GameMode::Soccar,
        tick_count: a.tick_count(),
        ball: *a.get_ball_state(),
        cars: (0..a.num_cars()).map(|i| { let (info, s) = a.get_car_info_and_state(i); (*info, *s) }).collect(),
        boost_pads: (0..a.num_boost_pads()).map(|i| (*a.get_boost_pad_config(i), a.get_boost_pad_state(i))).collect(),
        events: Vec::new(),
    };
    StateView::from_game_state(&gs)
}

/// One scripted cycle: jump `hold` decisions from the ground, then air decisions that steer the nose to `tilt`
/// degrees above the horizon (a bang-bang pitch controller on the table's pitch -1/0/1, as a policy could from
/// obs rotation + angular velocity) until the dodge, then a forward dodge (table action: jump + pitch -1, handbrake on). The dodge fires either `wait` decisions after
/// the jump (`react = None`) or as soon as the predicted time to land is below `react` ticks.
#[derive(Clone, Copy, Debug)]
pub struct Script {
    pub hold: u32,
    pub tilt: f32,
    pub wait: u32,
    pub react: Option<f32>,
    pub ground: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Result {
    pub landings: u32,
    pub chain_landings: u32,
    pub max_chain: u32,
    pub mean_speed: f64,
    pub end_speed: f64,
    /// Mean seconds between consecutive wavedash landings.
    pub mean_interval_s: f64,
    pub min_interval_s: f64,
}

fn idx(table: &LookupNoMask, f: impl Fn(&CarControls) -> bool) -> usize {
    (0..crate::action::N_ACTIONS).find(|&i| f(&table.controls(i))).expect("action in table")
}

fn time_to_land_ticks(s: &CarState) -> f32 {
    let (z, vz) = (s.phys.pos.z - 17.0, s.phys.vel.z);
    let g = 650.0f32;
    ((vz + (vz * vz + 2.0 * g * z.max(0.0)).sqrt()) / g) * 120.0
}

/// Runs `script` (None = plain throttle) for `SECONDS` at `ts` ticks per decision, macro on.
pub fn run(ts: u32, script: Option<Script>) -> Result {
    run_with(ts, script, None)
}

/// [`run`], also pushing the car's `StateView` after every tick into `rec` (ground truth for `chain_truth`).
pub fn run_with(ts: u32, script: Option<Script>, mut rec: Option<&mut Vec<StateView>>) -> Result {
    init_from_default(true).expect("meshes");
    let table = LookupNoMask::default();
    let throttle = idx(&table, |c| c.throttle == 1.0 && c.steer == 0.0 && !c.boost && !c.handbrake && !c.jump);
    let jump = idx(&table, |c| c.jump && c.pitch == 0.0 && c.yaw == 0.0 && c.roll == 0.0 && !c.boost);
    let dodge = idx(&table, |c| c.jump && c.pitch == -1.0 && c.yaw == 0.0 && c.roll == 0.0 && !c.boost);
    let tilt = |p: f32| idx(&table, |c| !c.jump && c.pitch == p && c.yaw == 0.0 && c.roll == 0.0 && !c.boost && c.steer == 0.0 && (p != 0.0 || c.throttle == 1.0));
    let mut a = Arena::new(GameMode::Soccar);
    a.add_car(Team::Blue, CarBodyConfig::OCTANE);
    let mut b = *a.get_ball_state();
    b.phys.pos = Vec3A::new(3500.0, 4000.0, 93.0);
    a.set_ball_state(b);
    let mut s = CarState::default();
    s.phys.pos = Vec3A::new(0.0, -4600.0, 17.0);
    // facing +y: yaw 90 degrees
    s.phys.rot_mat = rlgymppo::rlgym::rocketsim::Mat3A::from_rotation_z(std::f32::consts::FRAC_PI_2);
    s.phys.vel = Vec3A::new(0.0, V0, 0.0);
    s.boost = 0.0;
    a.set_car_state(0, s.core());
    a.edit_car_state_full(0, |s| s.set_contact_flags(true, [true; 4]));
    let mut dash = ChainDashTracker::new(ChainDashParams::default());
    dash.reset(&view(&a));
    let mut out = Result::default();
    let decisions = (SECONDS * 120.0 / f64::from(ts)) as u32;
    let (mut phase, mut k) = (0u32, 0u32); // 0 ground, 1 jump held, 2 air wait, 3 dodged
    let mut speed_sum = 0.0;
    let mut prev_nose = 0.0f32;
    let (mut last_land, mut gaps): (Option<u64>, Vec<f64>) = (None, Vec::new());
    for _ in 0..decisions {
        let st = *a.get_car_state(0);
        let on_ground = st.is_on_ground();
        let nose = st.phys.rot_mat.x_axis.z.clamp(-1.0, 1.0).asin().to_degrees();
        let nose_next = nose + (nose - prev_nose);
        prev_nose = nose;
        let steer_pitch = |target: f32| {
            let e = target - nose_next;
            if e > 4.0 { 1.0 } else if e < -4.0 { -1.0 } else { 0.0 }
        };
        let act = match script {
            None => throttle,
            Some(p) => {
                if phase == 3 && on_ground {
                    phase = 0;
                    k = 0;
                }
                match phase {
                    0 if on_ground => {
                        if k >= p.ground { phase = 1; k = 1; jump } else { k += 1; throttle }
                    }
                    0 => tilt(0.0),
                    1 if k < p.hold => { k += 1; jump }
                    1 | 2 => {
                        if phase == 1 { phase = 2; k = 0; }
                        let fire = match p.react {
                            Some(r) => time_to_land_ticks(&st) <= r,
                            None => k >= p.wait,
                        };
                        if fire && !st.has_flipped { phase = 3; dodge } else { k += 1; tilt(steer_pitch(p.tilt)) }
                    }
                    _ => tilt(0.0),
                }
            }
        };
        if std::env::var("CHAIN_TRACE").is_ok() && a.tick_count() < 400 {
            let c = table.controls(act);
            eprintln!("  t {:4} ph {phase} z {:6.1} vz {:7.1} hs {:6.0} pitch {:5.2} gnd {} wheels {} jumped {} flipped {} flipping {} | jump {} pitch {}",
                a.tick_count(), st.phys.pos.z, st.phys.vel.z, st.phys.vel.truncate().length(),
                (-st.phys.rot_mat.x_axis.z).asin().to_degrees(), on_ground, st.num_wheels_in_contact(), st.has_jumped,
                st.has_flipped, st.is_flipping, c.jump, c.pitch);
        }
        a.set_car_controls(0, table.controls(act));
        let released = dash_macro::release(&mut a);
        let mut tick = |a: &mut Arena| {
            a.step_tick();
            if let Some(r) = rec.as_deref_mut() { r.push(view(a)); }
        };
        if released.is_empty() {
            for _ in 0..ts { tick(&mut a); }
        } else {
            tick(&mut a);
            dash_macro::restore(&mut a, &released);
            for _ in 1..ts { tick(&mut a); }
        }
        // shortcut: endless straight line by moving the car back 6000 uu while grounded (state set keeps
        // velocity, rotation and contact flags; RocketGPU re-seeds its wheel contact cache, a small perturbation)
        if a.get_car_state(0).phys.pos.y > 3000.0 && a.get_car_state(0).is_on_ground() {
            a.edit_car_state_full(0, |s| s.phys.pos.y -= 6000.0);
        }
        let v = view(&a);
        if let Some(Some(l)) = dash.step(&v).first() {
            if let Some(t) = last_land { gaps.push((a.tick_count() - t) as f64 / 120.0); }
            last_land = Some(a.tick_count());
            out.landings += 1;
            out.chain_landings += u32::from(l.chain > 0);
            out.max_chain = out.max_chain.max(l.chain);
        }
        let hs = f64::from(a.get_car_state(0).phys.vel.truncate().length());
        speed_sum += hs;
        out.end_speed = hs;
    }
    out.mean_speed = speed_sum / f64::from(decisions);
    out.mean_interval_s = if gaps.is_empty() { f64::NAN } else { gaps.iter().sum::<f64>() / gaps.len() as f64 };
    out.min_interval_s = gaps.iter().copied().fold(f64::NAN, f64::min);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_feasibility_grid() {
        if std::env::var("CHAIN_FEAS").is_err() { return; }
        if let Ok(s) = std::env::var("CHAIN_TRACE") {
            // e.g. CHAIN_TRACE=8,1,1,0,8,0 = ts, hold, tilt, wait, react ticks (0 = timed), ground
            let v: Vec<f32> = s.split(',').map(|x| x.parse().expect("CHAIN_TRACE")).collect();
            let sc = Script { hold: v[1] as u32, tilt: v[2], wait: v[3] as u32, react: (v[4] > 0.0).then_some(v[4]), ground: v[5] as u32 };
            eprintln!("{:?}", run(v[0] as u32, Some(sc)));
            return;
        }
        let per_min = 60.0 / SECONDS;
        for ts in [8u32, 6, 4, 2] {
            let plain = run(ts, None);
            let mut best: Vec<(Script, Result)> = Vec::new();
            for hold in 1..=2 {
                for tilt in [0.0f32, 10.0, 20.0, 35.0] {
                    for ground in 0..=1 {
                        let mut s: Vec<Script> = (0..=6).map(|wait| Script { hold, tilt, wait, react: None, ground }).collect();
                        for r in [2.0f32, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0] {
                            s.push(Script { hold, tilt, wait: 0, react: Some(r), ground });
                        }
                        for sc in s {
                            best.push((sc, run(ts, Some(sc))));
                        }
                    }
                }
            }
            best.sort_by(|x, y| (y.1.chain_landings, (y.1.mean_speed * 10.0) as i64).cmp(&(x.1.chain_landings, (x.1.mean_speed * 10.0) as i64)));
            let fastest = best.iter().max_by(|x, y| x.1.mean_speed.total_cmp(&y.1.mean_speed)).unwrap();
            eprintln!("ts {ts}: plain throttle mean {:.0} end {:.0} uu/s", plain.mean_speed, plain.end_speed);
            for (sc, r) in best.iter().take(4) {
                eprintln!("  most chains: {sc:?} -> wavedashes/min {:.1} chain landings/min {:.1} max chain {} mean {:.0} end {:.0} uu/s, land-to-land mean {:.2} s min {:.2} s",
                    f64::from(r.landings) * per_min, f64::from(r.chain_landings) * per_min, r.max_chain, r.mean_speed, r.end_speed, r.mean_interval_s, r.min_interval_s);
            }
            let (sc, r) = fastest;
            eprintln!("  fastest: {sc:?} -> wavedashes/min {:.1} chain landings/min {:.1} max chain {} mean {:.0} end {:.0} uu/s, land-to-land mean {:.2} s min {:.2} s",
                f64::from(r.landings) * per_min, f64::from(r.chain_landings) * per_min, r.max_chain, r.mean_speed, r.end_speed, r.mean_interval_s, r.min_interval_s);
        }
    }
}
