//! V2e (staged, off by default): new obs columns (per-wheel contact, per-wheel suspension compression, contact
//! normal, flip_time, auto_flip_timer) and the per-tick chain-dash trace. Both read RocketGPU's wheel runtime through
//! `Arena::v2e_cars()` (v2/patches/rocketgpu-v2e.patch), which only downloads it when `INDOCOCO_V2E_OBS=1` or
//! `INDOCOCO_V2E_CHAIN=1`.
//!
//! Obs layout (appended after the 270 prediction columns, so a V2d net widened with zero rows is unchanged):
//! 6 car slots x [`V2E_CAR_COLS`] = [`V2E_LEN`] columns, slot order = own car, 2 ally slots, 3 opponent slots, the
//! same order (and per-episode shuffle) as the team-ext slots.
//!
//! | col | value                                   | scale                                   |
//! |-----|-----------------------------------------|-----------------------------------------|
//! | 0-3 | per-wheel contact bit (v3 wheel order)  | 0/1                                     |
//! | 4-7 | per-wheel suspension compression (uu)   | / [`SUSP_SCALE_UU`] (20 uu), clamp 0..1.5 |
//! | 8-10| world contact normal (x, y, z)          | unit vector, 0 when nothing touches     |
//! | 11  | flip_time (s)                           | as `air_time_since_jump`: min(t, 1.25)  |
//! | 12  | auto_flip_timer (s, <= 0.4)             | as `air_time_since_jump`: min(t, 1.25)  |

use std::sync::OnceLock;

use rlgymppo::rlgym::rocketsim::Arena;
use rlgymppo::rlgym::rocketsim::ffi::{RgV2eCar, RgV2eSnap};

pub const V2E_CAR_SLOTS: usize = 6;
pub const V2E_CAR_COLS: usize = 13;
pub const V2E_LEN: usize = V2E_CAR_SLOTS * V2E_CAR_COLS;
/// Suspension compression scale: octane rest length ~26.75 uu, max travel 14.5 uu; 20 uu keeps settled values ~0.1-0.3.
pub const SUSP_SCALE_UU: f32 = 20.0;
/// Timer clamp, same as the existing `air_time_since_jump` column.
pub const TIMER_CLAMP_S: f32 = 1.25;
/// Mask value written into every new column on dropped steps (and the RLBot-side fallback when shadow drift is high).
/// Outside the valid range of every new column (bits 0/1, compression 0..1.5, normal -1..1, timers 0..1.25).
pub const V2E_MASK: f32 = -1.0;

fn env_on(k: &str) -> bool {
    std::env::var(k).is_ok_and(|v| v == "1")
}

/// `INDOCOCO_V2E_OBS=1`: append the V2e obs columns (obs width 270 -> 348).
#[must_use]
pub fn v2e_obs() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    *C.get_or_init(|| env_on("INDOCOCO_V2E_OBS"))
}

/// `INDOCOCO_V2E_CHAIN=1`: tick-by-tick floor-only chain links, supersonic headroom cap, pay scale, regulator.
#[must_use]
pub fn v2e_chain() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    *C.get_or_init(|| env_on("INDOCOCO_V2E_CHAIN"))
}

fn env_f32(k: &str, default: f32) -> f32 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// `INDOCOCO_V2E_OBS_DROP` (default 0.05): fraction of obs rows whose new columns are replaced by [`V2E_MASK`].
#[must_use]
pub fn obs_drop_p() -> f32 {
    static C: OnceLock<f32> = OnceLock::new();
    *C.get_or_init(|| env_f32("INDOCOCO_V2E_OBS_DROP", 0.05).clamp(0.0, 1.0))
}

/// `INDOCOCO_V2E_OBS_NOISE` (default 0.05): std of Gaussian noise added to the new columns on non-dropped rows.
#[must_use]
pub fn obs_noise_std() -> f32 {
    static C: OnceLock<f32> = OnceLock::new();
    *C.get_or_init(|| env_f32("INDOCOCO_V2E_OBS_NOISE", 0.05).max(0.0))
}

/// Regulator target / hard stop: `[chain_dash] v2e_reg_target` / `v2e_reg_hard` from the reward config, overridable
/// by `INDOCOCO_V2E_REG_TARGET` / `INDOCOCO_V2E_REG_HARD`.
#[must_use]
pub fn chain_reg_params() -> (f64, f64) {
    let (t, h) = REG.get().copied().unwrap_or((0.015, 0.03));
    (
        std::env::var("INDOCOCO_V2E_REG_TARGET").ok().and_then(|v| v.parse().ok()).unwrap_or(t),
        std::env::var("INDOCOCO_V2E_REG_HARD").ok().and_then(|v| v.parse().ok()).unwrap_or(h),
    )
}

static REG: OnceLock<(f64, f64)> = OnceLock::new();

pub fn set_chain_reg_params(target: f64, hard: f64) {
    let _ = REG.set((target, hard));
}

/// `INDOCOCO_V2E_OBS_AUG=0` turns dropout/noise off (h2h evals); default on when the obs toggle is on.
#[must_use]
pub fn obs_aug() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    *C.get_or_init(|| std::env::var("INDOCOCO_V2E_OBS_AUG").map_or(true, |v| v != "0"))
}

/// Per-car V2e data of one decision, car order = state car order.
#[derive(Clone, Debug, Default)]
pub struct V2eStep {
    pub cars: Vec<RgV2eCar>,
}

impl V2eStep {
    #[must_use]
    pub fn from_arena(arena: &Arena) -> Self {
        Self { cars: arena.v2e_cars() }
    }

    /// V2f: car `c`'s windowed link trigger saw a jump + direction press while armed during the last decision (8 ticks).
    #[must_use]
    pub fn armed_press(&self, c: usize) -> bool {
        self.cars.get(c).is_some_and(|car| car.v2f_armed_press_seq != 0 && car.seq.wrapping_sub(car.v2f_armed_press_seq) < 8)
    }

    /// V2f2: car `c` made an armed jump + direction press during the last decision and none of its armed press ticks
    /// got an applied jump rising edge (no jump, dodge or link reached the physics: the raw press failed too, e.g. a
    /// press held from before the window). The chain reward's no-dodge cost is charged only then.
    #[must_use]
    pub fn armed_press_failed(&self, c: usize) -> bool {
        self.armed_press(c)
            && self.cars.get(c).is_some_and(|car| car.v2f_armed_edge_seq == 0 || car.seq.wrapping_sub(car.v2f_armed_edge_seq) >= 8)
    }

    /// The ticks of the last decision for car `c`, oldest first (at most 8 and at most `TICK_SKIP`: below ts8 the 8-slot
    /// ring still holds ticks of the previous decision, and replaying them double-counted dodges / landings / links).
    #[must_use]
    pub fn ticks(&self, c: usize) -> Vec<RgV2eSnap> {
        let Some(car) = self.cars.get(c) else { return Vec::new() };
        let n = (car.seq as usize).min(8).min(usize::from(crate::consts::TICK_SKIP));
        (0..n).map(|k| car.ring[(car.seq as usize - n + k) % 8]).collect()
    }
}

/// Name of new obs column `k` (0..13) within a car slot.
#[must_use]
pub fn col_name(k: usize) -> &'static str {
    const N: [&str; V2E_CAR_COLS] = [
        "wheel0_contact", "wheel1_contact", "wheel2_contact", "wheel3_contact",
        "wheel0_susp", "wheel1_susp", "wheel2_susp", "wheel3_susp",
        "contact_normal_x", "contact_normal_y", "contact_normal_z", "flip_time", "auto_flip_timer",
    ];
    N[k]
}

fn timer(t: f32) -> f32 {
    if t.is_finite() { t.clamp(0.0, TIMER_CLAMP_S) } else { 0.0 }
}

/// The 13 V2e columns of one car slot (`None` = empty slot -> zeros).
pub fn car_cols(c: Option<(&RgV2eCar, [bool; 4], f32, f32)>) -> [f32; V2E_CAR_COLS] {
    let mut o = [0.0f32; V2E_CAR_COLS];
    let Some((v, wheels, flip_time, auto_flip_timer)) = c else { return o };
    for w in 0..4 {
        o[w] = f32::from(wheels[w]);
        o[4 + w] = (v.susp_comp_uu[w] / SUSP_SCALE_UU).clamp(0.0, 1.5);
    }
    o[8..11].copy_from_slice(&v.contact_normal);
    o[11] = timer(flip_time);
    o[12] = timer(auto_flip_timer);
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn car_cols_scales_and_empty_slot() {
        let mut v = RgV2eCar::default();
        v.susp_comp_uu = [0.0, 5.0, 20.0, 40.0];
        v.contact_normal = [0.0, 0.0, 1.0];
        let o = car_cols(Some((&v, [true, false, true, false], 2.0, 0.3)));
        assert_eq!(&o[0..4], &[1.0, 0.0, 1.0, 0.0]);
        assert_eq!(&o[4..8], &[0.0, 0.25, 1.0, 1.5]);
        assert_eq!(&o[8..11], &[0.0, 0.0, 1.0]);
        assert_eq!(o[11], 1.25);
        assert_eq!(o[12], 0.3);
        assert_eq!(car_cols(None), [0.0; V2E_CAR_COLS]);
    }

    #[test]
    fn ring_is_ordered_oldest_first() {
        let mut c = RgV2eCar::default();
        c.seq = 11; // wrote slots 3..10 -> ring slots 3,4,5,6,7,0,1,2
        for k in 0..8u32 {
            c.ring[((11 - 8 + k) % 8) as usize].hspeed = k as f32;
        }
        let t = V2eStep { cars: vec![c] }.ticks(0);
        let hs: Vec<f32> = t.iter().map(|s| s.hspeed).collect();
        // only this decision's ticks: the last min(8, TICK_SKIP) (V2j: ts6 / ts4 must not replay the previous decision)
        let n = 8u32.min(u32::from(crate::consts::TICK_SKIP));
        assert_eq!(hs, (8 - n..8).map(|k| k as f32).collect::<Vec<_>>());
    }

    #[test]
    fn armed_press_failed_needs_no_edge_in_the_step() {
        let mut c = RgV2eCar { seq: 100, v2f_armed_press_seq: 97, ..RgV2eCar::default() };
        assert!(V2eStep { cars: vec![c] }.armed_press_failed(0), "armed press, no edge at all");
        c.v2f_armed_edge_seq = 95;
        assert!(!V2eStep { cars: vec![c] }.armed_press_failed(0), "edge in this step (seq 93..100): no cost");
        c.v2f_armed_edge_seq = 90;
        assert!(V2eStep { cars: vec![c] }.armed_press_failed(0), "edge in an older step does not");
        c.v2f_armed_edge_seq = 99;
        assert!(!V2eStep { cars: vec![c] }.armed_press_failed(0), "the press jumped / dodged: no cost");
        c.v2f_armed_press_seq = 80;
        assert!(!V2eStep { cars: vec![c] }.armed_press_failed(0), "no armed press this step");
    }
}

#[cfg(test)]
mod suspension_tests {
    use super::*;
    use rlgymppo::rlgym::rocketsim::{init_from_default, CarBodyConfig, GameMode, Team, Vec3A};

    /// V2e suspension patch (rocketgpu-v2e.patch): airborne = 0 compression on every wheel, landing compresses the
    /// suspension, settled at kickoff is a small compression below max travel (14.5 uu).
    /// Run: `INDOCOCO_V2E_OBS=1 cargo test --features torch --lib v2e_suspension -- --nocapture`
    #[test]
    fn v2e_suspension_airborne_landing_kickoff() {
        if !(v2e_obs() || v2e_chain()) {
            eprintln!("skipped: set INDOCOCO_V2E_OBS=1");
            return;
        }
        init_from_default(true).expect("meshes");
        let mut a = Arena::new(GameMode::Soccar);
        a.add_car(Team::Blue, CarBodyConfig::OCTANE);
        a.reset_to_random_kickoff(Some(7));
        for _ in 0..240 {
            a.step_tick();
        }
        let settled = a.v2e_cars()[0].susp_comp_uu;
        let wheels = a.get_car_state(0).wheels_with_contact().map(|w| w.is_some());
        eprintln!("kickoff settled susp {settled:?} wheels {wheels:?}");

        let mut s = *a.get_car_state(0);
        s.phys.pos = Vec3A::new(0.0, 0.0, 900.0);
        s.phys.vel = Vec3A::ZERO;
        s.phys.ang_vel = Vec3A::ZERO;
        a.set_car_state(0, s.core());
        for _ in 0..10 {
            a.step_tick();
        }
        let air = a.v2e_cars()[0].susp_comp_uu;
        eprintln!("airborne susp {air:?}");

        let mut max_land = 0.0f32;
        let mut land = [0.0f32; 4];
        for _ in 0..400 {
            a.step_tick();
            let c = a.v2e_cars()[0].susp_comp_uu;
            let m = c.iter().copied().fold(0.0f32, f32::max);
            if m > max_land {
                max_land = m;
                land = c;
            }
            if a.get_car_state(0).is_on_ground() && max_land > 0.0 {
                break;
            }
        }
        eprintln!("landing max susp {land:?}");
        assert!(air.iter().all(|&c| c == 0.0), "airborne compression must be 0: {air:?}");
        assert!(settled.iter().all(|&c| c > 0.0 && c < 14.5), "settled: {settled:?}");
        assert!(max_land > settled.iter().copied().fold(0.0f32, f32::max), "landing {max_land} should exceed settled {settled:?}");
        assert!(max_land <= 14.5 + 1e-3, "landing {max_land} above max travel");
    }
}
