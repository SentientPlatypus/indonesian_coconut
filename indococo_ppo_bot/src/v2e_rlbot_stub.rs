//! V2e for the RLBot pack (no `train` feature).
//!
//! The trainer module (`v2e.rs`) needs RocketGPU FFI. The pack builds against stock RocketSim
//! (`v2/build_rlbot.sh`), so this module serves the same `crate::v2e` names from the RLBot shadow sim instead:
//! `v2e_obs()` turns on when the drop-in weights are 348-wide (set by `rlbot.rs` before the obs builder is fixed) or
//! when `INDOCOCO_V2E_OBS=1`. The per-car suspension / contact normal come from the side channel that the RLBot agent
//! fills every tick (`rlgymppo_rlbot::v2e_rlbot`), in arena car order. No dropout / noise in the pack.

use std::sync::atomic::{AtomicU8, Ordering};

#[cfg(feature = "rlbot")]
use rlgymppo_rlbot::v2e_rlbot::{self, V2eRlbotCar};

/// Same layout as `rlgymppo_rlbot::v2e_rlbot::V2eRlbotCar` (v3 wheel order).
#[cfg(not(feature = "rlbot"))]
#[derive(Clone, Copy, Debug, Default)]
pub struct V2eRlbotCar {
    pub susp_comp_uu: [f32; 4],
    pub contact_normal: [f32; 3],
}

pub const V2E_CAR_SLOTS: usize = 6;
pub const V2E_CAR_COLS: usize = 13;
pub const V2E_LEN: usize = V2E_CAR_SLOTS * V2E_CAR_COLS;
pub const SUSP_SCALE_UU: f32 = 20.0;
pub const TIMER_CLAMP_S: f32 = 1.25;
pub const V2E_MASK: f32 = -1.0;

/// 0 = unset (env decides), 1 = on, 2 = off.
static OBS: AtomicU8 = AtomicU8::new(0);

/// Called once by the RLBot binary after it reads the chosen actor's input width.
pub fn set_v2e_obs(on: bool) {
    OBS.store(if on { 1 } else { 2 }, Ordering::SeqCst);
}

#[must_use]
pub fn v2e_obs() -> bool {
    match OBS.load(Ordering::SeqCst) {
        1 => true,
        2 => false,
        _ => std::env::var("INDOCOCO_V2E_OBS").is_ok_and(|v| v == "1"),
    }
}

#[must_use]
pub fn v2e_chain() -> bool {
    false
}

#[must_use]
pub fn obs_drop_p() -> f32 {
    0.0
}

#[must_use]
pub fn obs_noise_std() -> f32 {
    0.0
}

#[must_use]
pub fn obs_aug() -> bool {
    false
}

#[must_use]
pub fn chain_reg_params() -> (f64, f64) {
    (0.0, 0.0)
}

pub fn set_chain_reg_params(_target: f64, _hard: f64) {}

/// Per-car V2e data of one decision (arena car order).
#[derive(Clone, Debug, Default)]
pub struct V2eStep {
    pub cars: Vec<V2eRlbotCar>,
}

impl V2eStep {
    #[must_use]
    pub fn from_arena<T>(_arena: &T) -> Self {
        Self::default()
    }

    #[must_use]
    pub fn ticks(&self, _c: usize) -> Vec<StubSnap> {
        Vec::new()
    }

    #[must_use]
    pub fn armed_press(&self, _c: usize) -> bool {
        false
    }

    #[must_use]
    pub fn armed_press_failed(&self, _c: usize) -> bool {
        false
    }
}

/// Field names match the trainer trace so `samples_from_trace` still compiles.
#[derive(Clone, Copy, Debug, Default)]
pub struct StubSnap {
    pub reported_has_flipped: u8,
    pub flip_time: f32,
    pub wheel_contact: u8,
    pub wheel_floor: u8,
    pub hspeed: f32,
    pub forward_speed: f32,
    pub boost: f32,
    pub demoed: u8,
    /// V2j guard inputs (the deploy path leaves the guards off, so 0 is never read).
    pub pos_z: f32,
    pub up_z: f32,
    /// V2k reward inputs (rocketgpu-v2k-roll.patch on the trainer side); the deploy path never reads them.
    pub right_z: f32,
    pub roll_rate: f32,
    pub yaw_slip_deg: f32,
    pub is_jumping: u8,
}

/// The shadow-sim wheel data stored by the RLBot agent (arena car order).
#[cfg(feature = "rlbot")]
#[must_use]
pub fn shadow_step() -> V2eStep {
    V2eStep { cars: v2e_rlbot::wheels() }
}

#[cfg(not(feature = "rlbot"))]
#[must_use]
pub fn shadow_step() -> V2eStep {
    V2eStep::default()
}

#[must_use]
pub fn col_name(k: usize) -> &'static str {
    const N: [&str; V2E_CAR_COLS] = [
        "wheel0_contact",
        "wheel1_contact",
        "wheel2_contact",
        "wheel3_contact",
        "wheel0_susp",
        "wheel1_susp",
        "wheel2_susp",
        "wheel3_susp",
        "contact_normal_x",
        "contact_normal_y",
        "contact_normal_z",
        "flip_time",
        "auto_flip_timer",
    ];
    N[k]
}

fn timer(t: f32) -> f32 {
    if t.is_finite() { t.clamp(0.0, TIMER_CLAMP_S) } else { 0.0 }
}

/// Same scaling as the trainer's `v2e::car_cols`.
#[must_use]
pub fn car_cols(c: Option<(&V2eRlbotCar, [bool; 4], f32, f32)>) -> [f32; V2E_CAR_COLS] {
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

/// Alias used by the obs builder for an empty slot's side data.
pub type ShadowCar = V2eRlbotCar;
