//! Stub of [`crate::v2e`] for the RLBot pack (no `train` feature).
//!
//! The real module (`v2e.rs`) needs RocketGPU FFI and the trainer `rlgymppo`
//! crate, which `v2/build_rlbot.sh` cannot link (it retargets `rocketsim` to
//! stock 0.3.3 for `rlbot-rocketsim`). This stub keeps `crate::v2e` names
//! compiling in the pack, with every V2e toggle off, so obs width stays 270.
//! It does not implement shadow-sim or V2e obs.

/// Per-car V2e data of one decision; empty in the pack stub.
#[derive(Clone, Debug, Default)]
pub struct V2eStep {
    pub cars: Vec<()>,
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
}

pub const V2E_CAR_SLOTS: usize = 6;
pub const V2E_CAR_COLS: usize = 13;
pub const V2E_LEN: usize = V2E_CAR_SLOTS * V2E_CAR_COLS;
pub const V2E_MASK: f32 = -1.0;

#[must_use]
pub fn v2e_obs() -> bool {
    false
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
