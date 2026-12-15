//! indococo 1v1 bot on the indococo-ppo framework.
//!
//! * [`obs`] / [`action`]: the exact input and action space of `1v1.pt`.
//! * [`state`]: a Python-shaped per-step view used by every reward.
//! * [`rewards`]: the E8B2 reward set, one module per Python class.
//! * [`env`]: the training environment.
//! * [`setters`]: configurable state setters and their weighted mix.
//! * [`events`]: behavior counters (flip resets, bumps, demos) for the metrics.
//! * [`resets`]: flip reset detection (per tick in training) shared by events and rewards.

pub mod action;
pub mod consts;
pub mod critic_extras;
pub mod curriculum;
pub mod env;
pub mod events;
pub mod h2h_counters;
#[cfg(feature = "train")]
pub mod dodge_split;
pub mod expert;
#[cfg(feature = "train")]
pub mod galactus;
pub mod galactus_drill;
pub mod demo_drill;
pub mod chain_seed;
#[cfg(feature = "torch")]
mod league_stream;
#[cfg(feature = "train")]
pub mod megabyte;
#[cfg(feature = "torch")]
pub mod nectofam;
#[cfg(feature = "train")]
pub mod ripple;
pub mod math;
pub mod kwi48;
pub mod obs;
pub mod pfsp;
pub mod resets;
pub mod rewards;
pub mod setters;
pub mod speed;
pub mod state;
pub mod team;
// V2e and sim_parity need the trainer `rlgymppo` crate and RocketGPU FFI.
// The RLBot pack builds with stock RocketSim (`v2/build_rlbot.sh`), so they
// stay trainer-only. The stub keeps `crate::v2e::*` compiling in the pack
// with every toggle off (obs stays 270).
#[cfg(feature = "train")]
pub mod v2e;
#[cfg(not(feature = "train"))]
#[path = "v2e_rlbot_stub.rs"]
pub mod v2e;
pub mod team_setters;
#[cfg(feature = "train")]
pub mod sim_parity;
#[cfg(all(test, feature = "train"))]
mod chain_feasibility;
#[cfg(all(test, feature = "train"))]
mod chain_truth;
#[cfg(feature = "train")]
pub mod chain_stage0;
// chain_search also builds for the RLBot pack (stock RocketSim): the deploy entry + chain search (deploy_search).
#[cfg(any(feature = "train", feature = "rlbot"))]
pub mod chain_search;
#[cfg(feature = "rlbot")]
pub mod deploy_search;
pub mod planner;
// V2i: search distillation (teacher capture, ring, action mapping, aux-loss cap); README "V2i distillation pipeline".
#[cfg(feature = "train")]
pub mod distill;
// V2k-e rev 8: Titan re-press imitation term (target-set CE after dash landings); README "rev 8 re-press".
#[cfg(feature = "train")]
pub mod repress;

/// Collection-thread CUDA stream used when `async_collect` is on.
/// Registered with `rlgymppo::set_collect_stream_hook`.
#[cfg(feature = "torch")]
pub fn install_league_collect_stream() {
    league_stream::install_collect_stream();
}

/// High-priority collection stream for `async_collect` + `collect_stream_priority`.
#[cfg(feature = "torch")]
pub fn install_league_collect_stream_high() {
    league_stream::install_collect_stream_high();
}

/// Process-wide LibTorch TF32 flags, for the trainer start banner.
#[cfg(feature = "torch")]
pub fn tf32_cublas() -> i32 {
    league_stream::tf32_cublas()
}

#[cfg(feature = "torch")]
pub fn tf32_cudnn() -> i32 {
    league_stream::tf32_cudnn()
}

/// Hidden layers of the policy and critic (`1v1.pt` DiscreteFF).
pub const LAYERS: [usize; 4] = [2048, 2048, 1024, 1024];
mod ripple_tests;
mod ripple_multitest;
