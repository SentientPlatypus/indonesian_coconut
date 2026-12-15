//! The E8B2 1v1 reward set, one module per Python reward class.
//!
//! Every reward implements [`StepReward`] over a [`StateView`] and returns one
//! value per car, in car order. [`RewardConfig::build`] assembles them in the
//! order of `v4_env._reward_fn` with their weights and zero-sum wrappers into
//! a [`CombinedReward`], which is what the environment uses.
//!
//! `flip_reset_gated`, `air_touch_height`, `air_dribble_bump`, `flip_reset_use`, `reset_align` and `shadow_box` are
//! experiment terms (not in Python); they are only built when their weight
//! is non-zero, so the E8B2 term list and the parity tests are unchanged.
//!
//! Rewards are computed in `f64` (like NumPy) and summed in `f64`; only the
//! final per-car total is narrowed to `f32` for the learner.

pub mod aerial_boost_toward_ball;
pub mod aerial_distance;
pub mod aerial_front_bump_setup;
pub mod air_dribble;
pub mod air_dribble_bump;
pub mod air_dribble_carry;
pub mod air_dribble_sequence;
pub mod air_touch_height;
pub mod ang_vel;
pub mod ball_travel;
pub mod chain_dash;
pub mod boost_change;
pub mod boost_keep;
pub mod boost_waste;
pub mod clear_path_finish;
pub mod contact_quality;
pub mod contest_high_ball;
pub mod demo;
pub mod energy;
pub mod face_ball;
pub mod flick;
pub mod flip_reset;
pub mod flip_reset_gated;
pub mod flip_reset_use;
pub mod goal;
pub mod goal_dist;
pub mod goal_prob;
pub mod in_air;
pub mod mech;
pub mod musty;
pub mod no_boost_overextend;
pub mod one_v_one_recover;
pub mod opponent_possession_space;
pub mod possession;
pub mod possession_range_carry;
pub mod playmaking_demo;
pub mod pressure_flick;
pub mod reset_align;
pub mod safe_boost_collect;
pub mod shadow_box;
pub mod speed_toward_ball;
pub mod team_rewards;
pub mod tm8;
pub mod tm11;
pub mod touch;
pub mod velocity_ball_to_goal;
pub mod wall_pop_setup;
pub mod zero_sum;

pub mod combined;
mod config;

pub use combined::{CombinedReward, Term};
pub use config::{RewardConfig, RewardWeights};

use crate::state::StateView;

/// One reward term, evaluated once per environment step.
pub trait StepReward: Send {
    /// Called with the first state of an episode.
    fn reset(&mut self, initial: &StateView);
    /// Unweighted reward for each car, in `state.cars` order.
    fn get_rewards(&mut self, state: &StateView) -> Vec<f64>;
    /// V2 logging: the schedule multiplier this wrapper applies now (`TermRamp`), 1.0 for everything else.
    fn ramp_scale(&self) -> f64 {
        1.0
    }
    /// V2e: the per-tick trace of the step about to be rewarded (`None` = not available / toggle off).
    fn set_v2e(&mut self, _v2e: Option<&crate::v2e::V2eStep>) {}
    /// V2k-e rev 4: a `chain_link_drill` episode starts; `cars` spawned as already-landed chain entries (only `chain_dash` acts;
    /// wrappers forward it like [`Self::set_v2e`]).
    fn arm_chain_seed(&mut self, _cars: &[usize], _initial: &StateView) {}
    /// V2k-e rev 8: this episode is a drill-slice episode (`crate::demo_drill::is_drill_setter`: link or demo drill), so
    /// `chain_dash` neither feeds nor is scaled by the share limiter / V2e regulator. Called after `reset`; wrappers forward it.
    fn set_drill_free(&mut self, _on: bool) {}
    /// V2h logging of the last step: `(key, value, counts)`. A `pay *` value is a summed |weighted-before-term-weight|
    /// pay (reported as the share of the step's |reward|); anything else is a rate averaged over the steps where
    /// `counts` is true. Empty = nothing to report.
    fn extra_metrics(&self) -> Vec<(&'static str, f64, bool)> {
        Vec::new()
    }
}
