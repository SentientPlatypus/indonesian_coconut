//! TM14b `ChainDash`: pays a wavedash landing (a dodge that lands within
//! `max_dodge_to_land_s`) by the horizontal speed it gained, with a bonus for
//! chaining landings (Titan's boostless speed, EXPERIMENTS.md "TM14b").
//!
//! * **Dodge**: `has_flipped` turns on, or `flip_time` drops while `has_flipped` was off (RocketSim zeroes
//!   it on a dodge and clears `has_flipped` on landing, so a dodge that lands
//!   inside one 8-tick step only shows as the drop; the drop at the end of the 0.65 s flip torque, with
//!   `has_flipped` still on, is not a dodge). The horizontal speed of
//!   the step before is the dodge's start speed.
//! * **Landing**: not on the ground last step, on a world surface now (not the
//!   ball), with a dodge pending. Pays
//!   `min(1, max(0, |v_xy| - start) / CAR_MAX_SPEED) * min(cap, 1 + bonus * chain)`
//!   where `chain` counts landings each within `chain_window_s` of the last.
//! * **Gate**: forward speed or speed toward the ball must be positive, so a
//!   backward dash away from play pays 0.
//!
//! Individual (pays only the dashing car). [`ChainDashTracker`] also feeds the
//! `Events/Wavedashes per min` metrics, so it runs whatever the weight is.

use serde::{Deserialize, Serialize};

use super::StepReward;
use crate::consts::{CAR_MAX_SPEED, TICKS_PER_SECOND};
use crate::state::{CarView, StateView};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ChainDashParams {
    /// A landing later than this after the dodge is not a wavedash.
    pub max_dodge_to_land_s: f64,
    /// Landings closer than this extend the chain.
    pub chain_window_s: f64,
    /// Multiplier is `min(chain_cap, 1 + chain_bonus * chain)`.
    pub chain_bonus: f64,
    pub chain_cap: f64,
    /// V2d: a landing that gains less horizontal speed than this (uu/s) pays 0 and ends the chain. 0 = off.
    pub min_gain: f64,
    /// V2d: a chain link whose landing speed is more than this (uu/s) below the previous landing's restarts the chain
    /// (stops brake-and-redash farming). The default is large = off.
    pub monotone_tol: f64,
    /// V2d: a landing with boost (0-100) below this pays `low_boost_mult` times (boostless speed is the point of a
    /// chain). 0 = off.
    pub low_boost_below: f64,
    pub low_boost_mult: f64,
}

impl Default for ChainDashParams {
    fn default() -> Self {
        // shortcut: window values reasoned from a ts8 jump/release/dodge cycle
        // (~24 ticks + fall), not fit to replays; tune from Events/Chain length.
        Self {
            max_dodge_to_land_s: 0.5,
            chain_window_s: 0.5,
            chain_bonus: 0.5,
            chain_cap: 3.0,
            min_gain: 0.0,
            monotone_tol: 1e9,
            low_boost_below: 0.0,
            low_boost_mult: 1.0,
        }
    }
}

/// One wavedash landing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Landing {
    /// Clipped horizontal speed gain over `CAR_MAX_SPEED`, in `[0, 1]`.
    pub gain: f64,
    /// Earlier landings in this chain (0 = first dash).
    pub chain: u32,
    /// Forward speed or speed toward the ball is positive.
    pub toward_play: bool,
    /// Horizontal speed gained over the dodge's start speed (uu/s, unclipped).
    pub gain_uu: f64,
    /// Boost (0-100) at the landing.
    pub boost: f64,
}

#[derive(Clone, Debug, Default)]
struct CarDash {
    prev_hspeed: f64,
    prev_on_ground: bool,
    prev_has_flipped: bool,
    prev_flip_time: f64,
    /// (tick, start speed) of the dodge awaiting a landing.
    dodge: Option<(u64, f64)>,
    last_land: Option<u64>,
    /// Horizontal speed at the previous landing (V2d monotone gate).
    last_speed: f64,
    chain: u32,
}

fn hspeed(c: &CarView) -> f64 {
    c.vel.truncate().length()
}

/// V2c: dodge-to-landing window of the *metric* detector (`ChainDashTracker::default()`: training
/// `Events/Wavedashes per min`, h2h `wavedashes_per_car_min_*`). subtr-actor's wavedashes land 0.07-0.23 s after the
/// dodge; 0.5 s also counted flips that merely landed (EXPERIMENTS.md "V2c", step 2). The reward keeps its configured
/// `[chain_dash] max_dodge_to_land_s` (default 0.5, so older configs are unchanged; v2c.toml sets 0.25).
pub const WAVEDASH_MAX_DODGE_TO_LAND_S: f64 = 0.25;

/// Per-car wavedash / chain detector.
#[derive(Clone, Debug)]
pub struct ChainDashTracker {
    params: ChainDashParams,
    cars: Vec<CarDash>,
}

impl Default for ChainDashTracker {
    fn default() -> Self {
        Self::new(ChainDashParams { max_dodge_to_land_s: WAVEDASH_MAX_DODGE_TO_LAND_S, ..ChainDashParams::default() })
    }
}

impl ChainDashTracker {
    #[must_use]
    pub fn new(params: ChainDashParams) -> Self {
        Self { params, cars: Vec::new() }
    }

    pub fn reset(&mut self, initial: &StateView) {
        self.cars = initial
            .cars
            .iter()
            .map(|c| CarDash {
                prev_hspeed: hspeed(c),
                prev_on_ground: c.on_ground(),
                prev_has_flipped: c.has_flipped,
                prev_flip_time: c.flip_time,
                ..CarDash::default()
            })
            .collect();
    }

    /// Landings this step, in car order.
    pub fn step(&mut self, state: &StateView) -> Vec<Option<Landing>> {
        if self.cars.len() != state.cars.len() {
            self.reset(state);
            return vec![None; state.cars.len()];
        }
        let p = &self.params;
        let tick = state.tick_count;
        let max_age = (p.max_dodge_to_land_s * TICKS_PER_SECOND) as u64;
        let window = (p.chain_window_s * TICKS_PER_SECOND) as u64;
        state
            .cars
            .iter()
            .zip(self.cars.iter_mut())
            .map(|(c, d)| {
                let hs = hspeed(c);
                let mut out = None;
                if c.is_demoed() {
                    *d = CarDash::default();
                } else {
                    // The `flip_time` drop only counts when the car was not flipping last step: RocketSim also resets
                    // `flip_time` when the 0.65 s flip torque ends (has_flipped stays true), and that wrap is not a dodge
                    // (it paid and chained any flip that landed 0.65-0.9 s after its dodge).
                    let dodged = !d.prev_has_flipped && (c.has_flipped || c.flip_time + 1e-6 < d.prev_flip_time);
                    if dodged {
                        d.dodge = Some((tick, d.prev_hspeed));
                    }
                    if let Some((t0, start)) = d.dodge {
                        if tick.saturating_sub(t0) > max_age {
                            d.dodge = None;
                        } else if !d.prev_on_ground && c.on_world_surface() {
                            let gain_uu = (hs - start).max(0.0);
                            let linked = matches!(d.last_land, Some(t) if tick.saturating_sub(t) <= window);
                            // V2d gates (defaults = off): a link must not land slower than the last one, and a landing
                            // that gains < min_gain does not extend or restart a chain.
                            let monotone = hs + p.monotone_tol >= d.last_speed;
                            d.chain = if linked && monotone && gain_uu >= p.min_gain { d.chain + 1 } else { 0 };
                            d.last_land = if gain_uu >= p.min_gain { Some(tick) } else { None };
                            d.last_speed = hs;
                            d.dodge = None;
                            let to_ball = (state.ball.pos - c.pos).truncate().normalize_or_zero();
                            let toward_play = c.vel.dot(c.forward) > 0.0 || c.vel.truncate().dot(to_ball) > 0.0;
                            let gain = (gain_uu / CAR_MAX_SPEED).min(1.0);
                            out = Some(Landing { gain, chain: d.chain, toward_play, gain_uu, boost: c.boost });
                        }
                    }
                }
                d.prev_hspeed = hs;
                d.prev_on_ground = c.on_ground();
                d.prev_has_flipped = c.has_flipped;
                d.prev_flip_time = c.flip_time;
                out
            })
            .collect()
    }
}

/// The reward term over [`ChainDashTracker`].
pub struct ChainDash {
    tracker: ChainDashTracker,
}

impl ChainDash {
    #[must_use]
    pub fn new(params: ChainDashParams) -> Self {
        Self { tracker: ChainDashTracker::new(params) }
    }

    fn pay(&self, l: &Landing) -> f64 {
        let p = &self.tracker.params;
        if !l.toward_play || l.gain_uu < p.min_gain {
            return 0.0;
        }
        let low = if l.boost < p.low_boost_below { p.low_boost_mult } else { 1.0 };
        l.gain * (1.0 + p.chain_bonus * f64::from(l.chain)).min(p.chain_cap) * low
    }
}

impl StepReward for ChainDash {
    fn reset(&mut self, initial: &StateView) {
        self.tracker.reset(initial);
    }

    fn get_rewards(&mut self, state: &StateView) -> Vec<f64> {
        self.tracker.step(state).iter().map(|l| l.as_ref().map_or(0.0, |l| self.pay(l))).collect()
    }
}

#[cfg(test)]
mod tests {
    use glam::DVec3;

    use super::*;
    use crate::state::BallView;

    fn car(z: f64, speed: f64, ground: bool, flipped: bool, flip_time: f64) -> CarView {
        CarView {
            pos: DVec3::new(0.0, 0.0, z),
            vel: DVec3::new(0.0, speed, 0.0),
            forward: DVec3::Y,
            right: DVec3::X,
            up: DVec3::Z,
            wheels_with_contact: [ground; 4],
            has_flipped: flipped,
            flip_time,
            ..CarView::default()
        }
    }

    fn st(tick: u64, c: CarView) -> StateView {
        StateView {
            tick_count: tick,
            ball: BallView { pos: DVec3::new(0.0, 3000.0, 93.0), ..BallView::default() },
            cars: vec![c],
        }
    }

    /// One dash from `tick`: hop (airborne, 1000 uu/s), dodge, land at `land_speed`.
    fn dash(r: &mut ChainDash, tick: u64, land_speed: f64) -> f64 {
        r.get_rewards(&st(tick, car(40.0, 1000.0, false, false, 1.0)));
        r.get_rewards(&st(tick + 8, car(30.0, 1300.0, false, true, 0.02)));
        r.get_rewards(&st(tick + 16, car(17.0, land_speed, true, false, 0.1)))[0]
    }

    #[test]
    fn landing_with_gain_pays_without_gain_does_not_and_chains_multiply() {
        let mut r = ChainDash::new(ChainDashParams::default());
        r.reset(&st(0, car(17.0, 1000.0, true, false, 1.0)));
        let first = dash(&mut r, 100, 1460.0);
        assert!((first - 460.0 / CAR_MAX_SPEED).abs() < 1e-9, "first {first}");
        // Next dash 32 ticks later (< 0.5 s): chain 1 -> x1.5.
        let second = dash(&mut r, 124, 1460.0);
        assert!((second - 1.5 * 460.0 / CAR_MAX_SPEED).abs() < 1e-9, "second {second}");
        // No speed gain pays 0 (chain still counts).
        assert_eq!(dash(&mut r, 148, 900.0), 0.0);
        // Long gap resets the chain to x1.
        let late = dash(&mut r, 1000, 1460.0);
        assert!((late - 460.0 / CAR_MAX_SPEED).abs() < 1e-9, "late {late}");
        // A plain landing with no dodge pays nothing.
        r.get_rewards(&st(2000, car(200.0, 1000.0, false, false, 2.0)));
        assert_eq!(r.get_rewards(&st(2008, car(17.0, 1500.0, true, false, 2.1)))[0], 0.0);
        // Dodge + landing inside one step (flip_time drop only) still pays.
        r.get_rewards(&st(3000, car(40.0, 1000.0, false, false, 3.0)));
        let same = r.get_rewards(&st(3008, car(17.0, 1460.0, true, false, 0.03)))[0];
        assert!((same - 460.0 / CAR_MAX_SPEED).abs() < 1e-9, "same-step {same}");
        // Backward dash away from the ball pays 0.
        let mut b = ChainDash::new(ChainDashParams::default());
        b.reset(&st(0, car(17.0, 0.0, true, false, 1.0)));
        b.get_rewards(&st(8, car(40.0, 0.0, false, false, 1.0)));
        b.get_rewards(&st(16, car(30.0, -300.0, false, true, 0.02)));
        assert_eq!(b.get_rewards(&st(24, car(17.0, -500.0, true, false, 0.1)))[0], 0.0);
    }

    /// V2c: the metric detector (default tracker) drops a landing 0.3 s after the dodge; the reward default keeps it.
    #[test]
    fn metric_detector_window_is_quarter_second() {
        let run = |mut t: ChainDashTracker| {
            t.reset(&st(0, car(40.0, 1000.0, false, false, 1.0)));
            t.step(&st(8, car(40.0, 1000.0, false, true, 0.02)));
            t.step(&st(24, car(30.0, 1300.0, false, true, 0.2)));
            t.step(&st(44, car(17.0, 1400.0, true, false, 0.3)))[0].is_some() // 36 ticks = 0.3 s after the dodge
        };
        assert!(!run(ChainDashTracker::default()));
        assert!(run(ChainDashTracker::new(ChainDashParams::default())));
    }

    /// `flip_time` also wraps to ~0 when the 0.65 s flip torque ends (has_flipped stays on). A flip that lands 0.65-0.9 s
    /// after its dodge is not a wavedash and its wrap is not a dodge (found by `chain_truth`: 3% of ts8 landings in
    /// scripted dashes, and a fake chain link when it lands within 0.5 s of a real landing).
    #[test]
    fn flip_torque_wrap_is_not_a_dodge() {
        let run = || {
            let mut t = ChainDashTracker::default();
            t.reset(&st(0, car(300.0, 1000.0, false, true, 0.60)));
            t.step(&st(8, car(310.0, 1000.0, false, true, 0.66)));
            // wrap: flip_time 0.66 -> 0.01 with has_flipped still true; then the car lands within 0.25 s.
            let wrap = t.step(&st(16, car(300.0, 1000.0, false, true, 0.01)));
            assert!(wrap[0].is_none());
            let land = t.step(&st(24, car(17.0, 1400.0, true, false, 0.07)));
            land[0].is_some()
        };
        assert!(!run());
        // a real dodge whose landing shares its step with the dodge (flip_time drop, has_flipped off) still counts.
        let mut t = ChainDashTracker::default();
        t.reset(&st(0, car(40.0, 1000.0, false, false, 1.0)));
        assert!(t.step(&st(8, car(17.0, 1460.0, true, false, 0.03)))[0].is_some());
    }

    /// V2d: min_gain, monotone_tol and the low-boost multiplier (defaults leave the V2c behaviour; see the tests above).
    #[test]
    fn v2d_gates_and_low_boost_bonus() {
        let params = ChainDashParams { min_gain: 100.0, monotone_tol: 50.0, low_boost_below: 15.0, low_boost_mult: 2.0, chain_bonus: 1.0, chain_cap: 4.0, ..ChainDashParams::default() };
        let mut r = ChainDash::new(params);
        r.reset(&st(0, car(17.0, 1000.0, true, false, 1.0)));
        // boost 0 (CarView default): first dash +460 pays gain x 2 (low boost).
        let first = dash(&mut r, 100, 1460.0);
        assert!((first - 2.0 * 460.0 / CAR_MAX_SPEED).abs() < 1e-9, "first {first}");
        // chain link 1, faster landing: x(1 + 1.0) x 2.
        let second = dash(&mut r, 124, 1900.0);
        assert!((second - 2.0 * 2.0 * 900.0 / CAR_MAX_SPEED).abs() < 1e-9, "second {second}");
        // a link landing > tol slower than the last (brake and redash) restarts the chain: x1.
        let slow = dash(&mut r, 148, 1700.0);
        assert!((slow - 2.0 * 700.0 / CAR_MAX_SPEED).abs() < 1e-9, "slow {slow}");
    }

    #[test]
    fn v2d_min_gain_pays_zero_and_ends_chain() {
        let mut r = ChainDash::new(ChainDashParams { min_gain: 100.0, ..ChainDashParams::default() });
        r.reset(&st(0, car(17.0, 1000.0, true, false, 1.0)));
        assert!(dash(&mut r, 100, 1460.0) > 0.0);
        // +50 uu/s is below min_gain: pays 0 ...
        assert_eq!(dash(&mut r, 124, 1050.0), 0.0);
        // ... and the next dash (inside the window) starts a fresh chain at x1, not x1.5.
        let next = dash(&mut r, 140, 1460.0);
        assert!((next - 460.0 / CAR_MAX_SPEED).abs() < 1e-9, "next {next}");
    }
}
