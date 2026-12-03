//! V2d `BoostWaste`: a small penalty for boost burned while driving on the ground below `max_speed`, away from the ball
//! (Gene t457u: the bot accelerates with boost where a wavedash chain is boost-free). Pays
//! `-(boost units used this step) / 100` when the car is on the ground, its horizontal speed is under `max_speed`, the ball
//! is farther than `ball_exempt` (a challenge may boost), and no kickoff is pending. Airborne, supersonic-range and
//! near-ball boosting are free, so aerials, kickoff and boosted challenges are not taxed. Individual.
//!
//! shortcut: boost used = the drop in `boost` between steps, so a pad pickup in the same step hides some of the use.

use super::StepReward;
use crate::state::StateView;
use crate::team::kickoff_pending;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BoostWasteParams {
    /// Only boost used below this horizontal speed (uu/s) is charged.
    pub max_speed: f64,
    /// No charge with the ball closer than this (uu).
    pub ball_exempt: f64,
}

impl Default for BoostWasteParams {
    fn default() -> Self {
        Self { max_speed: 1800.0, ball_exempt: 900.0 }
    }
}

pub struct BoostWaste {
    params: BoostWasteParams,
    prev: Vec<f64>,
}

impl BoostWaste {
    #[must_use]
    pub fn new(params: BoostWasteParams) -> Self {
        Self { params, prev: Vec::new() }
    }
}

impl StepReward for BoostWaste {
    fn reset(&mut self, initial: &StateView) {
        self.prev = initial.cars.iter().map(|c| c.boost).collect();
    }

    fn get_rewards(&mut self, state: &StateView) -> Vec<f64> {
        if self.prev.len() != state.cars.len() {
            self.reset(state);
        }
        let kickoff = kickoff_pending(state);
        let p = &self.params;
        let out = state
            .cars
            .iter()
            .zip(&self.prev)
            .map(|(c, &prev)| {
                let used = (prev - c.boost).max(0.0);
                let hs = c.vel.truncate().length();
                let near = (state.ball.pos - c.pos).length() < p.ball_exempt;
                if kickoff || !c.on_ground() || hs >= p.max_speed || near || c.is_demoed() {
                    0.0
                } else {
                    -used / 100.0
                }
            })
            .collect();
        self.prev = state.cars.iter().map(|c| c.boost).collect();
        out
    }
}

#[cfg(test)]
mod tests {
    use glam::DVec3;

    use super::*;
    use crate::state::{BallView, CarView};

    fn car(speed: f64, boost: f64, ground: bool, x: f64) -> CarView {
        CarView {
            pos: DVec3::new(x, 0.0, if ground { 17.0 } else { 500.0 }),
            vel: DVec3::new(speed, 0.0, 0.0),
            wheels_with_contact: [ground; 4],
            boost,
            ..CarView::default()
        }
    }

    fn st(c: CarView, ball_x: f64) -> StateView {
        // ball_x = 100 puts the ball 100 uu from the car (y 0); any other value is 2000+ uu away.
        let ball_y = if ball_x == 100.0 { 0.0 } else { 2000.0 };
        StateView { tick_count: 1, ball: BallView { pos: DVec3::new(ball_x, ball_y, 93.0), vel: DVec3::new(100.0, 0.0, 0.0), ..BallView::default() }, cars: vec![c] }
    }

    #[test]
    fn charges_only_slow_ground_boost_away_from_ball() {
        let mut r = BoostWaste::new(BoostWasteParams::default());
        r.reset(&st(car(1000.0, 50.0, true, 0.0), 3000.0));
        // 4 boost units used on the ground at 1000 uu/s, ball 3600 uu away: -0.04.
        let v = r.get_rewards(&st(car(1000.0, 46.0, true, 0.0), 3000.0))[0];
        assert!((v + 0.04).abs() < 1e-9, "{v}");
        // fast (supersonic range): free.
        assert_eq!(r.get_rewards(&st(car(2000.0, 42.0, true, 0.0), 3000.0))[0], 0.0);
        // airborne: free.
        assert_eq!(r.get_rewards(&st(car(1000.0, 38.0, false, 0.0), 3000.0))[0], 0.0);
        // near the ball: free.
        assert_eq!(r.get_rewards(&st(car(1000.0, 34.0, true, 0.0), 100.0))[0], 0.0);
        // a pickup (boost up) never pays.
        assert_eq!(r.get_rewards(&st(car(1000.0, 90.0, true, 0.0), 3000.0))[0], 0.0);
    }
}
