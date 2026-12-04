//! V2e + air dribble (Gene t482u / t483u / t484u, Emmett 4:30 PM recommendation): gated air-dribble carry term
//! `air_dribble_carry`, built only when `weights.air_dribble_carry != 0` (default 0: older configs are unchanged).
//!
//! Pays on discrete ball touches (a contact start: `ball_touches > 0`, which the RocketGPU derived events emit once per
//! contact start, see RocketGPU shim `Derive`), gated to:
//!  - the toucher is airborne (`!on_ground()`),
//!  - the ball is above `min_ball_z` (300 uu),
//!  - the touch is a RE-touch: the same car already made an aerial touch in the current air-dribble sequence. The
//!    sequence breaks when the carrier lands, the ball drops below `min_ball_z`, or another car touches the ball.
//! The pay is `pay_per_retouch` (1.5) x goalward scale, where the goalward scale is the ball's speed toward the
//! opponent net divided by `goal_speed_ref`, clamped to [0, 1] (0 when the ball is not moving toward the net).
//! Anti-farm: wall margin (ball / car near a wall or the ceiling pays 0).
//! Cap: at most `possession_cap` (15) per car per possession; a possession is the stretch between touches by the two
//! teams (a touch by the other team, or a goal, starts a new one). Individual (list it in `team.individual`).
//!
//! shortcut: contact starts inside one 8-tick step are counted once (the derived event compares step start/end);
//! a faster per-tick touch trace can replace it when one is exposed to rewards.

use glam::DVec3;
use serde::{Deserialize, Serialize};

use super::StepReward;
use crate::consts::{BACK_NET_Y, BACK_WALL_Y, CEILING_Z, SIDE_WALL_X};
use crate::state::StateView;

/// Config table `[air_dribble_carry]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AirDribbleCarryParams {
    /// Ball must be above this height (uu) for a touch to count.
    pub min_ball_z: f64,
    /// Pay for one full-scale re-touch.
    pub pay_per_retouch: f64,
    /// Goalward ball speed (uu/s) at which the goalward scale reaches 1.
    pub goal_speed_ref: f64,
    /// Max paid per car per possession. Default 15 = nine full-scale re-touches, i.e. a 10-touch chain: Chiefs measured
    /// V2c aerial chains at ~9-10 touches (Gene t483u: keep the V2c capability, so the cap must not clip them).
    pub possession_cap: f64,
    /// Anti-farm: re-touches with the ball or the car within this many uu of a side / back wall or the ceiling pay 0
    /// (wall-tap farming, as FR7c `air_touch_height`). 0 = off.
    pub wall_margin: f64,
}

impl Default for AirDribbleCarryParams {
    fn default() -> Self {
        Self { min_ball_z: 300.0, pay_per_retouch: 1.5, goal_speed_ref: 800.0, possession_cap: 15.0, wall_margin: 250.0 }
    }
}

pub struct AirDribbleCarry {
    p: AirDribbleCarryParams,
    /// Car that owns the current air-dribble sequence (made >= 1 aerial touch, still in the air).
    seq_car: Option<usize>,
    /// Team in possession (team of the last car to touch the ball).
    poss_team: Option<u8>,
    /// Paid so far this possession, per car.
    paid: Vec<f64>,
}

impl AirDribbleCarry {
    #[must_use]
    pub fn new(p: AirDribbleCarryParams) -> Self {
        Self { p, seq_car: None, poss_team: None, paid: Vec::new() }
    }
}

/// Ball speed toward `team`'s opponent net, uu/s (negative = moving away).
fn goalward_speed(team: u8, ball_pos: DVec3, ball_vel: DVec3) -> f64 {
    let sign = if team == 1 { -1.0 } else { 1.0 };
    let dir = (DVec3::new(0.0, BACK_NET_Y * sign, 0.0) - ball_pos).normalize_or_zero();
    ball_vel.dot(dir)
}

impl StepReward for AirDribbleCarry {
    fn reset(&mut self, initial: &StateView) {
        self.seq_car = None;
        self.poss_team = None;
        self.paid = vec![0.0; initial.cars.len()];
    }

    fn get_rewards(&mut self, state: &StateView) -> Vec<f64> {
        let n = state.cars.len();
        if self.paid.len() != n {
            self.reset(state);
        }
        let mut rewards = vec![0.0; n];
        if state.goal_scored() {
            self.seq_car = None;
            self.poss_team = None;
            self.paid.iter_mut().for_each(|x| *x = 0.0);
            return rewards;
        }
        let touchers: Vec<usize> = (0..n).filter(|&i| state.cars[i].ball_touches > 0).collect();

        // The carrier landed or the ball fell: the air-dribble sequence is over.
        if let Some(c) = self.seq_car {
            if state.cars[c].on_ground() || state.ball.pos.z <= self.p.min_ball_z {
                self.seq_car = None;
            }
        }

        if touchers.is_empty() {
            return rewards;
        }
        // Possession: a touch by the other team starts a new possession (cap resets).
        let teams: Vec<u8> = {
            let mut t: Vec<u8> = touchers.iter().map(|&i| state.cars[i].team).collect();
            t.dedup();
            t
        };
        let touch_team = if teams.len() == 1 { Some(teams[0]) } else { None };
        if touch_team.is_none() || touch_team != self.poss_team {
            self.paid.iter_mut().for_each(|x| *x = 0.0);
            self.poss_team = touch_team;
        }

        if touchers.len() != 1 {
            // Contested touch: no single carrier.
            self.seq_car = None;
            return rewards;
        }
        let a = touchers[0];
        let car = &state.cars[a];
        let aerial = !car.on_ground() && state.ball.pos.z > self.p.min_ball_z;
        if !aerial {
            self.seq_car = None;
            return rewards;
        }
        if self.seq_car != Some(a) {
            // First aerial touch of a new sequence: sets up the carry, pays nothing.
            self.seq_car = Some(a);
            return rewards;
        }
        // Re-touch by the same airborne car.
        let m = self.p.wall_margin;
        let near_wall = |v: DVec3| {
            v.x.abs() > SIDE_WALL_X - m || v.y.abs() > BACK_WALL_Y - m || v.z > CEILING_Z - m
        };
        if m > 0.0 && (near_wall(state.ball.pos) || near_wall(car.pos)) {
            return rewards;
        }
        let scale = (goalward_speed(car.team, state.ball.pos, state.ball.vel) / self.p.goal_speed_ref).clamp(0.0, 1.0);
        let room = (self.p.possession_cap - self.paid[a]).max(0.0);
        let pay = (self.p.pay_per_retouch * scale).min(room);
        rewards[a] = pay;
        self.paid[a] += pay;
        rewards
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{BallView, CarView};

    /// Two cars (blue 0, orange 1). `touch` = index of the car touching this step.
    fn st(ball_z: f64, ball_vy: f64, air: [bool; 2], touch: Option<usize>) -> StateView {
        let car = |team: u8, airborne: bool, t: bool| CarView {
            team,
            pos: DVec3::new(0.0, 0.0, if airborne { 600.0 } else { 17.0 }),
            up: DVec3::Z,
            forward: DVec3::Y,
            right: DVec3::X,
            wheels_with_contact: [!airborne; 4],
            ball_touches: u32::from(t),
            ..CarView::default()
        };
        StateView {
            tick_count: 0,
            ball: BallView { pos: DVec3::new(0.0, 0.0, ball_z), vel: DVec3::new(0.0, ball_vy, 0.0), ..BallView::default() },
            cars: vec![car(0, air[0], touch == Some(0)), car(1, air[1], touch == Some(1))],
        }
    }

    fn new() -> AirDribbleCarry {
        let mut r = AirDribbleCarry::new(AirDribbleCarryParams::default());
        r.reset(&st(800.0, 0.0, [true, true], None));
        r
    }

    #[test]
    fn pays_only_retouches_in_the_air() {
        let mut r = new();
        // First aerial touch: no pay.
        assert_eq!(r.get_rewards(&st(800.0, 900.0, [true, false], Some(0)))[0], 0.0);
        // Re-touch, goalward 900 >= ref 800: full 1.5.
        assert!((r.get_rewards(&st(800.0, 900.0, [true, false], Some(0)))[0] - 1.5).abs() < 1e-12);
        // No touch: nothing.
        assert_eq!(r.get_rewards(&st(800.0, 900.0, [true, false], None))[0], 0.0);
    }

    #[test]
    fn gate_carrier_on_ground_or_low_ball() {
        let mut r = new();
        r.get_rewards(&st(800.0, 900.0, [true, false], Some(0)));
        // Carrier on the ground: sequence breaks, no pay.
        assert_eq!(r.get_rewards(&st(800.0, 900.0, [false, false], Some(0)))[0], 0.0);
        // Back in the air: this is a first touch again.
        assert_eq!(r.get_rewards(&st(800.0, 900.0, [true, false], Some(0)))[0], 0.0);
        // Ball below 300: no pay and sequence breaks.
        assert_eq!(r.get_rewards(&st(250.0, 900.0, [true, false], Some(0)))[0], 0.0);
        assert_eq!(r.get_rewards(&st(800.0, 900.0, [true, false], Some(0)))[0], 0.0);
        // Opponent touch breaks the sequence.
        r.get_rewards(&st(800.0, 900.0, [true, true], Some(0)));
        r.get_rewards(&st(800.0, 900.0, [true, true], Some(1)));
        assert_eq!(r.get_rewards(&st(800.0, 900.0, [true, true], Some(0)))[0], 0.0);
    }

    #[test]
    fn goalward_scaling_clamped_to_zero() {
        let mut r = new();
        r.get_rewards(&st(800.0, 0.0, [true, false], Some(0)));
        // 400 uu/s along +y with the ball at z 800: goalward speed = 400 * 6000 / |(0, 6000, -800)|, scale = that / 800.
        let half = r.get_rewards(&st(800.0, 400.0, [true, false], Some(0)))[0];
        let want = 1.5 * (400.0 * 6000.0 / (6000.0f64.powi(2) + 800.0f64.powi(2)).sqrt()) / 800.0;
        assert!((half - want).abs() < 1e-9 && (0.7..0.75).contains(&half), "{half} vs {want}");
        // Moving toward own net: 0.
        assert_eq!(r.get_rewards(&st(800.0, -900.0, [true, false], Some(0)))[0], 0.0);
        // Orange attacks -y: moving -y is goalward for orange.
        let mut r = new();
        r.get_rewards(&st(800.0, 0.0, [false, true], Some(1)));
        assert!((r.get_rewards(&st(800.0, -900.0, [false, true], Some(1)))[1] - 1.5).abs() < 1e-12);
        assert_eq!(r.get_rewards(&st(800.0, 900.0, [false, true], Some(1)))[1], 0.0);
    }

    #[test]
    fn possession_cap_and_reset_on_opponent_touch() {
        let mut r = new();
        r.get_rewards(&st(800.0, 900.0, [true, true], Some(0)));
        // Nine full-scale re-touches (a 10-touch V2c-length chain) all pay in full: 9 x 1.5 = 13.5 < cap 15.
        let mut total = 0.0;
        for _ in 0..9 {
            total += r.get_rewards(&st(800.0, 900.0, [true, true], Some(0)))[0];
        }
        assert!((total - 13.5).abs() < 1e-12, "{total}");
        // Tenth re-touch is clipped to the remaining 1.5 -> exactly the cap 15; later ones pay 0.
        assert!((r.get_rewards(&st(800.0, 900.0, [true, true], Some(0)))[0] - 1.5).abs() < 1e-12);
        assert_eq!(r.get_rewards(&st(800.0, 900.0, [true, true], Some(0)))[0], 0.0);
        // Opponent touches: new possession, cap resets. Blue's next aerial touch is a first touch,
        // the one after pays again.
        r.get_rewards(&st(800.0, 900.0, [true, true], Some(1)));
        assert_eq!(r.get_rewards(&st(800.0, 900.0, [true, true], Some(0)))[0], 0.0);
        assert!((r.get_rewards(&st(800.0, 900.0, [true, true], Some(0)))[0] - 1.5).abs() < 1e-12);
    }

    #[test]
    fn teammate_or_landing_do_not_reset_cap_but_goal_does() {
        let mut r = new();
        r.get_rewards(&st(800.0, 900.0, [true, true], Some(0)));
        for _ in 0..10 {
            r.get_rewards(&st(800.0, 900.0, [true, true], Some(0)));
        }
        // Carrier lands and takes off again: same possession, cap still used up.
        r.get_rewards(&st(800.0, 900.0, [false, true], None));
        r.get_rewards(&st(800.0, 900.0, [true, true], Some(0)));
        assert_eq!(r.get_rewards(&st(800.0, 900.0, [true, true], Some(0)))[0], 0.0);
        // Goal: new possession.
        let mut g = st(800.0, 0.0, [true, true], None);
        g.ball.pos.y = 5300.0;
        r.get_rewards(&g);
        r.get_rewards(&st(800.0, 900.0, [true, true], Some(0)));
        assert!((r.get_rewards(&st(800.0, 900.0, [true, true], Some(0)))[0] - 1.5).abs() < 1e-12);
    }

    #[test]
    fn wall_margin_blocks_wall_tap_farming() {
        let mut r = new();
        let near = |touch: Option<usize>| {
            let mut s = st(800.0, 900.0, [true, false], touch);
            s.ball.pos.x = 4000.0; // 96 uu from the side wall
            s.cars[0].pos.x = 3900.0;
            s
        };
        r.get_rewards(&near(Some(0)));
        assert_eq!(r.get_rewards(&near(Some(0)))[0], 0.0);
        // Back in open field the same sequence pays (the sequence itself was not broken).
        assert!((r.get_rewards(&st(800.0, 900.0, [true, false], Some(0)))[0] - 1.5).abs() < 1e-12);
    }
}
