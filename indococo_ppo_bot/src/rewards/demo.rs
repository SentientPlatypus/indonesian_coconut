//! `DemoReward`: demolitions (+1 attacker / -1 victim) and bumps.
//!
//! A bump pays `bump_scale * |dv_victim| / CAR_MAX_SPEED` (negated against a
//! teammate), where `bump_scale` is `bump_acceleration_reward` plus an extra
//! that only applies to:
//! * aerial attacking bumps: airborne, in the attacking half, enough boost and
//!   boosting, ball high and near but not being carried, car goal-side of the
//!   ball, nose toward their net and bumper (not wheels) into the victim;
//! * ground bumps with the same nose/bumper gate, near the play.
//!
//! The extra is superlinear in impact (`hardness`) and favours knocking the
//! victim away from the ball. With `wheel_scale` (0 in E8B2) bumps delivered
//! with the wheels are scaled down.
//!
//! `bump_victim` stays set for the whole bump cooldown, so one bump can pay
//! on consecutive steps, exactly as in RLGym.

use glam::DVec3;
use serde::{Deserialize, Serialize};

use super::StepReward;
use super::mech::{
    ContactPart, bump_contact_part, car_in_front_of_ball, nose_goalward, nose_into_not_wheels,
    spent_boost,
};
use crate::consts::CAR_MAX_SPEED;
use crate::state::{CarView, StateView};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct DemoParams {
    pub attacker_reward: f64,
    pub victim_punishment: f64,
    pub bump_acceleration_reward: f64,
    pub aerial_attack_extra: f64,
    pub aerial_attack_min_boost: f64,
    pub aerial_hard_target: f64,
    pub aerial_hard_power: f64,
    pub aerial_ball_min_z: f64,
    pub aerial_ball_max_dist: f64,
    pub aerial_away_weight: f64,
    pub aerial_carry_min_dist: f64,
    pub aerial_front_margin: f64,
    pub aerial_require_boost: bool,
    pub aerial_nose_goal_min: f64,
    pub aerial_nose_hit_min: f64,
    pub ground_attack_extra: f64,
    pub ground_ball_max_dist: f64,
    pub ground_carry_min_dist: f64,
    pub wheel_scale: f64,
    /// Pay a bump only when the victim's velocity changed more than the
    /// bumper's, so the car that got knocked is never paid (RocketSim can set
    /// `bump_victim` on both cars). Off by default for Python parity.
    pub victim_gate: bool,
    /// V2c: a demo by the team's last man (deepest alive car) inside its own half pays the attacker this fraction
    /// (don't abandon the net to hunt). 1.0 = off (older configs).
    pub last_man_own_half_scale: f64,
    /// V2c: demoing a teammate costs `attacker_reward` instead of paying it (bumps on teammates were already
    /// negative). Off by default for older configs.
    pub teammate_demo_negative: bool,
}

impl Default for DemoParams {
    /// The `v4_env` call site defaults (bump 0.35, extras off, wheel scale 1).
    fn default() -> Self {
        Self {
            attacker_reward: 1.0,
            victim_punishment: 1.0,
            bump_acceleration_reward: 0.35,
            aerial_attack_extra: 0.0,
            aerial_attack_min_boost: 20.0,
            aerial_hard_target: 900.0,
            aerial_hard_power: 2.0,
            aerial_ball_min_z: 300.0,
            aerial_ball_max_dist: 1800.0,
            aerial_away_weight: 0.5,
            aerial_carry_min_dist: 300.0,
            aerial_front_margin: 80.0,
            aerial_require_boost: true,
            aerial_nose_goal_min: 0.40,
            aerial_nose_hit_min: 0.10,
            ground_attack_extra: 0.0,
            ground_ball_max_dist: 2200.0,
            ground_carry_min_dist: 180.0,
            wheel_scale: 1.0,
            victim_gate: false,
            last_man_own_half_scale: 1.0,
            teammate_demo_negative: false,
        }
    }
}

pub struct Demo {
    p: DemoParams,
    prev: Vec<CarView>,
}

impl Demo {
    #[must_use]
    pub fn new(p: DemoParams) -> Self {
        Self {
            p,
            prev: Vec::new(),
        }
    }

    fn extra(
        &self,
        agent: usize,
        state: &StateView,
        victim_pos: DVec3,
        car_ball: f64,
    ) -> (f64, f64) {
        let p = &self.p;
        let car = &state.cars[agent];
        let ball = state.ball.pos;
        let nose_g = nose_goalward(car);
        let nose_hit = nose_into_not_wheels(car, victim_pos);
        let nose_ok = nose_g >= p.aerial_nose_goal_min && nose_hit >= p.aerial_nose_hit_min;
        let mut extra = 0.0;
        if p.aerial_attack_extra > 0.0 && !car.on_ground() && car.boost >= p.aerial_attack_min_boost
        {
            if car.attack_sign() * car.pos.y > 0.0 {
                let in_air_play = ball.z >= p.aerial_ball_min_z
                    && car_ball <= p.aerial_ball_max_dist
                    && car_ball >= p.aerial_carry_min_dist
                    && car_in_front_of_ball(car, ball, p.aerial_front_margin);
                let boosted = !p.aerial_require_boost || spent_boost(car, self.prev.get(agent));
                if in_air_play && boosted && nose_ok {
                    extra = p.aerial_attack_extra;
                }
            }
        } else if p.ground_attack_extra > 0.0
            && car.on_ground()
            && nose_ok
            && car_ball >= p.ground_carry_min_dist
            && car_ball <= p.ground_ball_max_dist
        {
            extra = p.ground_attack_extra;
        }
        (extra, nose_g)
    }
}

impl StepReward for Demo {
    fn reset(&mut self, initial: &StateView) {
        self.prev = initial.cars.clone();
    }

    fn get_rewards(&mut self, state: &StateView) -> Vec<f64> {
        let p = &self.p;
        let mut rewards = vec![0.0; state.cars.len()];
        for (agent, car) in state.cars.iter().enumerate() {
            let Some(victim) = car.bump_victim else {
                continue;
            };
            let victim_car = &state.cars[victim];
            if victim_car.is_demoed() {
                if !self.prev[victim].is_demoed() {
                    let mate = car.team == victim_car.team;
                    let k = if !mate && p.last_man_own_half_scale != 1.0 && last_man_own_half(state, agent) {
                        p.last_man_own_half_scale
                    } else {
                        1.0
                    };
                    rewards[agent] += if mate && p.teammate_demo_negative { -p.attacker_reward } else { p.attacker_reward * k };
                    rewards[victim] -= p.victim_punishment;
                }
                continue;
            }
            let dv = victim_car.vel - self.prev[victim].vel;
            let acceleration = dv.length();
            if p.victim_gate && acceleration <= (car.vel - self.prev[agent].vel).length() {
                continue;
            }
            let ball = state.ball.pos;
            let car_ball = (ball - car.pos).length();
            let (extra, nose_g) = self.extra(agent, state, victim_car.pos, car_ball);
            let mut bump_scale = p.bump_acceleration_reward;
            if extra > 0.0 {
                let hardness = (acceleration / p.aerial_hard_target.max(1.0))
                    .min(1.0)
                    .powf(p.aerial_hard_power);
                let mut away = 0.0;
                if acceleration > 1e-6 {
                    let to_ball = ball - victim_car.pos;
                    let n = to_ball.length();
                    if n > 1e-6 {
                        away = (-(dv / acceleration).dot(to_ball / n)).max(0.0);
                    }
                }
                bump_scale += extra
                    * hardness
                    * (1.0 - p.aerial_away_weight + p.aerial_away_weight * away)
                    * nose_g;
            }
            let mut reward = bump_scale * acceleration / CAR_MAX_SPEED;
            if p.wheel_scale != 1.0 && bump_contact_part(car, victim_car.pos) == ContactPart::Wheels
            {
                reward *= p.wheel_scale;
            }
            rewards[agent] += if car.team == victim_car.team {
                -reward
            } else {
                reward
            };
        }
        self.prev = state.cars.clone();
        rewards
    }
}

/// `agent` is its team's deepest alive car (last man) and is in its own half.
fn last_man_own_half(state: &StateView, agent: usize) -> bool {
    let car = &state.cars[agent];
    let s = car.attack_sign();
    s * car.pos.y < 0.0
        && state.cars.iter().enumerate().all(|(j, c)| {
            j == agent || c.team != car.team || c.is_demoed() || s * c.pos.y >= s * car.pos.y
        })
}

#[cfg(test)]
mod v2c_demo_tests {
    use glam::DVec3;

    use super::*;

    /// 2v2: car 0 (blue, attacks +y) demos orange car 1. Car 2 is blue's teammate.
    fn demo_step(attacker_y: f64, mate_y: f64, victim: usize, victim_team: u8) -> (StateView, StateView) {
        let car = |team, y| CarView { team, pos: DVec3::new(0.0, y, 17.0), up: DVec3::Z, ..CarView::default() };
        let mut cars = vec![car(0, attacker_y), car(1, attacker_y + 300.0), car(0, mate_y), car(1, 3000.0)];
        cars[victim].team = victim_team;
        let s0 = StateView { cars, ..StateView::default() };
        let mut s1 = s0.clone();
        s1.cars[0].bump_victim = Some(victim);
        s1.cars[victim].demo_respawn_timer = 3.0;
        (s0, s1)
    }

    fn pay(p: DemoParams, (s0, s1): (StateView, StateView)) -> Vec<f64> {
        let mut d = Demo::new(p);
        d.reset(&s0);
        d.get_rewards(&s1)
    }

    #[test]
    fn last_man_own_half_demo_is_scaled_and_teammate_demo_costs() {
        let p = DemoParams { victim_punishment: 0.5, last_man_own_half_scale: 0.3, teammate_demo_negative: true, ..DemoParams::default() };
        assert!(demo_step(-2000.0, 0.0, 1, 1).1.cars[1].is_demoed(), "fixture: victim demoed");
        // Last man (teammate further up) in own half: 0.3x; victim -0.5.
        let r = pay(p.clone(), demo_step(-2000.0, 0.0, 1, 1));
        assert!((r[0] - 0.3).abs() < 1e-9 && (r[1] + 0.5).abs() < 1e-9, "{r:?}");
        // Teammate deeper: full pay.
        assert!((pay(p.clone(), demo_step(-2000.0, -4000.0, 1, 1))[0] - 1.0).abs() < 1e-9);
        // Last man but in the attacking half: full pay.
        assert!((pay(p.clone(), demo_step(500.0, 1000.0, 1, 1))[0] - 1.0).abs() < 1e-9);
        // Demoing a teammate (car 2) costs the attacker.
        assert!((pay(p.clone(), demo_step(0.0, 200.0, 2, 0))[0] + 1.0).abs() < 1e-9);
        // Defaults: older behaviour (full pay, teammate demo pays).
        assert!((pay(DemoParams::default(), demo_step(-2000.0, 0.0, 1, 1))[0] - 1.0).abs() < 1e-9);
        assert!((pay(DemoParams::default(), demo_step(0.0, 200.0, 2, 0))[0] - 1.0).abs() < 1e-9);
    }
}

#[cfg(test)]
mod victim_gate_tests {
    use glam::DVec3;

    use super::*;

    /// Orange (car 1) got knocked but also reports blue as its bump victim.
    fn knocked_reports_victim() -> (StateView, StateView) {
        let car = |team, y| CarView {
            team,
            pos: DVec3::new(0.0, y, 17.0),
            up: DVec3::Z,
            ..CarView::default()
        };
        let s0 = StateView {
            cars: vec![car(0, 0.0), car(1, 200.0)],
            ..StateView::default()
        };
        let mut s1 = s0.clone();
        s1.cars[0].bump_victim = Some(1);
        s1.cars[1].bump_victim = Some(0);
        s1.cars[1].vel = DVec3::new(0.0, 1500.0, 0.0);
        (s0, s1)
    }

    #[test]
    fn victim_gate_pays_only_the_bumper() {
        let (s0, s1) = knocked_reports_victim();
        let mut ungated = Demo::new(DemoParams::default());
        ungated.reset(&s0);
        let r = ungated.get_rewards(&s1);
        assert!(r[0] > 0.0);
        assert_eq!(
            r[1], 0.0,
            "blue did not move, so orange's bump pays nothing either way"
        );

        let (s0, mut s1) = knocked_reports_victim();
        s1.cars[0].vel = DVec3::new(0.0, 900.0, 0.0); // blue slowed too
        let mut ungated = Demo::new(DemoParams::default());
        ungated.reset(&s0);
        assert!(
            ungated.get_rewards(&s1)[1] > 0.0,
            "ungated: the knocked car is paid"
        );
        let mut gated = Demo::new(DemoParams {
            victim_gate: true,
            ..DemoParams::default()
        });
        gated.reset(&s0);
        let r = gated.get_rewards(&s1);
        assert!(r[0] > 0.0);
        assert_eq!(r[1], 0.0, "gated: the knocked car is not paid");
    }
}
