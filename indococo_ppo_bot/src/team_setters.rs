//! TM1 team drills and the support placer for 2v2 / 3v3.
//!
//! Car order is Blue, Orange, Blue, Orange, ... (`env::create_env`), so car
//! `i` is on team `i % 2`; blue attacks +y. Every car is kept at least
//! [`MIN_CAR_GAP`] uu from the others.

use rand::RngExt;
use rlgymppo_utils::rlgym::StateSetter;
use rlgymppo_utils::rlgym::rocketsim::{Arena, CarState, Mat3A, Vec3A};
use rlgymppo_utils::shared_info::SharedInfoRng;
use serde::Deserialize;

use crate::setters::{ball_at, face_xy, range, with_current_opponent};

const SIDE_WALL_X: f32 = 4096.0;
const BACK_WALL_Y: f32 = 5120.0;
const CAR_REST_HEIGHT: f32 = 17.0;
/// Minimum distance between any two cars at spawn.
pub const MIN_CAR_GAP: f32 = 300.0;

fn attack_sign(idx: usize) -> f32 {
    if idx % 2 == 0 { 1.0 } else { -1.0 }
}

fn clamp_field(p: Vec3A) -> Vec3A {
    Vec3A::new(
        p.x.clamp(-SIDE_WALL_X + 200.0, SIDE_WALL_X - 200.0),
        p.y.clamp(-BACK_WALL_Y + 200.0, BACK_WALL_Y - 200.0),
        p.z.max(CAR_REST_HEIGHT),
    )
}

/// Draws spots from `spot` until one is `MIN_CAR_GAP` from `placed` and
/// `min_ball` from the ball (30 tries, then the last draw).
fn free_spot(
    rng: &mut impl RngExt,
    placed: &[Vec3A],
    ball: Vec3A,
    min_ball: f32,
    mut spot: impl FnMut(&mut dyn FnMut() -> f32) -> Vec3A,
) -> Vec3A {
    let mut pos = Vec3A::ZERO;
    for _ in 0..30 {
        let mut u = || rng.random_range(0.0f32..1.0);
        pos = clamp_field(spot(&mut u));
        if placed.iter().all(|p| p.distance(pos) >= MIN_CAR_GAP) && pos.distance(ball) >= min_ball {
            break;
        }
    }
    pos
}

fn grounded(pos: Vec3A, face: Vec3A, boost: f32) -> CarState {
    let mut car = CarState::DEFAULT;
    car.phys.pos = Vec3A::new(pos.x, pos.y, CAR_REST_HEIGHT);
    car.phys.rot_mat = face_xy(face);
    car.boost = boost;
    car
}

/// Support spots for cars `from..`: between the ball and their own goal,
/// 1200-3500 uu behind it, facing the ball, 20-100 boost.
pub fn place_support_cars(arena: &mut Arena, rng: &mut impl RngExt, from: usize) {
    let n = arena.num_cars();
    if n <= from {
        return;
    }
    let ball = arena.get_ball_state().phys.pos;
    let mut placed: Vec<Vec3A> = (0..from).map(|i| arena.get_car_state(i).phys.pos).collect();
    for idx in from..n {
        let s = attack_sign(idx);
        let pos = free_spot(rng, &placed, ball, 600.0, |u| {
            let back = 1200.0 + 2300.0 * u();
            Vec3A::new(ball.x * 0.3 + (u() - 0.5) * 5000.0, ball.y - s * back, CAR_REST_HEIGHT)
        });
        let boost = 20.0 + 80.0 * rng.random_range(0.0f32..1.0);
        arena.set_car_state(idx, grounded(pos, ball - pos, boost).core());
        placed.push(pos);
    }
}

/// Open play: ball anywhere (rolling or bouncing), per team one car
/// 600-1500 uu from the ball, one "last back" near its own goal and (3v3)
/// one mid support. Also fine in 1v1 (then only the near cars).
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct TeamPlay {
    pub ball_speed: [f32; 2],
    pub near_dist: [f32; 2],
    pub boost: [f32; 2],
}

impl Default for TeamPlay {
    fn default() -> Self {
        Self {
            ball_speed: [0.0, 1500.0],
            near_dist: [600.0, 1500.0],
            boost: [20.0, 100.0],
        }
    }
}

impl<SI: SharedInfoRng> StateSetter<SI> for TeamPlay {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        let rng = shared_info.rng();
        let ball = Vec3A::new(
            rng.random_range(-3000.0..3000.0),
            rng.random_range(-3500.0..3500.0),
            rng.random_range(93.0..600.0),
        );
        let a = rng.random_range(-std::f32::consts::PI..std::f32::consts::PI);
        let v = Vec3A::new(a.cos(), a.sin(), 0.2) * range(rng, self.ball_speed);
        arena.set_ball_state(ball_at(ball, v));
        let n = arena.num_cars();
        let mut placed = Vec::new();
        for idx in 0..n {
            let s = attack_sign(idx);
            let role = idx / 2; // 0 near, 1 back, 2 mid
            let near = range(rng, self.near_dist);
            let pos = free_spot(rng, &placed, ball, 400.0, |u| match role {
                0 => {
                    // Own side of the ball, within a 120 deg cone toward own goal.
                    let ang = (u() - 0.5) * 2.1;
                    let back = Vec3A::new(ang.sin(), -s * ang.cos(), 0.0);
                    ball + back * near
                }
                1 => Vec3A::new((u() - 0.5) * 1600.0, -s * (BACK_WALL_Y - 600.0 - 1400.0 * u()), CAR_REST_HEIGHT),
                _ => Vec3A::new((u() - 0.5) * 5000.0, ball.y - s * (1500.0 + 1500.0 * u()), CAR_REST_HEIGHT),
            });
            let boost = range(rng, self.boost);
            arena.set_car_state(idx, grounded(pos, ball - pos, boost).core());
            placed.push(pos);
        }
    }
}

/// Aerial pass: the passer (a random team's first car) airborne under a high
/// wing ball, ball drifting toward the middle; the passer's teammate (if
/// any) on the ground 1500-2600 uu away in front of the opponent goal,
/// facing the ball; opponents back. Without a teammate it is a wing aerial.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct AerialPass {
    pub ball_height: [f32; 2],
    pub receiver_dist: [f32; 2],
    pub boost: [f32; 2],
}

impl Default for AerialPass {
    fn default() -> Self {
        Self {
            ball_height: [500.0, 1200.0],
            receiver_dist: [1500.0, 2600.0],
            boost: [40.0, 100.0],
        }
    }
}

impl<SI: SharedInfoRng> StateSetter<SI> for AerialPass {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        let rng = shared_info.rng();
        let n = arena.num_cars();
        let passer = rng.random_range(0..n.min(2));
        let s = attack_sign(passer);
        let side = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
        let ball = Vec3A::new(
            side * rng.random_range(2000.0..3400.0),
            s * rng.random_range(500.0..3200.0),
            range(rng, self.ball_height),
        );
        // Drift toward the middle in front of the goal.
        let target = Vec3A::new(0.0, s * 3800.0, 300.0);
        let v = (target - ball).normalize() * rng.random_range(300.0..900.0);
        arena.set_ball_state(ball_at(ball, v));
        let mut placed = Vec::new();
        for idx in 0..n {
            let rng = shared_info.rng();
            let boost = range(rng, self.boost);
            let car = if idx == passer {
                let mut c = CarState::DEFAULT;
                c.phys.pos = clamp_field(ball - Vec3A::new(side * 150.0, s * 250.0, 260.0));
                let fwd = (ball - c.phys.pos).normalize();
                let up = fwd.cross(Vec3A::Z).cross(fwd).normalize();
                c.phys.rot_mat = Mat3A::from_cols(fwd, up.cross(fwd), up);
                c.phys.vel = v + fwd * 400.0;
                c.has_jumped = true;
                c.boost = boost;
                c
            } else if idx % 2 == passer % 2 && idx / 2 == 1 {
                let d = range(rng, self.receiver_dist);
                let pos = free_spot(rng, &placed, ball, 800.0, |u| {
                    Vec3A::new(-side * 600.0 * u(), ball.y + s * 0.4 * d, CAR_REST_HEIGHT)
                });
                grounded(Vec3A::new(pos.x, pos.y.clamp(-4300.0, 4300.0), 0.0), ball - pos, boost)
            } else if idx % 2 != passer % 2 && idx / 2 == 0 {
                // First defender: near its goal.
                let pos = free_spot(rng, &placed, ball, 800.0, |u| {
                    Vec3A::new((u() - 0.5) * 1400.0, s * (BACK_WALL_Y - 500.0 - 900.0 * u()), CAR_REST_HEIGHT)
                });
                grounded(pos, ball - pos, boost)
            } else {
                // Everyone else on its own half.
                let own = -attack_sign(idx);
                let pos = free_spot(rng, &placed, ball, 800.0, |u| {
                    Vec3A::new((u() - 0.5) * 6000.0, own * (500.0 + 3500.0 * u()), CAR_REST_HEIGHT)
                });
                grounded(pos, ball - pos, boost)
            };
            placed.push(car.phys.pos);
            arena.set_car_state(idx, car.core());
        }
    }
}

/// Backboard double tap: ball 2600-3800 uu up the opponent half flying at
/// the backboard (above the goal), the attacker airborne behind and below
/// it with boost; its teammates mid; opponents near their goal on the ground.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct BackboardDoubleTap {
    pub ball_y: [f32; 2],
    pub ball_height: [f32; 2],
    pub ball_speed: [f32; 2],
    pub boost: [f32; 2],
}

impl Default for BackboardDoubleTap {
    fn default() -> Self {
        Self {
            ball_y: [2600.0, 3800.0],
            ball_height: [700.0, 1300.0],
            ball_speed: [1400.0, 2200.0],
            boost: [50.0, 100.0],
        }
    }
}

impl<SI: SharedInfoRng> StateSetter<SI> for BackboardDoubleTap {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        let rng = shared_info.rng();
        let n = arena.num_cars();
        let att = rng.random_range(0..n.min(2));
        let s = attack_sign(att);
        let ball = Vec3A::new(
            rng.random_range(-1200.0..1200.0),
            s * range(rng, self.ball_y),
            range(rng, self.ball_height),
        );
        // Aim above the crossbar (z 900-1500) on the back wall.
        let aim = Vec3A::new(ball.x * 0.3, s * BACK_WALL_Y, rng.random_range(900.0..1500.0));
        let v = (aim - ball).normalize() * range(rng, self.ball_speed);
        arena.set_ball_state(ball_at(ball, v));
        let mut placed = Vec::new();
        for idx in 0..n {
            let rng = shared_info.rng();
            let boost = range(rng, self.boost);
            let car = if idx == att {
                let mut c = CarState::DEFAULT;
                let dir = v.normalize();
                c.phys.pos = clamp_field(ball - dir * rng.random_range(500.0..900.0) - Vec3A::new(0.0, 0.0, 150.0));
                let fwd = (ball - c.phys.pos).normalize();
                let up = fwd.cross(Vec3A::Z).cross(fwd).normalize();
                c.phys.rot_mat = Mat3A::from_cols(fwd, up.cross(fwd), up);
                c.phys.vel = v * 0.8;
                c.has_jumped = true;
                c.boost = boost;
                c
            } else if idx % 2 == att % 2 {
                let pos = free_spot(rng, &placed, ball, 600.0, |u| {
                    Vec3A::new((u() - 0.5) * 4000.0, s * (300.0 + 1500.0 * u()), CAR_REST_HEIGHT)
                });
                grounded(pos, ball - pos, boost)
            } else {
                let pos = free_spot(rng, &placed, ball, 600.0, |u| {
                    Vec3A::new((u() - 0.5) * 1800.0, s * (BACK_WALL_Y - 400.0 - 1600.0 * u()), CAR_REST_HEIGHT)
                });
                grounded(pos, ball - pos, boost)
            };
            placed.push(car.phys.pos);
            arena.set_car_state(idx, car.core());
        }
    }
}

/// TM8 breakaway: a random attacking team's car just behind a grounded or
/// bouncing ball 1500-4500 uu from the attacked goal line, both moving
/// goalward; every defender 1200-3000 uu behind the ball and out of the
/// 1100 uu lane (the defender is beaten); attacker teammates at support spots.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Breakaway {
    pub goal_dist: [f32; 2],
    pub speed: [f32; 2],
    pub defender_behind: [f32; 2],
    pub boost: [f32; 2],
}

impl Default for Breakaway {
    fn default() -> Self {
        Self { goal_dist: [1500.0, 4500.0], speed: [1000.0, 1800.0], defender_behind: [1200.0, 3000.0], boost: [20.0, 80.0] }
    }
}

impl<SI: SharedInfoRng> StateSetter<SI> for Breakaway {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        let rng = shared_info.rng();
        let n = arena.num_cars();
        let att = usize::from(rng.random_range(0.0f32..1.0) < 0.5);
        let s = attack_sign(att);
        let gd = range(rng, self.goal_dist);
        let ball = Vec3A::new(rng.random_range(-1500.0..1500.0), s * (BACK_WALL_Y - gd), rng.random_range(93.0..300.0));
        let speed = range(rng, self.speed);
        // Aim roughly at the net with some spread.
        let aim = Vec3A::new(rng.random_range(-600.0..600.0), s * BACK_WALL_Y, 0.0) - Vec3A::new(ball.x, ball.y, 0.0);
        let dir = aim.normalize_or_zero();
        arena.set_ball_state(ball_at(ball, dir * speed + Vec3A::new(0.0, 0.0, rng.random_range(0.0..250.0))));
        let mut placed = Vec::new();
        for idx in 0..n {
            let mine = idx % 2 == att;
            let (pos, vel, face) = if mine && idx == att {
                let p = ball - dir * rng.random_range(250.0..450.0);
                (Vec3A::new(p.x, p.y, CAR_REST_HEIGHT), dir * (speed * rng.random_range(0.9..1.05)), dir)
            } else if mine {
                let p = free_spot(rng, &placed, ball, 900.0, |u| Vec3A::new((u() - 0.5) * 5000.0, ball.y - s * (1500.0 + 2500.0 * u()), CAR_REST_HEIGHT));
                (p, dir * 800.0, dir)
            } else {
                let behind = range(rng, self.defender_behind);
                let p = free_spot(rng, &placed, ball, 1000.0, |u| {
                    let side = if u() < 0.5 { -1.0 } else { 1.0 };
                    Vec3A::new(ball.x + side * (1200.0 + 1500.0 * u()), ball.y - s * behind, CAR_REST_HEIGHT)
                });
                (p, dir * rng.random_range(800.0..1600.0), dir)
            };
            let mut car = grounded(pos, face, range(rng, self.boost));
            car.phys.vel = vel;
            arena.set_car_state(idx, car.core());
            placed.push(pos);
        }
    }
}

/// V2e + air dribble `air_dribble_roof` (Gene t482u / t484u, Emmett 4:30 PM): the dribbler (car 0 or 1, random team) with
/// the ball resting on its roof or just above it (`roof` = ball centre above the car centre along the car's up), heading
/// anywhere (full circle) across the middle of the field. Half the starts the car is grounded (`grounded_frac`), half it is
/// rising (30-250 uu up, vertical speed +100..+500, jump used, flip kept). Car and ball share a horizontal speed 300-1100
/// along the nose (+-25 deg), so the setup is a carry, not a pop. Dribbler boost 40-100. The other car (index 1 or 0) is on
/// the ground 1500-3500 uu away, mostly goal-side of the ball toward its own goal (a defender to beat). Cars 2.. go to
/// support spots (`SetterKind::two_car_only`).
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct AirDribbleRoof {
    pub roof: [f32; 2],
    pub speed: [f32; 2],
    pub boost: [f32; 2],
    pub grounded_frac: f32,
    pub rise_height: [f32; 2],
    pub rise_vz: [f32; 2],
    pub defender_dist: [f32; 2],
}

impl Default for AirDribbleRoof {
    fn default() -> Self {
        Self {
            roof: [132.0, 175.0],
            speed: [300.0, 1100.0],
            boost: [40.0, 100.0],
            grounded_frac: 0.5,
            rise_height: [30.0, 250.0],
            rise_vz: [100.0, 500.0],
            defender_dist: [1500.0, 3500.0],
        }
    }
}

impl<SI: SharedInfoRng> StateSetter<SI> for AirDribbleRoof {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        let n = arena.num_cars();
        let rng = shared_info.rng();
        let dribbler = rng.random_range(0..n.min(2));
        let pos_xy = Vec3A::new(rng.random_range(-2600.0..2600.0), rng.random_range(-3200.0..3200.0), 0.0);
        let grounded_start = rng.random_range(0.0f32..1.0) < self.grounded_frac;
        let z = if grounded_start { CAR_REST_HEIGHT } else { range(rng, self.rise_height).max(CAR_REST_HEIGHT) };
        let pos = Vec3A::new(pos_xy.x, pos_xy.y, z);
        let yaw = rng.random_range(-std::f32::consts::PI..std::f32::consts::PI);
        let fwd = yaw_dir(yaw);
        let vdir = yaw_dir(yaw + rng.random_range(-25.0f32..25.0).to_radians());
        let speed = range(rng, self.speed);
        let vz = if grounded_start { 0.0 } else { range(rng, self.rise_vz) };
        let vel = vdir * speed + Vec3A::Z * vz;
        let roof = range(rng, self.roof);
        let ahead = rng.random_range(-25.0f32..45.0);
        let ball = pos + Vec3A::Z * roof + fwd * ahead;
        arena.set_ball_state(ball_at(ball, vel));

        let mut car = CarState::DEFAULT;
        car.phys.pos = pos;
        car.phys.vel = vel;
        car.phys.rot_mat = Mat3A::from_rotation_z(yaw);
        car.boost = range(rng, self.boost);
        if !grounded_start {
            car.has_jumped = true;
            car.has_flipped = false;
            car.has_double_jumped = false;
            car.air_time_since_jump = rng.random_range(0.1f32..0.5);
            car.set_contact_flags(false, [false; 4]);
        }
        arena.set_car_state(dribbler, car.core());

        if n < 2 {
            return;
        }
        let other = 1 - dribbler;
        let s = attack_sign(other); // the other car's attacking direction; its own goal is at -s * BACK_WALL_Y
        let own_goal = Vec3A::new(0.0, -s * BACK_WALL_Y, 0.0);
        let to_own_goal = Vec3A::new(own_goal.x - ball.x, own_goal.y - ball.y, 0.0).normalize_or_zero();
        let d = range(rng, self.defender_dist);
        let placed = vec![pos];
        let dpos = free_spot(rng, &placed, ball, 1200.0, |u| {
            let jitter = (u() - 0.5) * 1.2; // +-34 deg around the line to its own goal (mostly goal-side)
            let (sn, cs) = jitter.sin_cos();
            let dir = Vec3A::new(to_own_goal.x * cs - to_own_goal.y * sn, to_own_goal.x * sn + to_own_goal.y * cs, 0.0);
            ball + dir * d
        });
        let mut def = grounded(Vec3A::new(dpos.x, dpos.y, CAR_REST_HEIGHT), ball - dpos, rng.random_range(0.0f32..100.0));
        def.phys.vel = (ball - dpos).with_z(0.0).normalize_or_zero() * rng.random_range(0.0f32..800.0);
        arena.set_car_state(other, def.core());
    }
}

/// TM8 goalie practice (Necto GoaliePracticeState style): a shot already
/// travelling at a random team's net from 2000-4500 uu out; that team's last
/// car in or near its goal mouth, the others upfield recovering; the
/// shooting team's cars following the ball.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct GoalieShot {
    pub shot_dist: [f32; 2],
    pub shot_speed: [f32; 2],
    pub boost: [f32; 2],
}

impl Default for GoalieShot {
    fn default() -> Self {
        Self { shot_dist: [2000.0, 4500.0], shot_speed: [1400.0, 2600.0], boost: [20.0, 100.0] }
    }
}

impl<SI: SharedInfoRng> StateSetter<SI> for GoalieShot {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        let rng = shared_info.rng();
        let n = arena.num_cars();
        let def = usize::from(rng.random_range(0.0f32..1.0) < 0.5);
        let s = attack_sign(def); // defender attacks +s, defends -s.
        let d = range(rng, self.shot_dist);
        let ball = Vec3A::new(rng.random_range(-2500.0..2500.0), -s * (BACK_WALL_Y - d), rng.random_range(100.0..900.0));
        let target = Vec3A::new(rng.random_range(-850.0..850.0), -s * BACK_WALL_Y, rng.random_range(100.0..550.0));
        let dir = (target - ball).normalize_or_zero();
        let speed = range(rng, self.shot_speed);
        arena.set_ball_state(ball_at(ball, dir * speed + Vec3A::new(0.0, 0.0, 150.0)));
        let mut placed = Vec::new();
        let mut first_def = true;
        for idx in 0..n {
            let (pos, face) = if idx % 2 == def {
                if first_def {
                    first_def = false;
                    let p = Vec3A::new(rng.random_range(-1000.0..1000.0), -s * (BACK_WALL_Y - rng.random_range(150.0..900.0)), CAR_REST_HEIGHT);
                    (p, ball - p)
                } else {
                    let p = free_spot(rng, &placed, ball, 800.0, |u| Vec3A::new((u() - 0.5) * 6000.0, ball.y + s * (500.0 + 3000.0 * u()), CAR_REST_HEIGHT));
                    (p, Vec3A::new(0.0, -s, 0.0))
                }
            } else {
                let p = free_spot(rng, &placed, ball, 500.0, |u| {
                    let back = 700.0 + 2500.0 * u();
                    Vec3A::new(ball.x + (u() - 0.5) * 2000.0, ball.y + s * back, CAR_REST_HEIGHT)
                });
                (p, ball - p)
            };
            let mut car = grounded(pos, face, range(rng, self.boost));
            car.phys.vel = face.normalize_or_zero() * rng.random_range(0.0..1400.0);
            arena.set_car_state(idx, car.core());
            placed.push(pos);
        }
    }
}


/// TM11 defend-carry drill (1v1/2v2/3v3). One team's first car (the carrier, car index `att`)
/// drives a grounded roof carry at the other team's net from 1500-4000 uu out. The defending
/// first car (index 1-att) is goal-side and far (80%) or ball-side behind the play
/// (`ballside_prob`, 20%). In 2v2/3v3 the defender's 2nd car (index 3-att) is rotating
/// back and its 3rd (index 5-att) sits back post. The carrier's mates trail as support.
/// Against a frozen opponent that drives a team, that team carries (the learner always
/// defends). In self-play the carrier team is a fair coin (color symmetric).
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct DefendCarry {
    pub goal_dist: [f32; 2],      // carrier distance to the defended back wall
    pub lateral: [f32; 2],        // carrier x
    pub speed: [f32; 2],          // carrier + ball speed
    pub roof: [f32; 2],           // ball centre height above carrier pos, along up
    pub forward_offset: [f32; 2], // ball offset along travel dir
    pub yaw_deg: f32,             // travel dir = aim dir rotated by U(-yaw, yaw)
    pub def_dist: [f32; 2],       // goal-side defender distance from carrier
    pub def_cone_deg: f32,
    pub ballside_prob: f32,
    pub ballside_dist: [f32; 2],
    pub boost: [f32; 2],
    pub carrier_boost: [f32; 2],
    pub opponent_carries: bool,
}
impl Default for DefendCarry {
    fn default() -> Self {
        Self { goal_dist: [1500.0, 4000.0], lateral: [-2500.0, 2500.0], speed: [700.0, 1400.0],
               roof: [120.0, 140.0], forward_offset: [-15.0, 25.0], yaw_deg: 20.0,
               def_dist: [1200.0, 2600.0], def_cone_deg: 25.0, ballside_prob: 0.2,
               ballside_dist: [700.0, 1600.0], boost: [30.0, 100.0], carrier_boost: [20.0, 70.0],
               opponent_carries: true }
    }
}

/// Carrier team: the frozen opponent's team if it drives one, else a fair coin.
#[must_use]
pub fn carrier_team(opp_team: Option<usize>, coin: f32) -> usize {
    match opp_team { Some(t) if t < 2 => t, _ => usize::from(coin < 0.5) }
}

fn rot_z(v: Vec3A, a: f32) -> Vec3A {
    let (s, c) = a.sin_cos();
    Vec3A::new(v.x * c - v.y * s, v.x * s + v.y * c, 0.0)
}

impl<SI: SharedInfoRng> StateSetter<SI> for DefendCarry {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        let opp = if self.opponent_carries { with_current_opponent(|o| o.map(|(_, t)| t)) } else { None };
        let n = arena.num_cars();
        let rng = shared_info.rng();
        let att = carrier_team(opp, rng.random_range(0.0f32..1.0));
        let def = 1 - att;
        let s = attack_sign(att); // the carrier attacks +s: defended net at y = s*BACK_WALL_Y
        let gd = range(rng, self.goal_dist);
        let cpos = Vec3A::new(range(rng, self.lateral).clamp(-3300.0, 3300.0), s * (BACK_WALL_Y - gd), CAR_REST_HEIGHT);
        let aim = Vec3A::new(rng.random_range(-700.0f32..700.0), s * BACK_WALL_Y, CAR_REST_HEIGHT);
        let to_aim = (aim - cpos).normalize_or_zero();
        let dir = rot_z(to_aim, rng.random_range(-1.0f32..1.0) * self.yaw_deg.to_radians());
        let vel = dir * range(rng, self.speed);
        let ball = cpos + Vec3A::Z * range(rng, self.roof) + dir * range(rng, self.forward_offset);
        arena.set_ball_state(ball_at(ball, vel));
        let mut carrier = grounded(cpos, dir, range(rng, self.carrier_boost));
        carrier.phys.vel = vel;
        arena.set_car_state(att, carrier.core());   // use the same setter call GoalieShot uses
        let mut placed = vec![cpos];
        let ballside = rng.random_range(0.0f32..1.0) < self.ballside_prob;
        let net = Vec3A::new(0.0, s * BACK_WALL_Y, CAR_REST_HEIGHT);
        let base = (net - cpos).normalize_or_zero();
        for idx in 0..n {
            if idx == att { continue; }
            let rng = shared_info.rng();
            let (pos, face, v) = if idx == def {
                if ballside {
                    let perp = Vec3A::new(-dir.y, dir.x, 0.0);
                    let d = range(rng, self.ballside_dist);
                    let side = rng.random_range(-600.0f32..600.0);
                    let p = free_spot(rng, &placed, ball, 500.0, |_| cpos - dir * d + perp * side);
                    (p, dir, dir * rng.random_range(800.0f32..1500.0))
                } else {
                    let (cone, dd) = (self.def_cone_deg.to_radians(), self.def_dist);
                    let p = free_spot(rng, &placed, ball, 900.0, |u| {
                        let mut q = cpos + rot_z(base, (u() * 2.0 - 1.0) * cone) * (dd[0] + (dd[1] - dd[0]) * u());
                        q.y = q.y.clamp(-(BACK_WALL_Y - 250.0), BACK_WALL_Y - 250.0);
                        q
                    });
                    let f = ball - p;
                    (p, f, Vec3A::new(f.x, f.y, 0.0).normalize_or_zero() * rng.random_range(0.0f32..500.0))
                }
            } else if idx % 2 == att % 2 {
                let p = free_spot(rng, &placed, ball, 900.0, |u| Vec3A::new(cpos.x * 0.5 + (u() - 0.5) * 3000.0, cpos.y - s * (1500.0 + 1500.0 * u()), CAR_REST_HEIGHT));
                (p, dir, dir * rng.random_range(500.0f32..1000.0))
            } else if idx / 2 == 1 {
                let p = free_spot(rng, &placed, ball, 700.0, |u| Vec3A::new((u() - 0.5) * 6000.0, cpos.y - s * (800.0 + 1700.0 * u()), CAR_REST_HEIGHT));
                let home = Vec3A::new(0.0, s, 0.0);
                (p, home, home * rng.random_range(800.0f32..1400.0))
            } else {
                let side = if cpos.x >= 0.0 { -1.0 } else { 1.0 };
                let p = free_spot(rng, &placed, ball, 900.0, |u| Vec3A::new(side * (800.0 + 1000.0 * u()), s * (BACK_WALL_Y - 600.0 - 800.0 * u()), CAR_REST_HEIGHT));
                (p, ball - p, Vec3A::ZERO)
            };
            let mut car = grounded(pos, face, range(rng, self.boost));
            car.phys.vel = Vec3A::new(v.x, v.y, 0.0);
            arena.set_car_state(idx, car.core());
            placed.push(pos);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::SmallRng;
    use rlgymppo_utils::rlgym::rocketsim::{CarBodyConfig, GameMode, Team, init_from_default};

    struct Si(SmallRng);
    impl SharedInfoRng for Si {
        type Rng = SmallRng;
        fn rng(&mut self) -> &mut SmallRng {
            &mut self.0
        }
    }

    fn arena(per_team: usize) -> Arena {
        init_from_default(true).unwrap();
        let mut a = Arena::new(GameMode::Soccar);
        for _ in 0..per_team {
            a.add_car(Team::Blue, CarBodyConfig::OCTANE);
            a.add_car(Team::Orange, CarBodyConfig::OCTANE);
        }
        a
    }

    fn check(a: &Arena) {
        let n = a.num_cars();
        for i in 0..n {
            let p = a.get_car_state(i).phys.pos;
            assert!(p.x.abs() <= SIDE_WALL_X && p.y.abs() <= BACK_WALL_Y && p.z >= 0.0 && p.z <= 2044.0, "{p:?}");
        }
    }

    #[test]
    fn team_drills_place_every_car_in_bounds_and_apart() {
        let mut si = Si(SmallRng::seed_from_u64(3));
        for per_team in 1..=3 {
            let mut a = arena(per_team);
            let mut close = 0usize;
            let mut total = 0usize;
            for _ in 0..300 {
                for k in 0..4 {
                    match k {
                        0 => TeamPlay::default().apply(&mut a, &mut si),
                        1 => AerialPass::default().apply(&mut a, &mut si),
                        2 => BackboardDoubleTap::default().apply(&mut a, &mut si),
                        _ => {
                            a.reset_to_random_kickoff(None);
                            place_support_cars(&mut a, &mut si.0, 2);
                        }
                    }
                    check(&a);
                    let n = a.num_cars();
                    for i in 0..n {
                        for j in 0..i {
                            total += 1;
                            let d = a.get_car_state(i).phys.pos.distance(a.get_car_state(j).phys.pos);
                            if d < MIN_CAR_GAP - 1.0 {
                                close += 1;
                            }
                        }
                    }
                }
            }
            assert!(close * 100 <= total.max(1), "{close} of {total} pairs closer than the gap ({per_team} per team)");
        }
    }

    #[test]
    fn aerial_pass_receiver_is_a_teammate_in_front_of_goal() {
        let mut si = Si(SmallRng::seed_from_u64(5));
        let mut a = arena(2);
        for _ in 0..200 {
            AerialPass::default().apply(&mut a, &mut si);
            let ball = a.get_ball_state().phys.pos;
            // The airborne car is the passer (car 0 or 1); its teammate is car passer+2.
            let passer = (0..2).find(|&i| a.get_car_state(i).phys.pos.z > 100.0).expect("airborne passer");
            let s = attack_sign(passer);
            let recv = a.get_car_state(passer + 2).phys.pos;
            assert!(s * recv.y > s * ball.y, "receiver ahead of the ball: {recv:?} ball {ball:?}");
        }
    }


    #[test]
    fn chain_dash_cars_fall_toward_the_ball_with_their_flip() {
        let mut si = Si(SmallRng::seed_from_u64(17));
        let (mut cars, mut empty) = (0usize, 0usize);
        for per_team in 1..=3 {
            let mut a = arena(per_team);
            for _ in 0..200 {
                ChainDash::default().apply(&mut a, &mut si);
                check(&a);
                let ball = a.get_ball_state().phys.pos;
                for i in 0..a.num_cars() {
                    let c = a.get_car_state(i);
                    let to_ball = (ball - c.phys.pos).truncate().normalize_or_zero();
                    let speed = c.phys.vel.length();
                    assert!((50.0..=350.0).contains(&c.phys.pos.z), "{:?}", c.phys.pos);
                    assert!((600.0..=2000.0).contains(&speed), "{speed}");
                    assert!(c.phys.vel.truncate().normalize_or_zero().dot(to_ball) > 0.9, "not toward the ball");
                    assert!(!c.has_jumped && !c.has_flipped && !c.is_on_ground());
                    cars += 1;
                    empty += usize::from(c.boost == 0.0);
                }
            }
        }
        let frac = empty as f32 / cars as f32;
        assert!((0.6..0.8).contains(&frac), "zero-boost share {frac}");
    }

    #[test]
    fn defend_carry_in_bounds_apart() {
        let mut si = Si(SmallRng::seed_from_u64(11));
        let roof = DefendCarry::default().roof;
        for per_team in 1..=3 {
            let mut a = arena(per_team);
            let mut close = 0usize;
            let mut total = 0usize;
            for _ in 0..2000 {
                DefendCarry::default().apply(&mut a, &mut si);
                check(&a);
                let n = a.num_cars();
                for i in 0..n {
                    let p = a.get_car_state(i).phys.pos;
                    assert!((p.z - CAR_REST_HEIGHT).abs() < 1e-3, "car {i} z={}", p.z);
                    for j in 0..i {
                        total += 1;
                        let d = a.get_car_state(i).phys.pos.distance(a.get_car_state(j).phys.pos);
                        if d < MIN_CAR_GAP - 1.0 {
                            close += 1;
                        }
                    }
                }
                let ball = a.get_ball_state().phys.pos;
                // Carrier is car 0 or 1: the one with the ball on its roof.
                let att = (0..n)
                    .min_by(|i, j| {
                        let di = a.get_car_state(*i).phys.pos.distance(ball);
                        let dj = a.get_car_state(*j).phys.pos.distance(ball);
                        di.partial_cmp(&dj).unwrap()
                    })
                    .unwrap();
                assert!(att < 2, "carrier should be first car of a team, got {att}");
                let c = a.get_car_state(att).phys.pos;
                let dz = ball.z - c.z;
                let planar = ((ball.x - c.x).powi(2) + (ball.y - c.y).powi(2)).sqrt();
                assert!(dz >= roof[0] - 1e-2 && dz <= roof[1] + 1e-2, "roof dz={dz} band={roof:?}");
                assert!(planar <= 25.0 + 1e-2, "planar offset {planar}");
            }
            assert!(close * 100 <= total.max(1), "{close} of {total} pairs closer than the gap ({per_team} per team)");
        }
    }

    #[test]
    fn defend_carry_geometry() {
        let mut si = Si(SmallRng::seed_from_u64(13));
        let mut s = DefendCarry { opponent_carries: false, ..DefendCarry::default() };
        for per_team in 1..=3 {
            let mut a = arena(per_team);
            let mut goalside = 0usize;
            let n = 3000usize;
            for _ in 0..n {
                s.apply(&mut a, &mut si);
                let ball = a.get_ball_state().phys.pos;
                let att = (0..a.num_cars()).min_by(|i, j| {
                    a.get_car_state(*i).phys.pos.distance(ball).partial_cmp(&a.get_car_state(*j).phys.pos.distance(ball)).unwrap()
                }).unwrap();
                let def = 1 - att;
                let sgn = attack_sign(att);
                let cy = a.get_car_state(att).phys.pos.y;
                let gd = BACK_WALL_Y - sgn * cy;
                assert!((1500.0..=4000.0).contains(&gd), "carrier dist to wall {gd}");
                let dpos = a.get_car_state(def).phys.pos;
                if sgn * (dpos.y - cy) > 0.0 {
                    goalside += 1;
                }
                assert!(dpos.distance(ball) >= 500.0 - 1e-2, "defender-ball {}", dpos.distance(ball));
                if per_team >= 2 {
                    let d2 = a.get_car_state(3 - att).phys.pos;
                    assert!(sgn * (d2.y - cy) < 0.0, "2nd defender not upfield: d2={d2:?} cy={cy} s={sgn}");
                }
                if per_team >= 3 {
                    let d3 = a.get_car_state(5 - att).phys.pos;
                    assert!(sgn * d3.y > BACK_WALL_Y - 1500.0, "3rd defender y {:?} s={sgn}", d3.y);
                }
            }
            let frac = goalside as f32 / n as f32;
            assert!((0.75..=0.85).contains(&frac), "goalside share {frac} ({per_team}v{per_team})");
        }
    }

    #[test]
    fn defend_carry_color_symmetry() {
        let mut si = Si(SmallRng::seed_from_u64(17));
        let mut s = DefendCarry { opponent_carries: false, ..DefendCarry::default() };
        let mut a = arena(2);
        let mut blue = 0usize;
        let n = 4000usize;
        let mut sy = [0.0f64; 2];
        let mut ax = [0.0f64; 2];
        let mut cnt = [0usize; 2];
        for _ in 0..n {
            s.apply(&mut a, &mut si);
            let ball = a.get_ball_state().phys.pos;
            let att = (0..a.num_cars()).min_by(|i, j| {
                a.get_car_state(*i).phys.pos.distance(ball).partial_cmp(&a.get_car_state(*j).phys.pos.distance(ball)).unwrap()
            }).unwrap();
            let sgn = attack_sign(att) as f64;
            let p = a.get_car_state(att).phys.pos;
            if att % 2 == 0 {
                blue += 1;
            }
            let t = att % 2;
            sy[t] += sgn * p.y as f64;
            ax[t] += p.x.abs() as f64;
            cnt[t] += 1;
        }
        let frac = blue as f64 / n as f64;
        assert!((0.47..=0.53).contains(&frac), "blue-carrier share {frac}");
        let msy0 = sy[0] / cnt[0] as f64;
        let msy1 = sy[1] / cnt[1] as f64;
        let mx0 = ax[0] / cnt[0] as f64;
        let mx1 = ax[1] / cnt[1] as f64;
        assert!((msy0 - msy1).abs() < 80.0, "mean s*y blue {msy0} orange {msy1}");
        assert!((mx0 - mx1).abs() < 80.0, "mean |x| blue {mx0} orange {mx1}");
    }

    #[test]
    fn carrier_team_follows_opponent() {
        assert_eq!(carrier_team(Some(1), 0.0), 1);
        assert_eq!(carrier_team(Some(0), 0.9), 0);
        assert_eq!(carrier_team(None, 0.2), 1);
        assert_eq!(carrier_team(None, 0.7), 0);
    }

    #[test]
    fn defend_carry_ball_rests_on_roof() {
        let mut si = Si(SmallRng::seed_from_u64(19));
        let mut s = DefendCarry::default();
        let mut a = arena(2);
        let mut ok = 0usize;
        let n = 200usize;
        for _ in 0..n {
            s.apply(&mut a, &mut si);
            let ball0 = a.get_ball_state().phys.pos;
            let att = (0..a.num_cars()).min_by(|i, j| {
                a.get_car_state(*i).phys.pos.distance(ball0).partial_cmp(&a.get_car_state(*j).phys.pos.distance(ball0)).unwrap()
            }).unwrap();
            for _ in 0..4 {
                let _ = a.step_tick();
            }
            let car = a.get_car_state(att);
            let ball = a.get_ball_state();
            let rel = ball.phys.pos - car.phys.pos;
            let up = car.phys.rot_mat.z_axis;
            let along = rel.dot(up);
            let planar = (rel - up * along).length();
            let rel_speed = (ball.phys.vel - car.phys.vel).length();
            let still = (95.0..=175.0).contains(&along) && planar <= 160.0 && rel_speed <= 500.0;
            if still && ball.phys.vel.z.abs() < 400.0 {
                ok += 1;
            }
        }
        assert!(ok * 10 >= n * 9, "on roof after 4 ticks: {ok}/{n}");
    }
}

/// V2 chain-dash practice (Opti `Chaindash` state, `mybots_statesets.py:531`): every car 50-350 uu up, upright,
/// moving 600-2000 uu/s toward the ball (+-25 deg), flip kept (not jumped), 70% of cars with 0 boost; the ball
/// rolling on the floor somewhere in the field. Falling cars can dodge just before landing (a wavedash) and keep
/// going. Positions use [`free_spot`]; the kickoff reset clears every other car field first.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ChainDash {
    pub height: [f32; 2],
    pub speed: [f32; 2],
    pub zero_boost: f32,
    pub boost: [f32; 2],
    pub ball_dist: [f32; 2],
    /// V2e: `air` (V2 default: falling 50-350 uu), `ground` (grounded, speed / boost centred by a triangular draw),
    /// `mixed` (half grounded, half the V2 falling start), `mid_chain` (low, 15-45 uu, tilted onto 2 wheels, flip
    /// re-armed: `has_jumped = false`).
    pub variant: String,
}

impl Default for ChainDash {
    fn default() -> Self {
        Self {
            height: [50.0, 350.0],
            speed: [600.0, 2000.0],
            zero_boost: 0.7,
            boost: [10.0, 100.0],
            ball_dist: [800.0, 4000.0],
            variant: "air".to_string(),
        }
    }
}

/// Triangular draw on `[lo, hi]` (two uniform draws averaged): centred, unlike a uniform draw.
fn triangular(rng: &mut impl RngExt, r: [f32; 2]) -> f32 {
    0.5 * (rng.random_range(r[0]..=r[1]) + rng.random_range(r[0]..=r[1]))
}

impl<SI: SharedInfoRng> StateSetter<SI> for ChainDash {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        let rng = shared_info.rng();
        let ball = Vec3A::new(rng.random_range(-3000.0..3000.0), rng.random_range(-4000.0..4000.0), 93.0);
        let roll = Vec3A::new(rng.random_range(-400.0..400.0), rng.random_range(-400.0..400.0), 0.0);
        arena.set_ball_state(ball_at(ball, roll));
        let mut placed = Vec::new();
        for idx in 0..arena.num_cars() {
            let (lo, hi) = (self.ball_dist[0], self.ball_dist[1]);
            let mut pos = free_spot(rng, &placed, ball, lo, |u| {
                let a = u() * std::f32::consts::TAU;
                let d = lo + (hi - lo) * u();
                Vec3A::new(ball.x + d * a.cos(), ball.y + d * a.sin(), CAR_REST_HEIGHT)
            });
            let ground = match self.variant.as_str() {
                "ground" => true,
                "mixed" => rng.random_range(0.0f32..1.0) < 0.5,
                _ => false,
            };
            let mid = self.variant == "mid_chain";
            pos.z = if ground {
                CAR_REST_HEIGHT
            } else if mid {
                rng.random_range(15.0f32..45.0)
            } else {
                range(rng, self.height)
            };
            let to_ball = Vec3A::new(ball.x - pos.x, ball.y - pos.y, 0.0).normalize_or_zero();
            let turn = rng.random_range(-25.0f32..25.0).to_radians();
            let dir = Vec3A::new(to_ball.x * turn.cos() - to_ball.y * turn.sin(), to_ball.x * turn.sin() + to_ball.y * turn.cos(), 0.0);
            let boost = if ground || mid {
                triangular(rng, self.boost)
            } else if rng.random_range(0.0f32..1.0) < self.zero_boost {
                0.0
            } else {
                range(rng, self.boost)
            };
            let mut car = grounded(pos, dir, boost);
            car.phys.pos = pos;
            car.phys.vel = dir * if ground || mid { triangular(rng, self.speed) } else { range(rng, self.speed) };
            if mid {
                // rocked onto 2 wheels: roll 12-22 deg, flip available
                let roll = rng.random_range(12.0f32..22.0).to_radians() * if rng.random_range(0.0f32..1.0) < 0.5 { 1.0 } else { -1.0 };
                car.phys.rot_mat *= Mat3A::from_rotation_x(roll);
                car.has_jumped = false;
            }
            if !ground {
                car.set_contact_flags(false, [false; 4]);
            }
            if mid {
                arena.set_car_state_full(idx, car);
            } else {
                arena.set_car_state(idx, car.core());
            }
            placed.push(pos);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// V2c start states (DESIGN §3.2). All three place cars 0 (blue) and 1 (orange); `SetterKind::two_car_only` moves
// cars 2.. to support spots in 2v2 / 3v3.

fn yaw_dir(a: f32) -> Vec3A {
    Vec3A::new(a.cos(), a.sin(), 0.0)
}

/// Gene's "slow to change direction" drill: each contest car on the ground, slow (0-500 uu/s along its nose), the
/// ball at a clock bearing relative to the nose (9/3 o'clock 25%, 10/2 30%, 8/4 25%, 6 20%; +-10 deg jitter),
/// 600-2200 uu away, so the goal direction is random relative to the car. Boost 0 half the time, else 10-60.
/// Orange races for the same ball 70% of the time (its own angled start, distance within +-300 uu of blue's),
/// else it starts 3000-5000 uu away (free ball). Ball on the ground 80% (rolling 0-300), bouncing 20%.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct AngledSlowStart {
    pub ball_dist: [f32; 2],
    pub speed: [f32; 2],
    pub race: f32,
}

impl Default for AngledSlowStart {
    fn default() -> Self {
        Self { ball_dist: [600.0, 2200.0], speed: [0.0, 500.0], race: 0.7 }
    }
}

/// Bearing of the ball relative to the car's nose (radians, + = to the left), from the clock buckets.
fn clock_bearing(rng: &mut impl RngExt) -> f32 {
    let u = rng.random_range(0.0f32..1.0);
    let deg = if u < 0.25 { 90.0 } else if u < 0.55 { 60.0 } else if u < 0.80 { 120.0 } else { 180.0 };
    let side = if rng.random_range(0.0f32..1.0) < 0.5 { 1.0 } else { -1.0 };
    (side * deg + rng.random_range(-10.0f32..10.0)).to_radians()
}

fn slow_boost(rng: &mut impl RngExt) -> f32 {
    if rng.random_range(0.0f32..1.0) < 0.5 { 0.0 } else { rng.random_range(10.0f32..60.0) }
}

impl<SI: SharedInfoRng> StateSetter<SI> for AngledSlowStart {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        let rng = shared_info.rng();
        let bounce = rng.random_range(0.0f32..1.0) < 0.2;
        let ball = Vec3A::new(
            rng.random_range(-2500.0..2500.0),
            rng.random_range(-3200.0..3200.0),
            if bounce { rng.random_range(150.0..500.0) } else { 93.0 },
        );
        let roll = yaw_dir(rng.random_range(0.0..std::f32::consts::TAU)) * rng.random_range(0.0..300.0);
        arena.set_ball_state(ball_at(ball, roll));
        let d0 = range(rng, self.ball_dist);
        let race = rng.random_range(0.0f32..1.0) < self.race;
        let mut placed = Vec::new();
        for idx in 0..arena.num_cars().min(2) {
            let (lo, hi, far) = if idx == 0 || race {
                let d = if idx == 0 { d0 } else { (d0 + rng.random_range(-300.0..300.0)).clamp(self.ball_dist[0], self.ball_dist[1]) };
                (d, d, false)
            } else {
                (3000.0, 5000.0, true)
            };
            let pos = free_spot(rng, &placed, ball, lo.min(600.0), |u| {
                let a = u() * std::f32::consts::TAU;
                let d = lo + (hi - lo) * u();
                Vec3A::new(ball.x + d * a.cos(), ball.y + d * a.sin(), CAR_REST_HEIGHT)
            });
            let to_ball = (ball - pos).truncate();
            let to_ball_yaw = to_ball.y.atan2(to_ball.x);
            // nose such that the ball sits at the bearing: to_ball_yaw = nose_yaw + bearing
            let nose = if far { rng.random_range(0.0..std::f32::consts::TAU) } else { to_ball_yaw - clock_bearing(rng) };
            let mut car = grounded(pos, yaw_dir(nose), slow_boost(rng));
            car.phys.vel = yaw_dir(nose) * range(rng, self.speed);
            arena.set_car_state(idx, car.core());
            placed.push(pos);
        }
    }
}

/// Recovery drill (Opti `RecoverySetter`-like): cars 0 and 1 within 2500 uu of the ball, 50-600 uu up, random
/// orientation (pitch +-90 deg, any yaw / roll), velocity +-1500 per axis (z +-500), angular velocity +-4 rad/s,
/// boost 0 half the time. They must land wheels-down and get back into play.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Recovery {
    pub ball_dist: [f32; 2],
    pub height: [f32; 2],
}

impl Default for Recovery {
    fn default() -> Self {
        Self { ball_dist: [500.0, 2500.0], height: [50.0, 600.0] }
    }
}

impl<SI: SharedInfoRng> StateSetter<SI> for Recovery {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        let rng = shared_info.rng();
        let ball = Vec3A::new(rng.random_range(-3000.0..3000.0), rng.random_range(-3800.0..3800.0), rng.random_range(93.0..400.0));
        let bv = yaw_dir(rng.random_range(0.0..std::f32::consts::TAU)) * rng.random_range(0.0..800.0);
        arena.set_ball_state(ball_at(ball, bv));
        let mut placed = Vec::new();
        let pi = std::f32::consts::PI;
        for idx in 0..arena.num_cars().min(2) {
            let (lo, hi) = (self.ball_dist[0], self.ball_dist[1]);
            let mut pos = free_spot(rng, &placed, ball, lo, |u| {
                let a = u() * std::f32::consts::TAU;
                let d = lo + (hi - lo) * u();
                Vec3A::new(ball.x + d * a.cos(), ball.y + d * a.sin(), CAR_REST_HEIGHT)
            });
            pos.z = range(rng, self.height);
            let rot = Mat3A::from_rotation_z(rng.random_range(-pi..pi))
                * Mat3A::from_rotation_y(rng.random_range(-pi / 2.0..pi / 2.0))
                * Mat3A::from_rotation_x(rng.random_range(-pi..pi));
            let mut car = grounded(pos, Vec3A::X, slow_boost(rng));
            car.boost = if rng.random_range(0.0f32..1.0) < 0.5 { 0.0 } else { rng.random_range(10.0f32..100.0) };
            car.phys.pos = pos;
            car.phys.rot_mat = rot;
            car.phys.vel = Vec3A::new(rng.random_range(-1500.0..1500.0), rng.random_range(-1500.0..1500.0), rng.random_range(-500.0..500.0));
            car.phys.ang_vel = Vec3A::new(rng.random_range(-4.0..4.0), rng.random_range(-4.0..4.0), rng.random_range(-4.0..4.0));
            car.set_contact_flags(false, [false; 4]);
            arena.set_car_state(idx, car.core());
            placed.push(pos);
        }
    }
}

/// Demo-chase drill: one car (random team) slow on the ground (0-600 uu/s), an opponent 900-2500 uu away at a
/// random bearing driving 1000-1800 uu/s on the ground; 50% the opponent is dribbling (the ball rolls just ahead of
/// its nose at its speed: attack the carrier), else the ball is >2500 uu from both. Boost 20-100 for both.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct DemoChase {
    pub dist: [f32; 2],
    pub target_speed: [f32; 2],
    pub carry: f32,
}

impl Default for DemoChase {
    fn default() -> Self {
        Self { dist: [900.0, 2500.0], target_speed: [1000.0, 1800.0], carry: 0.5 }
    }
}

impl<SI: SharedInfoRng> StateSetter<SI> for DemoChase {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        if arena.num_cars() < 2 {
            return;
        }
        let rng = shared_info.rng();
        let chaser = usize::from(rng.random_range(0.0f32..1.0) < 0.5);
        let target = 1 - chaser;
        let cpos = clamp_field(Vec3A::new(rng.random_range(-3000.0..3000.0), rng.random_range(-3500.0..3500.0), CAR_REST_HEIGHT));
        let tpos = free_spot(rng, &[cpos], Vec3A::new(0.0, 0.0, -10_000.0), 0.0, |u| {
            let a = u() * std::f32::consts::TAU;
            let d = 900.0 + 1600.0 * u();
            Vec3A::new(cpos.x + d * a.cos(), cpos.y + d * a.sin(), CAR_REST_HEIGHT)
        });
        let tdir = yaw_dir(rng.random_range(0.0..std::f32::consts::TAU));
        let tspeed = range(rng, self.target_speed);
        let carry = rng.random_range(0.0f32..1.0) < self.carry;
        let ball = if carry {
            clamp_field(tpos + tdir * 160.0)
        } else {
            // a spot at least 2500 uu from both cars (30 tries, then the last draw)
            let mut b = Vec3A::ZERO;
            for _ in 0..30 {
                b = Vec3A::new(rng.random_range(-3500.0..3500.0), rng.random_range(-4300.0..4300.0), 93.0);
                if b.distance(cpos) > 2500.0 && b.distance(tpos) > 2500.0 {
                    break;
                }
            }
            b
        };
        let bvel = if carry { tdir * tspeed } else { Vec3A::ZERO };
        arena.set_ball_state(ball_at(Vec3A::new(ball.x, ball.y, 93.0), bvel));
        let cface = yaw_dir(rng.random_range(0.0..std::f32::consts::TAU));
        let mut c = grounded(cpos, cface, rng.random_range(20.0f32..100.0));
        c.phys.vel = cface * rng.random_range(0.0..600.0);
        let mut t = grounded(tpos, tdir, rng.random_range(20.0f32..100.0));
        t.phys.vel = tdir * tspeed;
        arena.set_car_state(chaser, c.core());
        arena.set_car_state(target, t.core());
    }
}

/// V2d `low_air_turn` (Gene t452u / t456u): the contest car 50-200 uu up with its flip kept, nose facing away from or
/// across where it must go (ball bearing from the nose: 35% 90 deg, 35% 135-180 deg, 30% 60 deg, +-10 deg, either side),
/// 300-1500 uu/s along the nose, pitch +-20 deg, roll +-25 deg, boost 0 for 60% else 10-50; the ball 1200-3500 uu away,
/// rolling 0-400 (20% bouncing). The other car races (own angled ground start within +-300 uu) 60%, else starts 3500-5000 uu
/// away. A wavedash chain out of the landing is the fastest way to redirect.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct LowAirTurn {
    pub ball_dist: [f32; 2],
    pub height: [f32; 2],
    pub speed: [f32; 2],
    pub race: f32,
}

impl Default for LowAirTurn {
    fn default() -> Self {
        Self { ball_dist: [1200.0, 3500.0], height: [50.0, 200.0], speed: [300.0, 1500.0], race: 0.6 }
    }
}

/// Ball bearing for `low_air_turn`: 35% side (90 deg), 35% behind (135-180 deg), 30% 60 deg; either side, +-10 deg.
fn turn_bearing(rng: &mut impl RngExt) -> f32 {
    let u = rng.random_range(0.0f32..1.0);
    let deg = if u < 0.35 { 90.0 } else if u < 0.70 { rng.random_range(135.0f32..180.0) } else { 60.0 };
    let side = if rng.random_range(0.0f32..1.0) < 0.5 { 1.0 } else { -1.0 };
    (side * deg + rng.random_range(-10.0f32..10.0)).to_radians()
}

impl<SI: SharedInfoRng> StateSetter<SI> for LowAirTurn {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        let rng = shared_info.rng();
        let bounce = rng.random_range(0.0f32..1.0) < 0.2;
        let ball = Vec3A::new(
            rng.random_range(-2500.0..2500.0),
            rng.random_range(-3200.0..3200.0),
            if bounce { rng.random_range(150.0..400.0) } else { 93.0 },
        );
        let roll = yaw_dir(rng.random_range(0.0..std::f32::consts::TAU)) * rng.random_range(0.0..400.0);
        arena.set_ball_state(ball_at(ball, roll));
        let d0 = range(rng, self.ball_dist);
        let race = rng.random_range(0.0f32..1.0) < self.race;
        let mut placed = Vec::new();
        for idx in 0..arena.num_cars().min(2) {
            if idx == 0 {
                let mut pos = free_spot(rng, &placed, ball, 600.0, |u| {
                    let a = u() * std::f32::consts::TAU;
                    Vec3A::new(ball.x + d0 * a.cos(), ball.y + d0 * a.sin(), CAR_REST_HEIGHT)
                });
                pos.z = range(rng, self.height);
                let to_ball = (ball - pos).truncate();
                let nose = to_ball.y.atan2(to_ball.x) - turn_bearing(rng);
                let dir = yaw_dir(nose);
                let rot = Mat3A::from_rotation_z(nose)
                    * Mat3A::from_rotation_y(rng.random_range(-20.0f32..20.0).to_radians())
                    * Mat3A::from_rotation_x(rng.random_range(-25.0f32..25.0).to_radians());
                let mut car = grounded(pos, dir, 0.0);
                car.boost = if rng.random_range(0.0f32..1.0) < 0.6 { 0.0 } else { rng.random_range(10.0f32..50.0) };
                car.phys.pos = pos;
                car.phys.rot_mat = rot;
                car.phys.vel = dir * range(rng, self.speed);
                car.set_contact_flags(false, [false; 4]);
                arena.set_car_state(idx, car.core());
                placed.push(pos);
            } else {
                let (lo, hi, far) = if race {
                    let d = (d0 + rng.random_range(-300.0..300.0)).clamp(self.ball_dist[0], self.ball_dist[1]);
                    (d, d, false)
                } else {
                    (3500.0, 5000.0, true)
                };
                let pos = free_spot(rng, &placed, ball, 600.0, |u| {
                    let a = u() * std::f32::consts::TAU;
                    let d = lo + (hi - lo) * u();
                    Vec3A::new(ball.x + d * a.cos(), ball.y + d * a.sin(), CAR_REST_HEIGHT)
                });
                let to_ball = (ball - pos).truncate();
                let nose = if far { rng.random_range(0.0..std::f32::consts::TAU) } else { to_ball.y.atan2(to_ball.x) - clock_bearing(rng) };
                let mut car = grounded(pos, yaw_dir(nose), slow_boost(rng));
                car.phys.vel = yaw_dir(nose) * rng.random_range(0.0f32..500.0);
                arena.set_car_state(idx, car.core());
                placed.push(pos);
            }
        }
    }
}

/// V2d `low_boost_live` (Gene t457u point 3): a live ball nobody can boost for. Both cars on the ground with 0-20 boost,
/// 300-1800 uu/s toward the ball (+-60 deg), 1500-3500 uu from it (the second car within +-400 uu of the first's distance, so
/// it is a race), ball loose at 0-1200 uu/s on the ground. Wavedash chains and flips decide who gets there.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct LowBoostLive {
    pub dist: [f32; 2],
    pub speed: [f32; 2],
    pub ball_speed: [f32; 2],
    pub boost: [f32; 2],
}

impl Default for LowBoostLive {
    fn default() -> Self {
        Self { dist: [1500.0, 3500.0], speed: [300.0, 1800.0], ball_speed: [0.0, 1200.0], boost: [0.0, 20.0] }
    }
}

impl<SI: SharedInfoRng> StateSetter<SI> for LowBoostLive {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        let rng = shared_info.rng();
        let ball = Vec3A::new(rng.random_range(-2500.0..2500.0), rng.random_range(-3500.0..3500.0), 93.0);
        let bvel = yaw_dir(rng.random_range(0.0..std::f32::consts::TAU)) * range(rng, self.ball_speed);
        arena.set_ball_state(ball_at(ball, bvel));
        let d0 = range(rng, self.dist);
        let mut placed = Vec::new();
        for idx in 0..arena.num_cars().min(2) {
            let d = if idx == 0 { d0 } else { (d0 + rng.random_range(-400.0..400.0)).clamp(self.dist[0], self.dist[1]) };
            let pos = free_spot(rng, &placed, ball, 600.0, |u| {
                let a = u() * std::f32::consts::TAU;
                Vec3A::new(ball.x + d * a.cos(), ball.y + d * a.sin(), CAR_REST_HEIGHT)
            });
            let to_ball = (ball - pos).truncate();
            let nose = to_ball.y.atan2(to_ball.x) + rng.random_range(-60.0f32..60.0).to_radians();
            let mut car = grounded(pos, yaw_dir(nose), range(rng, self.boost));
            car.phys.vel = yaw_dir(nose) * range(rng, self.speed);
            arena.set_car_state(idx, car.core());
            placed.push(pos);
        }
    }
}

/// V2e `two_v_one`: a 2v1 attack in the attacking third. The attacking team (random) has its ball carrier 800-2500 uu
/// from the opponents' goal at 400-1600 uu/s toward it, its teammate 800-1800 uu beside / behind (a pass option). The
/// defending team has one defender goal-side of the ball; its second car (2v2 / 3v3) is back in the other half, out of the
/// play, so it is 2v1 at the net. In 1v1 this is a plain 1v1 attack.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct TwoVOne {
    pub ball_goal_dist: [f32; 2],
    pub carrier_speed: [f32; 2],
    pub boost: [f32; 2],
}

impl Default for TwoVOne {
    fn default() -> Self {
        Self { ball_goal_dist: [1000.0, 2800.0], carrier_speed: [400.0, 1600.0], boost: [0.0, 50.0] }
    }
}

impl<SI: SharedInfoRng> StateSetter<SI> for TwoVOne {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        let rng = shared_info.rng();
        let atk_even = rng.random_range(0..2u32) == 0;
        // attack sign of the attackers: blue (+y) or orange (-y)
        let s = if atk_even { 1.0 } else { -1.0 };
        let goal = Vec3A::new(0.0, s * BACK_WALL_Y, 0.0);
        let bd = range(rng, self.ball_goal_dist);
        let bx = rng.random_range(-1800.0..1800.0);
        let ball = clamp_field(Vec3A::new(bx, s * (BACK_WALL_Y - bd), 93.0));
        let d = goal - ball;
        let to_goal = Vec3A::new(d.x, d.y, 0.0).normalize_or_zero();
        arena.set_ball_state(ball_at(ball, to_goal * rng.random_range(0.0..600.0)));
        let mut placed = Vec::new();
        let (mut atk_n, mut def_n) = (0, 0);
        for idx in 0..arena.num_cars() {
            let is_atk = (idx % 2 == 0) == atk_even;
            let role = if is_atk { atk_n } else { def_n };
            if is_atk { atk_n += 1 } else { def_n += 1 };
            let pos = free_spot(rng, &placed, ball, 500.0, |u| match (is_atk, role) {
                (true, 0) => ball - to_goal * (250.0 + 500.0 * u()),
                (true, _) => {
                    let side = if u() < 0.5 { -1.0 } else { 1.0 };
                    ball - to_goal * (800.0 + 1000.0 * u()) + Vec3A::new(side * (700.0 + 1100.0 * u()), 0.0, 0.0)
                }
                (false, 0) => ball + to_goal * (300.0 + 900.0 * u()) + Vec3A::new((u() - 0.5) * 800.0, 0.0, 0.0),
                _ => Vec3A::new((u() - 0.5) * 6000.0, -s * (1500.0 + 2500.0 * u()), CAR_REST_HEIGHT),
            });
            let speed = if is_atk || role == 0 {
                triangular(rng, self.carrier_speed)
            } else {
                rng.random_range(0.0..600.0)
            };
            let boost = triangular(rng, self.boost);
            let mut car = grounded(pos, ball - pos, boost);
            let nose = car.phys.rot_mat.col(0);
            car.phys.vel = nose * speed;
            arena.set_car_state(idx, car.core());
            placed.push(pos);
        }
    }
}

#[cfg(test)]
mod v2c_setter_tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::SmallRng;
    use rlgymppo_utils::rlgym::rocketsim::{CarBodyConfig, GameMode, Team, init_from_default};

    struct Si(SmallRng);
    impl SharedInfoRng for Si {
        type Rng = SmallRng;
        fn rng(&mut self) -> &mut SmallRng {
            &mut self.0
        }
    }

    fn arena(per_team: usize) -> Arena {
        init_from_default(true).unwrap();
        let mut a = Arena::new(GameMode::Soccar);
        for _ in 0..per_team {
            a.add_car(Team::Blue, CarBodyConfig::OCTANE);
            a.add_car(Team::Orange, CarBodyConfig::OCTANE);
        }
        a
    }

    fn in_bounds(a: &Arena) {
        for i in 0..a.num_cars() {
            let p = a.get_car_state(i).phys.pos;
            assert!(p.x.abs() <= SIDE_WALL_X && p.y.abs() <= BACK_WALL_Y && p.z >= 0.0 && p.z <= 2044.0, "{p:?}");
        }
        let b = a.get_ball_state().phys.pos;
        assert!(b.x.abs() <= SIDE_WALL_X && b.y.abs() <= BACK_WALL_Y, "ball {b:?}");
    }

    #[test]
    fn angled_slow_start_bearings_speed_and_spacing() {
        let mut si = Si(SmallRng::seed_from_u64(21));
        let mut a = arena(1);
        let mut buckets = [0usize; 4]; // |bearing| ~90, ~60, ~120, ~180
        for _ in 0..800 {
            AngledSlowStart::default().apply(&mut a, &mut si);
            in_bounds(&a);
            let ball = a.get_ball_state().phys.pos;
            let c = a.get_car_state(0);
            let speed = c.phys.vel.length();
            assert!(speed <= 500.5, "{speed}");
            let to_ball = (ball - c.phys.pos).truncate();
            let d = to_ball.length();
            assert!((590.0..=2210.0).contains(&d), "{d}");
            let fwd = c.phys.rot_mat.x_axis.truncate();
            let bearing = (fwd.perp_dot(to_ball)).atan2(fwd.dot(to_ball)).to_degrees().abs();
            let k = if bearing < 75.0 { 1 } else if bearing < 105.0 { 0 } else if bearing < 150.0 { 2 } else { 3 };
            buckets[k] += 1;
            assert!(a.get_car_state(0).phys.pos.distance(a.get_car_state(1).phys.pos) >= MIN_CAR_GAP - 1.0);
        }
        // expected shares 0.25 / 0.30 / 0.25 / 0.20 (clamping can move a few)
        for (k, want) in [0.25f32, 0.30, 0.25, 0.20].iter().enumerate() {
            let got = buckets[k] as f32 / 800.0;
            assert!((got - want).abs() < 0.07, "bucket {k}: {got} vs {want} ({buckets:?})");
        }
    }

    #[test]
    fn recovery_cars_airborne_tumbling_near_ball() {
        let mut si = Si(SmallRng::seed_from_u64(22));
        for per_team in 1..=3 {
            let mut a = arena(per_team);
            for _ in 0..200 {
                Recovery::default().apply(&mut a, &mut si);
                in_bounds(&a);
                for i in 0..2 {
                    let c = a.get_car_state(i);
                    assert!((50.0..=600.0).contains(&c.phys.pos.z), "{:?}", c.phys.pos);
                    let m = c.phys.rot_mat;
                    assert!((m.determinant() - 1.0).abs() < 1e-3, "proper rotation");
                    assert!(!c.is_on_ground());
                }
            }
        }
    }

    #[test]
    fn demo_chase_target_fast_chaser_slow() {
        let mut si = Si(SmallRng::seed_from_u64(23));
        let mut a = arena(1);
        let mut carries = 0;
        for _ in 0..400 {
            DemoChase::default().apply(&mut a, &mut si);
            in_bounds(&a);
            let (s0, s1) = (a.get_car_state(0).phys.vel.length(), a.get_car_state(1).phys.vel.length());
            let (slow, fast) = if s0 < s1 { (s0, s1) } else { (s1, s0) };
            assert!(slow <= 600.5 && (999.0..=1800.5).contains(&fast), "{slow} {fast}");
            let d = a.get_car_state(0).phys.pos.distance(a.get_car_state(1).phys.pos);
            assert!(d >= 300.0, "{d}");
            let ball = a.get_ball_state().phys.pos;
            let t = if s0 > s1 { 0 } else { 1 };
            if ball.distance(a.get_car_state(t).phys.pos) < 400.0 {
                carries += 1;
            }
        }
        assert!((140..=260).contains(&carries), "carry share {carries}/400");
    }
}

#[cfg(test)]
mod v2d_setter_tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::SmallRng;
    use rlgymppo_utils::rlgym::rocketsim::{CarBodyConfig, GameMode, Team, init_from_default};

    struct Si(SmallRng);
    impl SharedInfoRng for Si {
        type Rng = SmallRng;
        fn rng(&mut self) -> &mut SmallRng {
            &mut self.0
        }
    }

    fn arena(per_team: usize) -> Arena {
        init_from_default(true).unwrap();
        let mut a = Arena::new(GameMode::Soccar);
        for _ in 0..per_team {
            a.add_car(Team::Blue, CarBodyConfig::OCTANE);
            a.add_car(Team::Orange, CarBodyConfig::OCTANE);
        }
        a
    }

    #[test]
    fn low_air_turn_low_airborne_facing_away() {
        let mut si = Si(SmallRng::seed_from_u64(31));
        let mut a = arena(1);
        let (mut away, mut zero_boost) = (0, 0);
        for _ in 0..600 {
            LowAirTurn::default().apply(&mut a, &mut si);
            let c = a.get_car_state(0);
            assert!((49.9..=200.1).contains(&c.phys.pos.z), "{:?}", c.phys.pos);
            assert!(!c.is_on_ground());
            let sp = c.phys.vel.length();
            assert!((299.0..=1500.5).contains(&sp), "{sp}");
            assert!((c.phys.rot_mat.determinant() - 1.0).abs() < 1e-3);
            let ball = a.get_ball_state().phys.pos;
            let d = (ball - c.phys.pos).truncate();
            assert!(d.length() >= 590.0, "{}", d.length());
            let fwd = c.phys.vel.truncate().normalize_or_zero();
            // nose is the velocity direction: the ball is never straight ahead (>= 50 deg off the heading).
            let ang = fwd.dot(d.normalize_or_zero()).clamp(-1.0, 1.0).acos().to_degrees();
            assert!(ang >= 49.0, "bearing {ang}");
            if ang >= 85.0 {
                away += 1;
            }
            if c.boost == 0.0 {
                zero_boost += 1;
            }
        }
        // expected: 70% of draws are 90 deg or 135-180 deg; boost 0 about 60%.
        assert!((away as f32 / 600.0 - 0.7).abs() < 0.08, "away {away}");
        assert!((zero_boost as f32 / 600.0 - 0.6).abs() < 0.08, "zero boost {zero_boost}");
    }

    #[test]
    fn low_boost_live_both_cars_low_boost_and_loose_ball() {
        let mut si = Si(SmallRng::seed_from_u64(32));
        for per_team in 1..=3 {
            let mut a = arena(per_team);
            for _ in 0..200 {
                LowBoostLive::default().apply(&mut a, &mut si);
                let ball = a.get_ball_state();
                assert!(ball.phys.vel.length() <= 1200.5);
                for i in 0..2 {
                    let c = a.get_car_state(i);
                    assert!(c.boost <= 20.0, "{}", c.boost);
                    assert!(c.phys.vel.length() <= 1800.5);
                    let d = c.phys.pos.distance(ball.phys.pos);
                    assert!((590.0..=3600.0).contains(&d), "{d}");
                }
            }
        }
    }


    #[test]
    fn v2e_chain_variants_and_two_v_one() {
        let mut si = Si(SmallRng::seed_from_u64(7));
        for per_team in 1..=3 {
            let mut a = arena(per_team);
            let mut g = ChainDash { variant: "ground".into(), height: [17.0, 17.0], speed: [400.0, 1600.0], zero_boost: 0.0, boost: [0.0, 50.0], ..ChainDash::default() };
            let mut speeds = Vec::new();
            for _ in 0..300 {
                g.apply(&mut a, &mut si);
                for i in 0..a.num_cars() {
                    let c = a.get_car_state(i);
                    assert!(c.boost <= 50.0 + 1e-3, "boost {}", c.boost);
                    assert!((399.0..=1600.5).contains(&c.phys.vel.with_z(0.0).length()), "speed");
                    assert!(c.phys.pos.z < 25.0, "grounded z {}", c.phys.pos.z);
                    speeds.push(c.phys.vel.with_z(0.0).length());
                }
            }
            let mean = speeds.iter().sum::<f32>() / speeds.len() as f32;
            assert!((mean - 1000.0).abs() < 60.0, "triangular speed centred on 1000: {mean}");
            let mut m = ChainDash { variant: "mid_chain".into(), speed: [800.0, 1800.0], boost: [0.0, 50.0], ..ChainDash::default() };
            for _ in 0..100 {
                m.apply(&mut a, &mut si);
                for i in 0..a.num_cars() {
                    let c = a.get_car_state(i);
                    assert!((14.0..=46.0).contains(&c.phys.pos.z), "mid z {}", c.phys.pos.z);
                    assert!(!c.has_jumped, "flip re-armed");
                    let up = c.phys.rot_mat.z_axis;
                    let roll = c.phys.rot_mat.y_axis.z.atan2(up.z).to_degrees().abs();
                    assert!((11.0..=23.0).contains(&roll), "rolled {roll}");
                }
            }
            let mut t = TwoVOne::default();
            for _ in 0..100 {
                t.apply(&mut a, &mut si);
                if per_team == 1 {
                    continue;
                }
                // exactly one team has a car far back in the other half: that is the lone defender's team
                let ball = a.get_ball_state().phys.pos;
                let back_blue = (0..a.num_cars()).filter(|&i| i % 2 == 0).filter(|&i| a.get_car_state(i).phys.pos.y * ball.y < 0.0 && (a.get_car_state(i).phys.pos.y - ball.y).abs() > 2500.0).count();
                let back_orange = (0..a.num_cars()).filter(|&i| i % 2 == 1).filter(|&i| a.get_car_state(i).phys.pos.y * ball.y < 0.0 && (a.get_car_state(i).phys.pos.y - ball.y).abs() > 2500.0).count();
                assert!(back_blue == 0 || back_orange == 0, "only the defending team is pulled back: {back_blue} {back_orange}");
            }
        }
    }

    /// V2e train template: the V2e chain setter variants (ground / mixed / mid_chain, 0.10) and the 2v1 setter (0.05);
    /// total 1.0.
    #[test]
    fn v2e_train_template_setter_mix() {
        let mut text = include_str!("../experiments/train_v2e.toml").to_string();
        for (k, v) in [("@RUN@", "/tmp/x"), ("@ITERATIONS@", "1"), ("@WARM@", "0"), ("@HOLD@", "0"), ("@KEEP@", "3")] {
            text = text.replace(k, v);
        }
        let v: toml::Value = toml::from_str(&text).expect("train_v2e.toml");
        let list: Vec<crate::setters::WeightedSetter> = v["state_setters"].clone().try_into().expect("state_setters");
        let total: f32 = list.iter().map(|s| s.weight).sum();
        assert!((total - 1.0).abs() < 1e-5, "{total}");
        let w = |l: &str| list.iter().filter(|s| s.kind.label() == l).map(|s| s.weight).sum::<f32>();
        assert!((w("two_v_one") - 0.05).abs() < 1e-6);
        assert!((w("chain_dash") - 0.12).abs() < 1e-6, "air 0.02 + ground 0.05 + mixed 0.03 + mid_chain 0.02");
    }

    /// V2e + air dribble setter: ball on / just above the dribbler's roof, dribbler grounded or rising and moving with
    /// the ball, boost 40-100; the other car on the ground away from the ball.
    #[test]
    fn air_dribble_roof_ball_on_roof_grounded_or_rising() {
        let mut si = Si(SmallRng::seed_from_u64(41));
        for per_team in 1..=3 {
            let mut a = arena(per_team);
            let (mut grounded_n, mut rising_n) = (0, 0);
            for _ in 0..400 {
                AirDribbleRoof::default().apply(&mut a, &mut si);
                let ball = a.get_ball_state();
                let mut found = 0;
                for i in 0..2 {
                    let c = a.get_car_state(i);
                    let up = c.phys.rot_mat.z_axis;
                    let rel = ball.phys.pos - c.phys.pos;
                    let along_up = rel.dot(up);
                    let lateral = (rel - up * along_up).length();
                    if (131.0..=176.0).contains(&along_up) && lateral <= 60.0 {
                        found += 1;
                        assert!((39.9..=100.1).contains(&c.boost), "dribbler boost {}", c.boost);
                        assert!((up.z - 1.0).abs() < 1e-4, "upright");
                        let dv = (ball.phys.vel - c.phys.vel).length();
                        assert!(dv < 1.0, "ball moves with the car: {dv}");
                        if c.phys.pos.z < 17.5 {
                            grounded_n += 1;
                            assert!((c.phys.pos.z - 17.0).abs() < 0.1);
                        } else {
                            rising_n += 1;
                            assert!(c.phys.vel.z >= 99.0, "rising vz {}", c.phys.vel.z);
                            assert!(c.has_jumped && !c.has_flipped);
                        }
                    }
                }
                assert_eq!(found, 1, "exactly one dribbler under the ball");
                let d01 = a.get_car_state(0).phys.pos.distance(a.get_car_state(1).phys.pos);
                assert!(d01 >= 300.0, "cars overlap {d01}");
            }
            let share = grounded_n as f32 / (grounded_n + rising_n) as f32;
            assert!((share - 0.5).abs() < 0.1, "grounded share {share}");
        }
    }

    /// V2e + air dribble templates: train_v2e_ad.toml setter mix sums to 1.0 with aerial_defense 0.05, pre-goal replay
    /// 0.10, air_dribble_roof 0.04, low_air_turn 0.02, angled_slow_start 0.02; everything else as train_v2e.toml.
    /// v2e_ad.toml adds air_dribble_carry 1.0, individual, with the gate / pay / cap params.
    #[test]
    fn v2e_ad_templates() {
        let fill = |t: &str| {
            let mut text = t.to_string();
            for (k, v) in [("@RUN@", "/tmp/x"), ("@ITERATIONS@", "1"), ("@WARM@", "0"), ("@HOLD@", "0"), ("@KEEP@", "3")] {
                text = text.replace(k, v);
            }
            text
        };
        let parse = |t: &str| -> Vec<crate::setters::WeightedSetter> {
            let v: toml::Value = toml::from_str(&fill(t)).expect("train toml");
            v["state_setters"].clone().try_into().expect("state_setters")
        };
        let new = parse(include_str!("../experiments/train_v2e_ad.toml"));
        let old = parse(include_str!("../experiments/train_v2e.toml"));
        let total: f32 = new.iter().map(|s| s.weight).sum();
        assert!((total - 1.0).abs() < 1e-5, "{total}");
        let w = |l: &[crate::setters::WeightedSetter], k: &str| l.iter().filter(|s| s.kind.label() == k).map(|s| s.weight).sum::<f32>();
        assert!((w(&new, "aerial_defense") - 0.05).abs() < 1e-6);
        assert!((w(&new, "air_dribble_roof") - 0.04).abs() < 1e-6);
        assert!((w(&new, "low_air_turn") - 0.02).abs() < 1e-6);
        assert!((w(&new, "angled_slow_start") - 0.02).abs() < 1e-6);
        let pregoal = |l: &[crate::setters::WeightedSetter]| {
            l.iter().filter(|s| matches!(&s.kind, crate::setters::SetterKind::Replay(r) if !r.paths.is_empty())).map(|s| s.weight).sum::<f32>()
        };
        assert!((pregoal(&new) - 0.10).abs() < 1e-6 && (pregoal(&old) - 0.08).abs() < 1e-6);
        for k in ["kickoff", "low_boost_live", "chain_dash", "two_v_one", "demo_threat", "team_play", "recovery"] {
            assert!((w(&new, k) - w(&old, k)).abs() < 1e-6, "{k} changed");
        }
        let r: crate::rewards::RewardConfig =
            toml::from_str(include_str!("../experiments/v2e_ad.toml")).expect("v2e_ad.toml");
        assert_eq!(r.weights.air_dribble_carry, 1.0);
        assert!(r.team.individual.iter().any(|k| k == "air_dribble_carry"));
        let p = &r.air_dribble_carry;
        assert_eq!((p.min_ball_z, p.pay_per_retouch, p.goal_speed_ref, p.possession_cap, p.wall_margin), (300.0, 1.5, 800.0, 15.0, 250.0));
        assert_eq!(r.weights.air_dribble_bump, 0.0);
        let o: crate::rewards::RewardConfig = toml::from_str(include_str!("../experiments/v2e.toml")).expect("v2e.toml");
        assert_eq!(o.weights.air_dribble_carry, 0.0, "V2e itself unchanged");
    }

    /// V2f templates: chain setters 0.20 (mid_chain 0.10), low_air_turn / low_boost_live gone, every other setter as
    /// train_v2e_ad.toml (listed sum 1.01, normalized at load). v2f.toml = v2e_ad.toml with chain_dash 80 and the v2f
    /// keys; air-dribble reward kept.
    #[test]
    fn v2f_templates() {
        let fill = |t: &str| {
            let mut text = t.to_string();
            for (k, v) in [("@RUN@", "/tmp/x"), ("@ITERATIONS@", "1"), ("@WARM@", "0"), ("@HOLD@", "0"), ("@KEEP@", "3")] {
                text = text.replace(k, v);
            }
            text
        };
        let parse = |t: &str| -> Vec<crate::setters::WeightedSetter> {
            let v: toml::Value = toml::from_str(&fill(t)).expect("train toml");
            v["state_setters"].clone().try_into().expect("state_setters")
        };
        let new = parse(include_str!("../experiments/train_v2f.toml"));
        let old = parse(include_str!("../experiments/train_v2e_ad.toml"));
        let w = |l: &[crate::setters::WeightedSetter], k: &str| l.iter().filter(|s| s.kind.label() == k).map(|s| s.weight).sum::<f32>();
        assert!((w(&new, "chain_dash") - 0.20).abs() < 1e-6, "{}", w(&new, "chain_dash"));
        assert_eq!((w(&new, "low_air_turn"), w(&new, "low_boost_live")), (0.0, 0.0));
        let total: f32 = new.iter().map(|s| s.weight).sum();
        assert!((total - 1.01).abs() < 1e-5, "{total}");
        for k in ["kickoff", "aerial_defense", "air_dribble_roof", "air_near_ball", "aerial_pass", "two_v_one", "replay", "recovery"] {
            assert!((w(&new, k) - w(&old, k)).abs() < 1e-6, "{k} changed");
        }
        let r: crate::rewards::RewardConfig = toml::from_str(include_str!("../experiments/v2f.toml")).expect("v2f.toml");
        let o: crate::rewards::RewardConfig = toml::from_str(include_str!("../experiments/v2e_ad.toml")).expect("v2e_ad.toml");
        assert_eq!((r.weights.chain_dash, o.weights.chain_dash), (80.0, 40.0));
        let c = &r.chain_dash;
        assert_eq!((c.v2e_wavedash_scale, c.v2f_link_bonus, c.v2f_link_bonus_cap, c.v2f_no_dodge_armed_only), (0.375, 0.5, 6.0, true));
        assert_eq!((c.v2f_link_min_gain, c.v2f_link_max_speed, c.v2f_clawback_drop, c.v2e_no_dodge_cost), (50.0, 2200.0, 200.0, 0.001));
        assert_eq!(r.weights.air_dribble_carry, o.weights.air_dribble_carry);
        assert_eq!(r.weights.goal, o.weights.goal);
    }

    /// V2g templates: chain setters 0.20 with Emmett's split + chain_seed 0.10, the two Galactus drills only in
    /// frozen-opponent rollouts (weight 0, opp_weights 0.07), everything else as train_v2f.toml; v2g.toml = v2f.toml with
    /// the link bonus 1.0 and no chain-dash pay inside the drills.
    #[test]
    fn v2g_templates() {
        let fill = |t: &str| {
            let mut text = t.to_string();
            for (k, v) in [("@RUN@", "/tmp/x"), ("@ITERATIONS@", "1"), ("@WARM@", "0"), ("@HOLD@", "0"), ("@KEEP@", "3")] {
                text = text.replace(k, v);
            }
            text
        };
        let parse = |t: &str| -> Vec<crate::setters::WeightedSetter> {
            let v: toml::Value = toml::from_str(&fill(t)).expect("train toml");
            v["state_setters"].clone().try_into().expect("state_setters")
        };
        let new = parse(include_str!("../experiments/train_v2g.toml"));
        let old = parse(include_str!("../experiments/train_v2f.toml"));
        let w = |l: &[crate::setters::WeightedSetter], k: &str| l.iter().filter(|s| s.kind.label() == k).map(|s| s.weight).sum::<f32>();
        assert!((w(&new, "chain_dash") + w(&new, "chain_seed") - 0.20).abs() < 1e-6);
        assert!((w(&new, "chain_seed") - 0.10).abs() < 1e-6);
        let total: f32 = new.iter().map(|s| s.weight).sum();
        assert!((total - 1.01).abs() < 1e-5, "{total}");
        for k in ["kickoff", "aerial_defense", "air_dribble_roof", "two_v_one", "replay", "recovery", "demo_threat", "reset_shot"] {
            assert!((w(&new, k) - w(&old, k)).abs() < 1e-6, "{k} changed");
        }
        let drills: Vec<_> = new.iter().filter(|s| s.kind.label() == "galactus_drill").collect();
        assert_eq!(drills.len(), 2);
        for d in &drills {
            assert_eq!(d.effective_weight(1, None), 0.0, "no drill in self-play");
            for o in ["past", "TM13", "TM3_final"] {
                assert!((d.effective_weight(2, Some(o)) - 0.07).abs() < 1e-6, "{o}");
            }
        }
        let r: crate::rewards::RewardConfig = toml::from_str(include_str!("../experiments/v2g.toml")).expect("v2g.toml");
        let f: crate::rewards::RewardConfig = toml::from_str(include_str!("../experiments/v2f.toml")).expect("v2f.toml");
        assert_eq!(r.weights.chain_dash, 80.0);
        assert_eq!((r.chain_dash.v2f_link_bonus, r.chain_dash.v2f_link_bonus_cap, r.chain_dash.v2f_clawback_drop), (1.0, 6.0, 200.0));
        assert_eq!(r.setter_scale["galactus_drill"]["chain_dash"], 0.0, "no dash pay in the drills");
        assert_eq!((r.weights.goal, r.weights.air_dribble_carry), (f.weights.goal, f.weights.air_dribble_carry));
    }
}

