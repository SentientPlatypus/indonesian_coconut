//! V2g `chain_seed` setter (Chiefs' chain_curriculum/proposal.md Stage 1, Emmett's split): cars 0 and 1 (one per team,
//! toward the ball from opposite sides; the rest go to support spots) spawn in a Titan chain-link pose. Chiefs'
//! `titan_link_controls.md` (2026-12-07): a Titan link is DODGE-ONLY; after a dash the car sits rocked onto two wheels
//! (z 26-30, |roll| ~17 deg, nose-down ~8 deg, roll rate +-4 rad/s, vz ~0) with jump and flip unused, and a jump press
//! with < 3 wheels down flips straight from that pose. Seeds = the 1488 link `land` rows of
//! `assets/chain_seed/titan_link_seeds.csv` (Chiefs' `titan_link_seed_states_with_dodge_dir.csv`): full replay
//! orientation, height, velocity and spin turned toward the ball, flags and timers clear, no written wheel contacts
//! (`CarState::DEFAULT` reads as on the ground and RocketGPU's `refresh_car_contacts` is a no-op: the first tick computes
//! them). The chain reward tracker is not pre-armed (shortcut: the seed's pose is not a paid dash landing, so the
//! first link from a seed pays as a lone wavedash, not a 2nd+ link; upgrade by seeding `ChainDashTracker` when the
//! first-link pay matters).
//! [`seeded_car`] (the earlier falling dash-landing spawn from `titan_land.csv`, nose-down only, no roll) is kept for
//! Stage 0's comparison (`STAGE0_OLD=1`): in sim it settles on four wheels and never offers the link pose.

use rand::RngExt;
use rlgymppo_utils::rlgym::StateSetter;
use rlgymppo_utils::rlgym::rocketsim::{Arena, CarState, Mat3A, Vec3A};
use rlgymppo_utils::shared_info::SharedInfoRng;
use serde::Deserialize;

use crate::setters::{ball_at, face_xy, range};

/// Seed height above the resting car height (uu) and the downward speed (uu/s): the car lands a few ticks in.
pub const SEED_LIFT: f32 = 25.0;
pub const SEED_VZ: f32 = -200.0;
/// Resting z of an Octane on flat ground.
const REST_Z: f32 = 17.0;

const SEEDS: &str = include_str!("../assets/chain_seed/titan_land.csv");

/// One Titan dash landing (replay frame, rad/s, quat x y z w).
#[derive(Clone, Copy, Debug)]
pub struct TitanLand {
    pub z: f32,
    pub vel: Vec3A,
    pub ang_vel: Vec3A,
    /// Replay quaternion (x, y, z, w), normalized.
    pub quat: [f32; 4],
    pub boost: f32,
}

/// The 1500 Titan landing seeds (parsed once).
pub fn titan_lands() -> &'static [TitanLand] {
    static S: std::sync::OnceLock<Vec<TitanLand>> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let mut lines = SEEDS.lines();
        let head: Vec<&str> = lines.next().expect("header").split(',').collect();
        let col = |k: &str| head.iter().position(|h| *h == k).unwrap_or_else(|| panic!("titan_land.csv: no column {k}"));
        let ix: Vec<usize> = ["z", "vx", "vy", "vz", "wx", "wy", "wz", "qx", "qy", "qz", "qw", "boost"].iter().map(|k| col(k)).collect();
        lines
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let f: Vec<&str> = l.split(',').collect();
                let v = |i: usize| f[ix[i]].parse::<f32>().unwrap_or(0.0);
                let q = [v(7), v(8), v(9), v(10)];
                let n = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                TitanLand {
                    z: v(0),
                    vel: Vec3A::new(v(1), v(2), v(3)),
                    ang_vel: Vec3A::new(v(4), v(5), v(6)),
                    quat: q.map(|x| x / n),
                    boost: v(11),
                }
            })
            .collect()
    })
}

const LINK_SEEDS: &str = include_str!("../assets/chain_seed/titan_link_seeds.csv");

/// One Titan chain-link state (Chiefs' `titan_link_seed_states_with_dodge_dir.csv`, 2026-12-07): the `land` row (first
/// floor-pose frame after the previous dash) or the `pre` row (the frame before the link dodge) of a link, plus the
/// direction of that next dodge.
#[derive(Clone, Copy, Debug)]
pub struct LinkSeed {
    /// `pre` row (true) or `land` row (false).
    pub pre: bool,
    pub z: f32,
    pub vel: Vec3A,
    /// World angular velocity (rad/s).
    pub ang_vel: Vec3A,
    /// Replay quaternion (x, y, z, w), normalized; `galactus_drill::quat_mat` maps it (forward = column 0).
    pub quat: [f32; 4],
    pub boost: f32,
    /// Controls of the next dodge from its DodgeTorque (RocketSim: torque.y = -pitch, torque.x = -(yaw + roll)).
    pub dodge_pitch: f32,
    pub dodge_roll: f32,
    /// Replay frames (30 Hz) from the landing to the next dodge.
    pub land_to_dodge_fr: f32,
}

/// The Titan link seeds (parsed once; rows with no known dodge torque get a forward dodge).
pub fn link_seeds() -> &'static [LinkSeed] {
    static S: std::sync::OnceLock<Vec<LinkSeed>> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let mut lines = LINK_SEEDS.lines();
        let head: Vec<&str> = lines.next().expect("header").split(',').collect();
        let col = |k: &str| head.iter().position(|h| *h == k).unwrap_or_else(|| panic!("titan_link_seeds.csv: no column {k}"));
        let ix: Vec<usize> = ["z", "vx", "vy", "vz", "wx", "wy", "wz", "qx", "qy", "qz", "qw", "boost", "next_gap_land_to_dodge_fr"]
            .iter()
            .map(|k| col(k))
            .collect();
        let (sample, torque) = (col("sample"), col("next_torque"));
        lines
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let f: Vec<&str> = l.split(',').collect();
                let v = |i: usize| f[ix[i]].parse::<f32>().unwrap_or(0.0);
                let q = [v(7), v(8), v(9), v(10)];
                let n = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                // "x+1.84_y+1.58" -> (tx, ty)
                let (mut tx, mut ty) = (0.0f32, 2.24f32);
                if let Some((a, b)) = f[torque].split_once('_') {
                    tx = a.trim_start_matches('x').parse().unwrap_or(0.0);
                    ty = b.trim_start_matches('y').parse().unwrap_or(0.0);
                }
                let sgn = |x: f32| if x.abs() < 0.1 { 0.0 } else { x.signum() };
                LinkSeed {
                    pre: f[sample] == "pre",
                    z: v(0),
                    vel: Vec3A::new(v(1), v(2), v(3)),
                    ang_vel: Vec3A::new(v(4), v(5), v(6)),
                    quat: q.map(|x| x / n),
                    boost: v(11),
                    dodge_pitch: -sgn(ty),
                    dodge_roll: -sgn(tx),
                    land_to_dodge_fr: v(12),
                }
            })
            .collect()
    })
}

/// A Titan link state at `pos` (xy) turned to head `dir` (unit, xy): the replay's full orientation (roll onto two
/// wheels, nose-down), height, velocity and spin rotated about z; jump / flip state and timers all clear (the landing
/// cleared them), no wheel contact written (the first tick computes it: `CarState::DEFAULT` reads as on the ground and
/// RocketGPU's `refresh_car_contacts` is a no-op).
#[must_use]
pub fn link_seed_car(s: &LinkSeed, pos: Vec3A, dir: Vec3A, boost: f32) -> CarState {
    let yaw = dir.y.atan2(dir.x) - s.vel.y.atan2(s.vel.x);
    let r = Mat3A::from_rotation_z(yaw);
    let mut c = CarState::DEFAULT;
    c.phys.pos = Vec3A::new(pos.x, pos.y, s.z);
    c.phys.vel = r * s.vel;
    c.phys.ang_vel = r * s.ang_vel;
    c.phys.rot_mat = r * crate::galactus_drill::quat_mat(s.quat);
    c.boost = boost;
    c.has_jumped = false;
    c.has_double_jumped = false;
    c.has_flipped = false;
    c.is_flipping = false;
    c.is_jumping = false;
    c.jump_hold_broken = false;
    c.flip_time = 0.0;
    c.jump_ticks = 0;
    c.air_time = 0.0;
    c.air_time_since_jump = 0.0;
    c.set_contact_flags(false, [false; 4]);
    c
}

/// `kind = "chain_seed"`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ChainSeed {
    /// Distance to the ball along the heading (uu).
    pub ball_dist: [f32; 2],
    /// Boost override (`None` = Titan's).
    pub boost: Option<[f32; 2]>,
    /// V2g2 (Emmett 2026-12-07): draw only `land` seeds whose sim press pose (`assets/chain_seed/
    /// titan_link_seed_press.csv`: first press-able tick after the spawn, no input) has |roll| in this range (deg),
    /// |roll rate| 2-6 rad/s and z 24-32 (Titan's press: |roll| ~17.5, z ~28, roll rate +-4). `None` = all land seeds.
    pub press_roll: Option<[f32; 2]>,
    /// Rotate the seed about its forward axis toward flat by this much (deg) before the spawn; the press table is for
    /// 0, so verify a shifted pose with `chain_stage0::hop_physics::press_pose_shift`.
    pub roll_shift_deg: f32,
}

const PRESS: &str = include_str!("../assets/chain_seed/titan_link_seed_press.csv");

/// `link_seeds()` indices of `land` seeds whose press pose passes [`ChainSeed::press_roll`] (cached per range).
#[must_use]
pub fn press_filtered(roll: [f32; 2]) -> Vec<usize> {
    PRESS
        .lines()
        .skip(1)
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            let v = |i: usize| f.get(i).and_then(|x| x.parse::<f32>().ok());
            let (i, r, z, rr) = (v(0)? as usize, v(2)?, v(3)?, v(4)?);
            (r >= roll[0] && r <= roll[1] && (2.0..=6.0).contains(&rr.abs()) && (24.0..=32.0).contains(&z)).then_some(i)
        })
        .collect()
}

/// `c` rotated about its own forward axis so |roll| drops by `deg` (never past flat).
#[must_use]
pub fn roll_toward_flat(mut c: CarState, deg: f32) -> CarState {
    if deg == 0.0 {
        return c;
    }
    let roll = |m: Mat3A| (-m.y_axis.z).atan2(m.z_axis.z);
    let r0 = roll(c.phys.rot_mat);
    let d = deg.to_radians().min(r0.abs());
    let a = c.phys.rot_mat * Mat3A::from_rotation_x(d);
    let b = c.phys.rot_mat * Mat3A::from_rotation_x(-d);
    c.phys.rot_mat = if roll(a).abs() < roll(b).abs() { a } else { b };
    c
}

impl Default for ChainSeed {
    fn default() -> Self {
        Self { ball_dist: [1500.0, 3500.0], boost: Some([0.0, 50.0]), press_roll: None, roll_shift_deg: 0.0 }
    }
}

/// A car about to land a dash at `pos` (xy) heading `dir` (unit, xy), from Titan seed `s`.
#[must_use]
pub fn seeded_car(s: &TitanLand, pos: Vec3A, dir: Vec3A, nose_down: f32, spin: f32, boost: f32) -> CarState {
    let hs = (s.vel.x * s.vel.x + s.vel.y * s.vel.y).sqrt();
    let face = face_xy(dir);
    // nose down = rotate about the car's right axis so forward dips below the horizon
    let rot = Mat3A::from_axis_angle(face.y_axis.into(), nose_down) * face;
    let mut c = CarState::DEFAULT;
    c.phys.pos = Vec3A::new(pos.x, pos.y, REST_Z + SEED_LIFT);
    c.phys.vel = dir * hs + Vec3A::Z * SEED_VZ;
    let yaw = dir.y.atan2(dir.x) - s.vel.y.atan2(s.vel.x);
    c.phys.ang_vel = (Mat3A::from_rotation_z(yaw) * s.ang_vel).clamp(Vec3A::splat(-spin), Vec3A::splat(spin));
    c.phys.rot_mat = rot;
    c.boost = boost;
    // Just after a dash's dodge: jump and dodge used, torque over (the landing clears the flags).
    c.has_jumped = true;
    c.has_double_jumped = false;
    c.has_flipped = true;
    c.is_flipping = false;
    c.flip_time = 0.65;
    c.is_jumping = false;
    c.jump_hold_broken = true;
    c.jump_ticks = 60;
    c.air_time_since_jump = 0.3;
    // Airborne: explicit because `CarState::DEFAULT` reads as on the ground and RocketGPU's `refresh_car_contacts` is a
    // no-op.
    c.set_contact_flags(false, [false; 4]);
    c
}

impl<SI: SharedInfoRng> StateSetter<SI> for ChainSeed {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        let rng = shared_info.rng();
        let ball = Vec3A::new(rng.random_range(-2500.0f32..2500.0), rng.random_range(-1500.0f32..1500.0), 93.0);
        arena.set_ball_state(ball_at(ball, Vec3A::ZERO));
        let links = link_seeds();
        let pool: Option<Vec<usize>> = self.press_roll.map(press_filtered);
        for idx in 0..arena.num_cars().min(2) {
            // blue (0) comes from -y, orange (1) from +y, aimed at the ball within +-30 deg
            let side = if idx == 0 { -1.0 } else { 1.0 };
            let a = rng.random_range(-0.52f32..0.52);
            let back = Vec3A::new(a.sin(), side * a.cos(), 0.0);
            let d = range(rng, self.ball_dist);
            let mut pos = ball + back * d;
            pos.x = pos.x.clamp(-3800.0, 3800.0);
            pos.y = pos.y.clamp(-4800.0, 4800.0);
            let dir = Vec3A::new(ball.x - pos.x, ball.y - pos.y, 0.0).normalize_or_zero();
            // Titan's link pose (a `land` row: rocked onto two wheels after a dash, flags clear); the old falling
            // `titan_land` spawn settled on four wheels in sim (Stage 0, 2026-12-07) and stays for Stage 0's comparison.
            let s = match &pool {
                Some(p) if !p.is_empty() => &links[p[rng.random_range(0..p.len())]],
                _ => loop {
                    let s = &links[rng.random_range(0..links.len())];
                    if !s.pre {
                        break s;
                    }
                },
            };
            let boost = self.boost.map_or(s.boost, |b| range(rng, b));
            arena.set_car_state_full(idx, roll_toward_flat(link_seed_car(s, pos, dir, boost), self.roll_shift_deg));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn link_seeds_load_rocked_with_flags_clear() {
        let l = link_seeds();
        assert_eq!((l.iter().filter(|s| s.pre).count(), l.iter().filter(|s| !s.pre).count()), (1488, 1488));
        let mut up: Vec<f32> = Vec::new();
        for s in l.iter().filter(|s| !s.pre) {
            let c = link_seed_car(s, Vec3A::new(0.0, -3000.0, 0.0), Vec3A::Y, 10.0);
            assert!(!c.has_jumped && !c.has_flipped && !c.has_double_jumped && !c.is_flipping && !c.is_jumping);
            assert!(c.flip_time == 0.0 && c.air_time_since_jump == 0.0 && c.jump_ticks == 0);
            assert!(!c.is_on_ground() && c.wheels_with_contact().iter().all(Option::is_none), "contacts left to the first tick");
            assert!((c.phys.rot_mat.determinant() - 1.0).abs() < 1e-3);
            assert!(c.phys.vel.y > 0.0 && c.phys.vel.x.abs() < 1.0, "turned to +y: {:?}", c.phys.vel);
            assert!(s.dodge_pitch.abs() + s.dodge_roll.abs() >= 0.5, "a dodge direction past the deadzone");
            up.push(c.phys.rot_mat.z_axis.z);
        }
        up.sort_by(f32::total_cmp);
        // Chiefs: up_z p50 0.945 (rocked onto two wheels), not flat
        assert!((0.9..0.97).contains(&up[up.len() / 2]), "up_z p50 {}", up[up.len() / 2]);
    }

    #[test]
    fn press_filter_and_roll_shift() {
        let p = press_filtered([15.0, 22.0]);
        assert!(p.len() > 100, "{}", p.len());
        assert!(p.iter().all(|&i| !link_seeds()[i].pre));
        let s = &link_seeds()[p[0]];
        let c = link_seed_car(s, Vec3A::new(0.0, -3000.0, 0.0), Vec3A::Y, 10.0);
        let roll = |m: Mat3A| (-m.y_axis.z).atan2(m.z_axis.z).to_degrees().abs();
        let r = roll_toward_flat(c, 3.0);
        assert!((roll(c.phys.rot_mat) - roll(r.phys.rot_mat) - 3.0).abs() < 0.05, "{} -> {}", roll(c.phys.rot_mat), roll(r.phys.rot_mat));
        assert!((r.phys.rot_mat.x_axis - c.phys.rot_mat.x_axis).length() < 1e-4, "forward kept");
    }

    #[test]
    fn seeds_fall_into_a_dash_landing_with_jump_and_dodge_used() {
        let s = &titan_lands()[3];
        let c = seeded_car(s, Vec3A::new(0.0, -3000.0, 17.0), Vec3A::Y, 11f32.to_radians(), 4.0, 20.0);
        assert!(c.has_jumped && c.has_flipped && !c.is_flipping && !c.is_jumping, "jump and dodge used: presses in the fall do nothing");
        assert!(!c.is_on_ground() && c.wheels_with_contact().iter().all(Option::is_none), "airborne: the landing happens in sim");
        assert!(c.phys.pos.z > REST_Z + 20.0 && c.phys.vel.z < 0.0);
        // forward dips ~11 deg below the horizon, heading +y
        let f = c.phys.rot_mat.x_axis;
        assert!((f.z + 11f32.to_radians().sin()).abs() < 1e-3 && f.y > 0.97, "{f:?}");
        assert!(c.phys.ang_vel.abs().max_element() <= 4.0 + 1e-5);
        assert!((c.phys.rot_mat.determinant() - 1.0).abs() < 1e-4);
    }
}
