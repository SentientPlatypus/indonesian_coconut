//! V2g `chain_seed` setter (Chiefs' chain_curriculum/proposal.md Stage 1, Emmett's split): a car that just landed a
//! dash, pre-armed for the next link. Titan's dash landings (`assets/chain_seed/titan_land.csv`, 1500 "land" rows from
//! Chiefs' replays: z, vel, ang vel, quat, boost) give the speed, height and spin; the car is turned toward the ball,
//! pitched nose-down ~11 deg (U(6, 16) deg) with its spin clamped to +-`spin` rad/s, wheels contacts refreshed.
//! Pre-armed = the post-landing link pose: jump and flip both unused (`has_jumped` / `has_flipped` false, RocketSim
//! clears them on the landing), nose down on the front wheels; jump + forward from here is the next link. (A spawn with
//! `has_flipped` true and < 3 wheels down turns that press into a double jump, Stage 0 trace 2026-12-07.) Cars 0 and 1 both get a seed (one per team, toward the ball from opposite sides); the rest go to
//! support spots (`two_car_only`). The chain reward tracker is not pre-armed (shortcut: the first link from a seed pays
//! as a lone wavedash, not a 2nd+ link; upgrade by seeding `ChainDashTracker` when the first-link pay matters).

use rand::RngExt;
use rlgymppo_utils::rlgym::StateSetter;
use rlgymppo_utils::rlgym::rocketsim::{Arena, CarState, Mat3A, Vec3A};
use rlgymppo_utils::shared_info::SharedInfoRng;
use serde::Deserialize;

use crate::setters::{ball_at, face_xy, range};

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

/// `kind = "chain_seed"`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ChainSeed {
    pub nose_down_deg: [f32; 2],
    /// Spin clamp (rad/s, per axis).
    pub spin: f32,
    /// Distance to the ball along the heading (uu).
    pub ball_dist: [f32; 2],
    /// Boost override (`None` = Titan's).
    pub boost: Option<[f32; 2]>,
}

impl Default for ChainSeed {
    fn default() -> Self {
        Self { nose_down_deg: [6.0, 16.0], spin: 4.0, ball_dist: [1500.0, 3500.0], boost: Some([0.0, 50.0]) }
    }
}

/// A pre-armed landed car at `pos` heading `dir` (unit, xy), from Titan seed `s`.
#[must_use]
pub fn seeded_car(s: &TitanLand, pos: Vec3A, dir: Vec3A, nose_down: f32, spin: f32, boost: f32) -> CarState {
    let hs = (s.vel.x * s.vel.x + s.vel.y * s.vel.y).sqrt();
    let face = face_xy(dir);
    // nose down = rotate about the car's right axis so forward dips below the horizon
    let rot = Mat3A::from_axis_angle(face.y_axis.into(), nose_down) * face;
    let mut c = CarState::DEFAULT;
    c.phys.pos = Vec3A::new(pos.x, pos.y, s.z.clamp(17.0, 40.0));
    c.phys.vel = dir * hs + Vec3A::Z * s.vel.z.min(0.0);
    let yaw = dir.y.atan2(dir.x) - s.vel.y.atan2(s.vel.x);
    c.phys.ang_vel = (Mat3A::from_rotation_z(yaw) * s.ang_vel).clamp(Vec3A::splat(-spin), Vec3A::splat(spin));
    c.phys.rot_mat = rot;
    c.boost = boost;
    c.has_jumped = false;
    c.has_double_jumped = false;
    c.has_flipped = false;
    c.flip_time = 0.0;
    // Nose down on the front wheels = < 3 wheels down, so the next jump press is a dodge. Explicit because
    // `CarState::DEFAULT` reads as on the ground and RocketGPU's `refresh_car_contacts` is a no-op.
    c.set_contact_flags(false, [true, true, false, false]);
    c
}

impl<SI: SharedInfoRng> StateSetter<SI> for ChainSeed {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        let seeds = titan_lands();
        let rng = shared_info.rng();
        let ball = Vec3A::new(rng.random_range(-2500.0f32..2500.0), rng.random_range(-1500.0f32..1500.0), 93.0);
        arena.set_ball_state(ball_at(ball, Vec3A::ZERO));
        for idx in 0..arena.num_cars().min(2) {
            let s = &seeds[rng.random_range(0..seeds.len())];
            // blue (0) comes from -y, orange (1) from +y, aimed at the ball within +-30 deg
            let side = if idx == 0 { -1.0 } else { 1.0 };
            let a = rng.random_range(-0.52f32..0.52);
            let back = Vec3A::new(a.sin(), side * a.cos(), 0.0);
            let d = range(rng, self.ball_dist);
            let mut pos = ball + back * d;
            pos.x = pos.x.clamp(-3800.0, 3800.0);
            pos.y = pos.y.clamp(-4800.0, 4800.0);
            let dir = Vec3A::new(ball.x - pos.x, ball.y - pos.y, 0.0).normalize_or_zero();
            let nd = range(rng, self.nose_down_deg).to_radians();
            let boost = self.boost.map_or(s.boost, |b| range(rng, b));
            arena.set_car_state_full(idx, seeded_car(s, pos, dir, nd, self.spin, boost));
            arena.refresh_car_contacts(idx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeds_are_pre_armed_nose_down_with_the_flip_left() {
        let s = &titan_lands()[3];
        let c = seeded_car(s, Vec3A::new(0.0, -3000.0, 17.0), Vec3A::Y, 11f32.to_radians(), 4.0, 20.0);
        assert!(!c.has_jumped && !c.has_flipped && !c.has_double_jumped, "jump and flip unused: the next press is a dodge");
        assert!(!c.is_on_ground(), "< 3 wheels down: a press is a dodge, not a ground jump");
        // forward dips ~11 deg below the horizon, heading +y
        let f = c.phys.rot_mat.x_axis;
        assert!((f.z + 11f32.to_radians().sin()).abs() < 1e-3 && f.y > 0.97, "{f:?}");
        assert!(c.phys.ang_vel.abs().max_element() <= 4.0 + 1e-5);
        assert!((c.phys.rot_mat.determinant() - 1.0).abs() < 1e-4);
    }
}
