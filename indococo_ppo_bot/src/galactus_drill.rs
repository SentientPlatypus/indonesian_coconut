//! V2g Galactus defense drills (Emmett / Chiefs, Gene-approved 2026-12-07). A generic loader of replay seed sets
//! (`assets/galactus_drill/<set>_seeds.csv` + `<set>_paths.csv`, built by `tools/galactus_drill/build_bank.py`): each
//! set has its own `[[state_setters]] kind = "galactus_drill"` entry (weight, `set`, attacker mode, spot mix, bonuses).
//!
//! Episode (the defender is the learner; the attacker is the frozen opponent's car, `with_current_opponent`):
//!  1. Spawn: ball + Galactus from the seed (Galactus blue attacking +y in the bank; rotated 180 deg about z when the
//!     attacker is orange, mirrored in x half of the time). Galactus's flip is set explicitly (the Raxx pitfall: wheel
//!     contacts read 0 after a state set, so nothing may be inferred from contacts): available (a reset: `has_jumped`
//!     false, `has_flipped` false, no timer) or spent. Our car at a spot drawn from [`Spots`] (actual replay spot / ready
//!     spots / failure spots / backboard read), small pos / vel noise, wheel contacts refreshed.
//!  2. Attacker: scripted playback (ball + attacker state-set from the 30 Hz path every decision) until `handoff_s`,
//!     then the Galactus port ([`crate::galactus`], CPU, greedy, 1-step action delay) drives it. `full_playback` event
//!     ids play back through the hit (+0.3 s), then hand off. `attacker = "playback"`: playback through the hit, then
//!     the frozen opponent policy; `"policy"`: playback until `handoff_s`, then the frozen opponent policy. Playback stops
//!     the moment a defender touches the ball.
//!  3. Pay (individual, raw reward units; goal = 1200): `touch_bonus` once to the first defender touch after the window
//!     opens (the backboard hit for seeds with a wall time, else spawn) and before the attack hit (the attacker's first
//!     touch at or after `t_hit - 0.25 s`, else `t_hit + 0.3 s`); `goal_side_bonus` once per defender car goal-side of the
//!     ball at the attack hit. No height / jump pay. Saves and concedes stay on the reward's own terms. Dash pay is off
//!     through `setter_scale.galactus_drill` in the reward toml.
//!  4. End: goal (OnGoal), a save (defender touch that sends the ball away from its net), a clear (ball past midfield),
//!     or `timeout_s` (truncation).
//!
//! Metrics `Drill/<set> *`: concede, touch-first, goal-side at hit, save / clear / timeout, jump-or-aerial-contact
//! before the attack hit (logged only), attacker hit (the port's go-for-it), port share.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

use rand::RngExt;
use rlgymppo_utils::rlgym::rocketsim::{Arena, ArenaEvent, BallState, CarControls, CarState, Mat3A, Vec3A};
use rlgymppo_utils::rlgym::{GameState, StateSetter};
use rlgymppo_utils::shared_info::SharedInfoRng;
use serde::Deserialize;

use crate::setters::{SetterLog, face_xy, with_current_opponent};

const TICK_HZ: f32 = 120.0;
const GOAL_Y: f32 = 5120.0;
const CAR_Z: f32 = 17.0;
/// An attacker touch this long before the recorded hit counts as the attack hit.
const HIT_EARLY_S: f32 = 0.25;

/// Who drives the attacker after the scripted part.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Attacker {
    /// Playback until `handoff_s`, then the Galactus port.
    #[default]
    Galactus,
    /// Playback through the hit, then the frozen opponent policy.
    Playback,
    /// Playback until `handoff_s`, then the frozen opponent policy (past-version handoff).
    Policy,
}

/// Spot mix of our car (weights, normalized at draw). Default = Emmett's 30 / 40 / 30 (actual / ready / failure) with
/// the ready share on back post, goal line and shadow-back.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Spots {
    pub actual: f32,
    pub goal_line: f32,
    pub back_post: f32,
    pub shadow_back: f32,
    pub front_post: f32,
    /// Double tap: the predicted rebound spot (`rebound_x/y`) +- `rebound_jitter`; seeds without one use goal_line.
    pub backboard_read: f32,
    /// Failure: upfield of the ball, chasing back.
    pub upfield: f32,
    /// Failure: near the side wall on the ball's side, behind the play.
    pub late_side: f32,
}

impl Default for Spots {
    fn default() -> Self {
        Self { actual: 0.30, goal_line: 0.12, back_post: 0.13, shadow_back: 0.13, front_post: 0.02, backboard_read: 0.0, upfield: 0.20, late_side: 0.10 }
    }
}

const SPOT_NAMES: [&str; 8] = ["actual", "goal_line", "back_post", "shadow_back", "front_post", "backboard_read", "upfield", "late_side"];

impl Spots {
    fn weights(&self) -> [f32; 8] {
        [self.actual, self.goal_line, self.back_post, self.shadow_back, self.front_post, self.backboard_read, self.upfield, self.late_side]
    }
}

/// `kind = "galactus_drill"`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct GalactusDrill {
    /// Seed set name: `musty`, `double_tap` (embedded) or any `<set>` with files in `dir`.
    pub set: String,
    /// Load `<dir>/<set>_seeds.csv` + `<dir>/<set>_paths.csv` instead of the embedded bank (Chiefs' next sets).
    pub dir: Option<String>,
    pub attacker: Attacker,
    pub handoff_s: f32,
    /// Event ids that play back through the hit before the handoff (the port does not go for it from there).
    pub full_playback: Vec<String>,
    /// Seed offsets (s) to draw from, e.g. [-1.5]; empty = all (bank weights kept within the subset).
    pub offsets: Vec<f32>,
    pub spots: Spots,
    /// Chance of an x mirror.
    pub mirror: f32,
    /// Our car's pos (uu, x / y) and vel (uu/s) noise, uniform +-.
    pub pos_noise: f32,
    pub vel_noise: f32,
    /// Backboard-read spot jitter (uu, x / y): restitution 0.60 puts the real rebound 175-400 uu off the prediction.
    pub rebound_jitter: f32,
    pub timeout_s: f32,
    pub touch_bonus: f64,
    pub goal_side_bonus: f64,
    /// V2h (Emmett 2026-12-11): raw bonus per step to each defender car that is goal-side of the ball (between it and its
    /// own net, along y) and within @@carry_goal_side_dist@@ of it while the attacker carries the ball on its roof
    /// (@@on_roof@@). 0 = off (V2g / V2g2).
    pub carry_goal_side: f64,
    pub carry_goal_side_dist: f32,
    /// V2j kickoff drill: only a goal or `timeout_s` ends the episode (no save / clear end), so play goes on after the
    /// first touch. false = V2g / V2h.
    pub play_on: bool,
}

impl Default for GalactusDrill {
    fn default() -> Self {
        Self {
            set: "musty".into(),
            dir: None,
            attacker: Attacker::Galactus,
            handoff_s: 1.0,
            full_playback: Vec::new(),
            offsets: Vec::new(),
            spots: Spots::default(),
            mirror: 0.5,
            pos_noise: 60.0,
            vel_noise: 100.0,
            rebound_jitter: 300.0,
            timeout_s: 6.0,
            touch_bonus: 120.0,
            goal_side_bonus: 30.0,
            carry_goal_side: 0.0,
            carry_goal_side_dist: 2000.0,
            play_on: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Body {
    pub pos: Vec3A,
    pub vel: Vec3A,
    pub ang: Vec3A,
}

#[derive(Clone, Copy, Debug)]
pub struct SeedCar {
    pub body: Body,
    pub quat: [f32; 4],
    pub boost: f32,
    pub on_ground: bool,
    pub has_dodge: bool,
}

#[derive(Clone, Debug)]
pub struct Seed {
    pub key: String,
    pub event_id: String,
    pub event_type: String,
    pub offset_s: f32,
    pub weight: f64,
    pub t_hit: f32,
    pub t_wall: Option<f32>,
    pub rebound: Option<[f32; 2]>,
    pub ball: Body,
    pub gal: SeedCar,
    pub our: SeedCar,
}

/// One playback row (seconds since the seed).
#[derive(Clone, Copy, Debug)]
pub struct PathRow {
    pub dt: f32,
    pub ball: Body,
    pub gal: Body,
    pub quat: [f32; 4],
}

/// A loaded seed set.
#[derive(Debug)]
pub struct Bank {
    pub set: &'static str,
    pub seeds: Vec<Seed>,
    pub paths: Vec<Vec<PathRow>>,
    /// Cumulative normalized seed weights (last = 1).
    pub cum: Vec<f64>,
}

const MUSTY_SEEDS: &str = include_str!("../assets/galactus_drill/musty_seeds.csv");
const MUSTY_PATHS: &str = include_str!("../assets/galactus_drill/musty_paths.csv");
const DT_SEEDS: &str = include_str!("../assets/galactus_drill/double_tap_seeds.csv");
const DT_PATHS: &str = include_str!("../assets/galactus_drill/double_tap_paths.csv");

fn csv_rows(text: &str) -> (Vec<String>, Vec<Vec<String>>) {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let head = lines.next().unwrap_or("").split(',').map(str::to_owned).collect();
    (head, lines.map(|l| l.split(',').map(str::to_owned).collect()).collect())
}

/// Parses one bank. Panics with the file / column on bad data (startup only).
#[must_use]
pub fn parse_bank(set: &'static str, seeds_csv: &str, paths_csv: &str) -> Bank {
    let (h, rows) = csv_rows(seeds_csv);
    let col = |k: &str| h.iter().position(|c| c == k).unwrap_or_else(|| panic!("galactus_drill {set}: seeds has no column {k}"));
    let f = |r: &[String], k: &str| -> f32 { r[col(k)].parse().unwrap_or_else(|_| panic!("galactus_drill {set}: {k} = {:?}", r[col(k)])) };
    let opt = |r: &[String], k: &str| -> Option<f32> { r[col(k)].parse().ok() };
    let v3 = |r: &[String], p: &str, q: &str| Vec3A::new(f(r, &format!("{p}_{q}_x")), f(r, &format!("{p}_{q}_y")), f(r, &format!("{p}_{q}_z")));
    let body = |r: &[String], p: &str| Body { pos: v3(r, p, "pos"), vel: v3(r, p, "vel"), ang: v3(r, p, "angvel") };
    let car = |r: &[String], p: &str| SeedCar {
        body: body(r, p),
        quat: norm_quat([f(r, &format!("{p}_quat_x")), f(r, &format!("{p}_quat_y")), f(r, &format!("{p}_quat_z")), f(r, &format!("{p}_quat_w"))]),
        boost: f(r, &format!("{p}_boost")),
        on_ground: f(r, &format!("{p}_on_ground")) > 0.5,
        has_dodge: f(r, &format!("{p}_has_dodge_est")) > 0.5,
    };
    let seeds: Vec<Seed> = rows
        .iter()
        .map(|r| Seed {
            key: r[col("key")].clone(),
            event_id: r[col("event_id")].clone(),
            event_type: r[col("event_type")].clone(),
            offset_s: f(r, "offset_s"),
            weight: f64::from(f(r, "weight")),
            t_hit: f(r, "t_hit_s"),
            t_wall: opt(r, "t_wall_s"),
            rebound: opt(r, "rebound_x").zip(opt(r, "rebound_y")).map(|(x, y)| [x, y]),
            ball: body(r, "ball"),
            gal: car(r, "gal"),
            our: car(r, "our"),
        })
        .collect();
    assert!(!seeds.is_empty(), "galactus_drill {set}: no seeds");
    for s in &seeds {
        // Units (Chiefs' banks): uu, uu/s, rad/s (replay angvel / 100 already applied), boost 0-100.
        for b in [&s.ball, &s.gal.body, &s.our.body] {
            assert!(b.pos.x.abs() <= 4200.0 && b.pos.y.abs() <= 6100.0 && b.pos.z >= 0.0 && b.pos.z <= 2100.0, "galactus_drill {set} {}: pos {:?} not in uu", s.key, b.pos);
        }
        for c in [&s.gal, &s.our] {
            assert!(c.body.ang.length() <= 6.5, "galactus_drill {set} {}: car angvel {:?} not rad/s", s.key, c.body.ang);
            assert!((0.0..=100.5).contains(&c.boost), "galactus_drill {set} {}: boost {}", s.key, c.boost);
        }
        assert!(s.weight >= 0.0 && s.t_hit > 0.0, "galactus_drill {set} {}: weight / t_hit", s.key);
    }
    let (ph, prow) = csv_rows(paths_csv);
    let pc = |k: &str| ph.iter().position(|c| c == k).unwrap_or_else(|| panic!("galactus_drill {set}: paths has no column {k}"));
    let mut by_key: BTreeMap<&str, Vec<PathRow>> = BTreeMap::new();
    for r in &prow {
        let g = |k: &str| -> f32 { r[pc(k)].parse().unwrap_or(0.0) };
        let v = |p: &str, q: &str| Vec3A::new(g(&format!("{p}_{q}_x")), g(&format!("{p}_{q}_y")), g(&format!("{p}_{q}_z")));
        let b = |p: &str| Body { pos: v(p, "pos"), vel: v(p, "vel"), ang: v(p, "angvel") };
        by_key.entry(r[pc("key")].as_str()).or_default().push(PathRow {
            dt: g("dt"),
            ball: b("ball"),
            gal: b("gal"),
            quat: norm_quat([g("gal_quat_x"), g("gal_quat_y"), g("gal_quat_z"), g("gal_quat_w")]),
        });
    }
    let paths: Vec<Vec<PathRow>> = seeds
        .iter()
        .map(|s| {
            let mut p = by_key.remove(s.key.as_str()).unwrap_or_default();
            p.sort_by(|a, b| a.dt.total_cmp(&b.dt));
            assert!(p.len() >= 2, "galactus_drill {set} {}: no playback path", s.key);
            p
        })
        .collect();
    let total: f64 = seeds.iter().map(|s| s.weight).sum();
    assert!(total > 0.0, "galactus_drill {set}: weights sum to 0");
    let mut acc = 0.0;
    let cum = seeds.iter().map(|s| { acc += s.weight / total; acc }).collect();
    Bank { set, seeds, paths, cum }
}

fn norm_quat(q: [f32; 4]) -> [f32; 4] {
    let n = q.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    q.map(|x| x / n)
}

/// Rotation matrix (columns forward, right, up) of a replay quaternion (x, y, z, w), Chiefs' `common.py` formulas.
#[must_use]
pub fn quat_mat(q: [f32; 4]) -> Mat3A {
    let [x, y, z, w] = q;
    Mat3A::from_cols(
        Vec3A::new(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
        Vec3A::new(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
        Vec3A::new(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)),
    )
}

/// The bank of `set` (embedded or `dir`), loaded once per process.
pub fn bank(set: &str, dir: Option<&str>) -> &'static Bank {
    static BANKS: OnceLock<Mutex<Vec<(String, &'static Bank)>>> = OnceLock::new();
    let id = format!("{set}|{}", dir.unwrap_or(""));
    let mut banks = BANKS.get_or_init(|| Mutex::new(Vec::new())).lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, b)) = banks.iter().find(|(k, _)| *k == id) {
        return b;
    }
    let name: &'static str = Box::leak(set.to_owned().into_boxed_str());
    let b = match (set, dir) {
        (_, Some(d)) => {
            let read = |f: &str| std::fs::read_to_string(format!("{d}/{set}_{f}.csv")).unwrap_or_else(|e| panic!("galactus_drill {d}/{set}_{f}.csv: {e}"));
            parse_bank(name, &read("seeds"), &read("paths"))
        }
        ("musty", None) => parse_bank(name, MUSTY_SEEDS, MUSTY_PATHS),
        ("double_tap", None) => parse_bank(name, DT_SEEDS, DT_PATHS),
        (s, None) => panic!("galactus_drill: set {s:?} is not embedded; give dir"),
    };
    let b: &'static Bank = Box::leak(Box::new(b));
    banks.push((id, b));
    b
}

/// Seed frame -> world: optional x mirror, then a 180 deg turn about z when the attacker is orange.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Frame {
    pub mirror: bool,
    pub turn: bool,
}

impl Frame {
    #[must_use]
    pub fn p(self, mut v: Vec3A) -> Vec3A {
        if self.mirror {
            v.x = -v.x;
        }
        if self.turn {
            v.x = -v.x;
            v.y = -v.y;
        }
        v
    }
    /// Angular velocity (a pseudovector: a mirror flips the two components in the mirror plane).
    #[must_use]
    pub fn w(self, mut w: Vec3A) -> Vec3A {
        if self.mirror {
            w.y = -w.y;
            w.z = -w.z;
        }
        if self.turn {
            w.x = -w.x;
            w.y = -w.y;
        }
        w
    }
    /// Orientation (columns forward, right, up); a mirror keeps it right-handed by negating `right`.
    #[must_use]
    pub fn rot(self, m: Mat3A) -> Mat3A {
        let r = self.p(m.y_axis);
        Mat3A::from_cols(self.p(m.x_axis), if self.mirror { -r } else { r }, self.p(m.z_axis))
    }
}

/// Flip state of a car at a state set: `available` = a reset (no timer); else jump and flip spent.
fn set_flip(c: &mut CarState, available: bool) {
    c.has_jumped = !available;
    c.has_double_jumped = !available;
    c.has_flipped = !available;
    c.is_jumping = false;
    c.air_time_since_jump = if available { 0.0 } else { 2.0 };
    // Rust-port artifact (train.rs H2H_KICKOFF_FIX): flip_time 0 pitch-locks air control for 0.3 s.
    c.flip_time = 1.0;
}

fn car_from(frame: Frame, b: &Body, rot: Mat3A, boost: f32) -> CarState {
    let mut c = CarState::DEFAULT;
    c.phys.pos = frame.p(b.pos);
    c.phys.vel = frame.p(b.vel);
    c.phys.ang_vel = frame.w(b.ang);
    c.phys.rot_mat = frame.rot(rot);
    c.boost = boost;
    // Airborne unless the caller says otherwise: `CarState::DEFAULT` reads as on the ground, and RocketGPU's
    // `refresh_car_contacts` is a no-op, so a mid-air seed would turn its first jump press into a ground jump.
    c.set_contact_flags(false, [false; 4]);
    c
}

fn ball_from(frame: Frame, b: &Body) -> BallState {
    let mut s = BallState::DEFAULT;
    s.phys.pos = frame.p(b.pos);
    s.phys.vel = frame.p(b.vel);
    s.phys.ang_vel = frame.w(b.ang);
    s
}

/// Linear interpolation of the path at `t` seconds (clamped to its ends).
#[must_use]
pub fn sample(path: &[PathRow], t: f32) -> PathRow {
    let i = path.partition_point(|r| r.dt <= t);
    if i == 0 {
        return path[0];
    }
    if i >= path.len() {
        return *path.last().expect("path");
    }
    let (a, b) = (&path[i - 1], &path[i]);
    let u = ((t - a.dt) / (b.dt - a.dt).max(1e-4)).clamp(0.0, 1.0);
    let l = |x: Vec3A, y: Vec3A| x + (y - x) * u;
    let lb = |x: &Body, y: &Body| Body { pos: l(x.pos, y.pos), vel: l(x.vel, y.vel), ang: l(x.ang, y.ang) };
    let dot: f32 = a.quat.iter().zip(&b.quat).map(|(p, q)| p * q).sum();
    let s = if dot < 0.0 { -1.0 } else { 1.0 };
    let q = norm_quat([0, 1, 2, 3].map(|k| a.quat[k] + (s * b.quat[k] - a.quat[k]) * u));
    PathRow { dt: t, ball: lb(&a.ball, &b.ball), gal: lb(&a.gal, &b.gal), quat: q }
}

/// Seed-frame time (s) from which Galactus has its flip. flip_reset seeds: the reset is the event (`-offset`);
/// air_musty seeds: the musty follows the reset by 1.40-1.67 s (Chiefs), so the reset is ~1.5 s before the event;
/// otherwise the replay's dodge estimate at spawn.
#[must_use]
pub fn flip_from_s(s: &Seed) -> Option<f32> {
    match s.event_type.as_str() {
        "flip_reset" => Some(-s.offset_s),
        "air_musty" => Some((-s.offset_s - 1.5).max(0.0)),
        _ => s.gal.has_dodge.then_some(0.0),
    }
}

/// The episode end from the post-physics state, in the defender frame (`by` / `vy`: ball y / vel y, + toward our
/// net): goal (conceded when the ball is in our half), save (our touch sends it upfield > 300 uu/s), clear (past
/// midfield, or past the start if that was in their half, by 100 uu), timeout.
fn end_of(scored: bool, def_touch: bool, by: f32, vy: f32, start_side: f32, el: f32, timeout_s: f32) -> Option<End> {
    if scored {
        Some(End::Goal { conceded: by > 0.0 })
    } else if def_touch && vy < -300.0 {
        Some(End::Save)
    } else if by < start_side.min(0.0) - 100.0 {
        Some(End::Clear)
    } else if el >= timeout_s {
        Some(End::Timeout)
    } else {
        None
    }
}

/// [`end_of`] with the save / clear ends dropped for a `play_on` drill.
fn drill_end(end: Option<End>, play_on: bool) -> Option<End> {
    end.filter(|e| !play_on || !matches!(e, End::Save | End::Clear))
}

/// How a drill episode ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Goal { conceded: bool },
    Save,
    Clear,
    Timeout,
}

/// One drill episode, kept in the env's shared info.
#[derive(Clone, Debug)]
pub struct DrillEp {
    pub cfg: std::sync::Arc<GalactusDrill>,
    pub bank: &'static Bank,
    pub seed: usize,
    pub spot: &'static str,
    pub frame: Frame,
    pub attacker: usize,
    pub def_team: u8,
    pub start_tick: u64,
    /// Scripted until this many seconds (`None` once stopped).
    pub playback_until: Option<f32>,
    /// The Galactus port drives the attacker after the playback.
    pub port: bool,
    pub port_ctl: Option<CarControls>,
    pub start_side: f32,
    pub attack_hit: Option<f32>,
    pub touched_first: bool,
    pub goal_side_done: bool,
    pub goal_side: bool,
    /// V2h: steps the attacker carried the ball on its roof, and those a defender was goal-side within range (any car).
    pub carry_steps: u32,
    pub carry_gs_steps: u32,
    pub jump_before_hit: bool,
    /// Double-tap rebound window (Chiefs 2026-12-07): from the ball's backboard hit (|y| >= 4950, z >= 640, after
    /// t_wall - 0.3 s) to Galactus's next touch (or 2 s): did a defender leave the ground (z > 100) / touch the ball.
    pub bb_at: Option<f32>,
    pub rb_closed: bool,
    pub second_touch: bool,
    pub def_air_rb: bool,
    pub def_touch_rb: bool,
    pub end: Option<End>,
    /// `Drill/*` metrics written.
    pub reported: bool,
    /// Defender-team `has_jumped` at the first physics step (jump-before-hit counts rising edges only).
    pub prev_jumped: Option<Vec<bool>>,
    /// Per-car bonus of the last step (raw reward units).
    pub bonus: Vec<f64>,
}

impl DrillEp {
    fn elapsed(&self, tick: u64) -> f32 {
        tick.saturating_sub(self.start_tick) as f32 / TICK_HZ
    }
    /// +1 when the defender's net is at +y.
    fn def_sign(&self) -> f32 {
        if self.def_team == 1 { 1.0 } else { -1.0 }
    }
    fn seed(&self) -> &'static Seed {
        &self.bank.seeds[self.seed]
    }

    /// Playback / port control, before the step's physics. True when the arena state changed (RocketGPU batch envs
    /// must re-upload it).
    pub fn pre_physics(&mut self, arena: &mut Arena, state: &GameState) -> bool {
        if self.end.is_some() || self.attacker >= arena.num_cars() {
            return false;
        }
        if self.prev_jumped.is_none() {
            self.prev_jumped = Some((0..arena.num_cars()).map(|i| arena.get_car_state(i).has_jumped).collect());
        }
        let el = self.elapsed(arena.tick_count());
        let s = self.seed();
        if let Some(until) = self.playback_until {
            if el < until {
                let row = sample(&self.bank.paths[self.seed], el);
                arena.set_ball_state(ball_from(self.frame, &row.ball));
                let mut c = car_from(self.frame, &row.gal, quat_mat(row.quat), arena.get_car_state(self.attacker).boost);
                set_flip(&mut c, flip_from_s(s).is_some_and(|t| el >= t));
                c.controls = *arena.get_car_controls(self.attacker);
                arena.set_car_state_full(self.attacker, c);
                return true;
            }
            self.playback_until = None;
            let avail = flip_from_s(s).is_some_and(|t| el >= t);
            arena.edit_car_state_full(self.attacker, |c| set_flip(c, avail));
            if !self.port {
                return true;
            }
        }
        if !self.port {
            return false;
        }
        // Galactus decides on this step's state; its tick-skip-8 / delay-7 action lands one step later here.
        let now = port_controls(state, self.attacker);
        if let Some(c) = self.port_ctl.replace(now.unwrap_or_default()) {
            arena.set_car_controls(self.attacker, c);
        } else if let Some(c) = now {
            arena.set_car_controls(self.attacker, c);
        }
        false
    }

    /// After the step's physics, before rewards: touches, bonuses, the end.
    pub fn update(&mut self, gs: &GameState) {
        self.bonus.clear();
        self.bonus.resize(gs.cars.len(), 0.0);
        if self.end.is_some() {
            return;
        }
        let el = self.elapsed(gs.tick_count);
        let s = self.seed();
        let cfg = self.cfg.clone();
        let sign = self.def_sign();
        let t_open = s.t_wall.filter(|&w| w > 0.0).unwrap_or(0.0);
        let mut def_touch: Option<usize> = None;
        for e in &gs.events {
            if let ArenaEvent::CarHitBall(h) = e {
                let i = h.car_idx;
                if i == self.attacker {
                    if self.attack_hit.is_none() && el >= s.t_hit - HIT_EARLY_S {
                        self.attack_hit = Some(el);
                    }
                } else if gs.cars.get(i).is_some_and(|(ci, _)| ci.team as u8 == self.def_team) {
                    def_touch.get_or_insert(i);
                }
            }
        }
        // double-tap rebound window
        let bp = gs.ball.phys.pos;
        if self.bb_at.is_none() && s.t_wall.is_some_and(|w| el >= w - 0.3) && bp.y.abs() >= 4950.0 && bp.z >= 640.0 {
            self.bb_at = Some(el);
        }
        if let (Some(b), false) = (self.bb_at, self.rb_closed) {
            let gal_touch = gs.events.iter().any(|e| matches!(e, ArenaEvent::CarHitBall(h) if h.car_idx == self.attacker));
            if gal_touch && el > b {
                self.second_touch = true;
                self.rb_closed = true;
            } else if el > b + 2.0 {
                self.rb_closed = true;
            } else {
                for (i, (ci, c)) in gs.cars.iter().enumerate() {
                    if ci.team as u8 == self.def_team && i != self.attacker {
                        self.def_air_rb |= c.phys.pos.z > 100.0;
                        self.def_touch_rb |= def_touch == Some(i);
                    }
                }
            }
        }
        let window_closed = self.attack_hit.is_some() || el > s.t_hit + 0.3;
        let prev = self.prev_jumped.get_or_insert_with(|| vec![false; gs.cars.len()]);
        prev.resize(gs.cars.len(), false);
        for (i, (ci, c)) in gs.cars.iter().enumerate() {
            let jumped = c.has_jumped && !prev[i];
            prev[i] = c.has_jumped;
            if ci.team as u8 == self.def_team && !window_closed && (jumped || (def_touch == Some(i) && !c.is_on_ground())) {
                self.jump_before_hit = true;
            }
        }
        if let Some(i) = def_touch {
            self.playback_until = None;
            if !self.touched_first && !window_closed && el >= t_open {
                self.touched_first = true;
                self.bonus[i] += cfg.touch_bonus;
            }
        }
        if !self.goal_side_done && (self.attack_hit.is_some() || el >= s.t_hit) {
            self.goal_side_done = true;
            let by = gs.ball.phys.pos.y;
            for (i, (ci, c)) in gs.cars.iter().enumerate() {
                if ci.team as u8 == self.def_team && (c.phys.pos.y - by) * sign > 0.0 {
                    self.goal_side = true;
                    self.bonus[i] += cfg.goal_side_bonus;
                }
            }
        }
        // V2h: the attacker carries the ball on its roof -> pay the goal-side defenders (small, per step)
        if let Some((_, att)) = gs.cars.get(self.attacker) {
            if on_roof(gs.ball.phys.pos, att.phys.pos, att.is_on_ground()) {
                self.carry_steps += 1;
                let mut any = false;
                for (i, (ci, c)) in gs.cars.iter().enumerate() {
                    if i != self.attacker
                        && ci.team as u8 == self.def_team
                        && goal_side_in_range(gs.ball.phys.pos, c.phys.pos, sign, cfg.carry_goal_side_dist)
                    {
                        any = true;
                        self.bonus[i] += cfg.carry_goal_side;
                    }
                }
                self.carry_gs_steps += u32::from(any);
            }
        }
        self.end = drill_end(end_of(
            gs.is_ball_scored(),
            def_touch.is_some(),
            gs.ball.phys.pos.y * sign,
            gs.ball.phys.vel.y * sign,
            self.start_side,
            el,
            cfg.timeout_s,
        ), cfg.play_on);
    }

    /// Terminal (save / clear; goals end through OnGoal).
    #[must_use]
    pub fn terminal(&self) -> bool {
        matches!(self.end, Some(End::Save | End::Clear))
    }
    #[must_use]
    pub fn timed_out(&self) -> bool {
        self.end == Some(End::Timeout)
    }

    /// `Drill/<set> *` metrics of a finished (or abandoned) episode: (name, value).
    #[must_use]
    pub fn metrics(&self) -> Vec<(String, f64)> {
        let set = self.bank.set;
        let b = |x: bool| f64::from(u8::from(x));
        let end = self.end.unwrap_or(End::Timeout);
        let off = self.bank.seeds.get(self.seed).map_or(f32::NAN, |s| s.offset_s);
        let conceded = end == End::Goal { conceded: true };
        let mut m = vec![
            (format!("Drill/{set} concede rate"), b(end == End::Goal { conceded: true })),
            (format!("Drill/{set} touch-first rate"), b(self.touched_first)),
            (format!("Drill/{set} goal-side at hit rate"), b(self.goal_side)),
            (format!("Drill/{set} save rate"), b(end == End::Save)),
            (format!("Drill/{set} clear rate"), b(end == End::Clear)),
            (format!("Drill/{set} timeout rate"), b(end == End::Timeout)),
            (format!("Drill/{set} jump or aerial contact before hit rate"), b(self.jump_before_hit)),
            (format!("Drill/{set} attacker hit rate"), b(self.attack_hit.is_some())),
            (format!("Drill/{set} port share"), b(self.port)),
            (format!("Drill/{set} carry rate"), b(self.carry_steps > 0)),
            (format!("Drill/{set} concede rate @{}", self.spot), b(end == End::Goal { conceded: true })),
        ];
        if set == "double_tap" {
            for tag in [String::new(), format!(" @{}", self.spot)] {
                m.push((format!("Drill/{set} rebound window rate{tag}"), b(self.bb_at.is_some())));
                m.push((format!("Drill/{set} second touch rate{tag}"), b(self.second_touch)));
                m.push((format!("Drill/{set} def airborne in rebound window rate{tag}"), b(self.def_air_rb)));
                m.push((format!("Drill/{set} def touch in rebound window rate{tag}"), b(self.def_touch_rb)));
            }
        }
        if self.carry_steps > 0 {
            m.push((format!("Drill/{set} carry goal-side share"), f64::from(self.carry_gs_steps) / f64::from(self.carry_steps)));
        }
        // Emmett (2026-12-07): how often the goal-side / touch bonuses fire, by spawn spot, seed offset and both.
        for tag in [self.spot.to_string(), format!("off{off:.1}"), format!("{}_off{off:.1}", self.spot)] {
            m.push((format!("Drill/{set} goal-side at hit rate @{tag}"), b(self.goal_side)));
            m.push((format!("Drill/{set} touch-first rate @{tag}"), b(self.touched_first)));
            if !tag.starts_with(self.spot) || tag.contains("_off") {
                m.push((format!("Drill/{set} concede rate @{tag}"), b(conceded)));
            }
        }
        m
    }
}

/// The ball rides the attacker's roof: within 220 uu horizontally, 80-260 uu above the car's origin, car on the ground
/// (ball radius 93, roof ~ 55 uu above the origin).
/// shortcut: a position box (no contact normal): a ball rolling over the hood or trunk counts; fine for a small shaping term.
#[must_use]
pub fn on_roof(ball: Vec3A, car: Vec3A, car_on_ground: bool) -> bool {
    let d = ball - car;
    car_on_ground && (d.x * d.x + d.y * d.y) <= 220.0 * 220.0 && (80.0..=260.0).contains(&d.z)
}

/// A defender is goal-side of the ball (between it and the net it defends, along y; `sign` = +1 when that net is at +y)
/// and within `range` of it.
#[must_use]
pub fn goal_side_in_range(ball: Vec3A, def: Vec3A, sign: f32, range: f32) -> bool {
    (def.y - ball.y) * sign > 0.0 && (def - ball).length() <= range
}

/// The Galactus port's greedy controls for car `car` (`None` without the port: feature `torch` off or no weights in
/// `INDOCOCO_GALACTUS_DIR`).
#[cfg(feature = "torch")]
#[must_use]
pub fn port_controls(state: &GameState, car: usize) -> Option<CarControls> {
    use crate::galactus as gx;
    let p = port()?;
    let pred = gx::ball_prediction(&state.ball);
    let obs = gx::build_obs_with_pred(state, car, &pred, true);
    let mut mask = vec![false; gx::N_ACTIONS];
    gx::action_mask(&state.cars[car].1, &mut mask);
    let a = gx::masked_argmax(&p.logits(&obs, 1), &mask, 1)[0];
    Some(gx::controls_of(a))
}

#[cfg(not(feature = "torch"))]
#[must_use]
pub fn port_controls(_state: &GameState, _car: usize) -> Option<CarControls> {
    None
}

/// The process-wide Galactus port on the CPU (flex) device.
#[cfg(feature = "torch")]
fn port() -> Option<&'static crate::galactus::GalactusPolicy> {
    static P: OnceLock<Option<crate::galactus::GalactusPolicy>> = OnceLock::new();
    P.get_or_init(|| {
        let dir = std::env::var("INDOCOCO_GALACTUS_DIR").ok()?;
        match crate::galactus::GalactusPolicy::load(std::path::Path::new(&dir), &burn::tensor::Device::flex()) {
            Ok(p) => Some(p),
            Err(e) => {
                eprintln!("galactus_drill: no Galactus port ({dir}: {e}); attacker falls back to playback");
                None
            }
        }
    })
    .as_ref()
}

/// True when the Galactus port is loadable.
#[must_use]
pub fn port_available() -> bool {
    #[cfg(feature = "torch")]
    {
        port().is_some()
    }
    #[cfg(not(feature = "torch"))]
    {
        false
    }
}

/// A seed index by bank weight, restricted to `offsets` if non-empty (rejection; panics if none match, a config error).
fn pick_offset(bank: &Bank, offsets: &[f32], mut u: impl FnMut() -> f64) -> usize {
    assert!(offsets.is_empty() || bank.seeds.iter().any(|s| offsets.iter().any(|o| (o - s.offset_s).abs() < 1e-3)), "{}: no seed at offsets {offsets:?}", bank.set);
    loop {
        let i = pick(&bank.cum, u());
        if offsets.is_empty() || offsets.iter().any(|o| (o - bank.seeds[i].offset_s).abs() < 1e-3) {
            return i;
        }
    }
}

fn pick(cum: &[f64], u: f64) -> usize {
    cum.iter().position(|&c| u < c).unwrap_or(cum.len() - 1)
}

/// Our car at spot `k` (seed frame: the defended net at +y, Galactus attacking +y).
fn our_spot(k: usize, s: &Seed, cfg: &GalactusDrill, u: &mut dyn FnMut() -> f32) -> (Vec3A, Vec3A, Vec3A, Option<Mat3A>) {
    let b = s.ball.pos;
    let side = if b.x >= 0.0 { 1.0 } else { -1.0 };
    let goal = Vec3A::new(0.0, GOAL_Y, CAR_Z);
    let face_ball = |p: Vec3A| (b - p).normalize_or_zero();
    let pm = |r: f32, u: &mut dyn FnMut() -> f32| (u() * 2.0 - 1.0) * r;
    let gp = |p: Vec3A| (p, face_ball(p), Vec3A::ZERO, None);
    match SPOT_NAMES[k] {
        "actual" => (s.our.body.pos, Vec3A::ZERO, s.our.body.vel, Some(quat_mat(s.our.quat))),
        "goal_line" => gp(Vec3A::new((b.x * 0.25).clamp(-700.0, 700.0) + pm(150.0, u), GOAL_Y - 120.0, CAR_Z)),
        "back_post" => gp(Vec3A::new(-side * (650.0 + 200.0 * u()), GOAL_Y - 250.0, CAR_Z)),
        "front_post" => gp(Vec3A::new(side * (650.0 + 200.0 * u()), GOAL_Y - 250.0, CAR_Z)),
        "shadow_back" => {
            let d = 1200.0 + 1000.0 * u();
            let mut p = goal + (Vec3A::new(b.x, b.y, CAR_Z) - goal).normalize_or_zero() * d;
            p.y = p.y.min(GOAL_Y - 300.0);
            p.z = CAR_Z;
            (p, Vec3A::Y, Vec3A::Y * (600.0 + 600.0 * u()), None)
        }
        "backboard_read" => match s.rebound {
            Some([x, y]) => {
                let j = cfg.rebound_jitter;
                let p = Vec3A::new(x + pm(j, u), (y + pm(j, u)).min(GOAL_Y - 150.0), CAR_Z);
                (p, face_ball(p), Vec3A::ZERO, None)
            }
            None => our_spot(1, s, cfg, u),
        },
        "upfield" => {
            let p = Vec3A::new(b.x + pm(1500.0, u), b.y - 800.0 - 1200.0 * u(), CAR_Z);
            (p, Vec3A::Y, Vec3A::Y * (800.0 + 800.0 * u()), None)
        }
        _ => {
            let p = Vec3A::new(side * 3700.0, b.y - 1500.0 * u(), CAR_Z);
            (p, Vec3A::Y, Vec3A::Y * (1000.0 + 700.0 * u()), None)
        }
    }
}

impl<SI: SharedInfoRng + SetterLog> StateSetter<SI> for GalactusDrill {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI) {
        arena.reset_to_random_kickoff(None);
        let bank = bank(&self.set, self.dir.as_deref());
        let opp = with_current_opponent(|o| o.map(|(_, t)| t));
        let rng = shared_info.rng();
        let attacker = crate::team_setters::carrier_team(opp, rng.random_range(0.0f32..1.0));
        let frame = Frame { mirror: rng.random_range(0.0f32..1.0) < self.mirror, turn: attacker == 1 };
        let si = pick_offset(bank, &self.offsets, || rng.random_range(0.0f64..1.0));
        let s = &bank.seeds[si];
        let w = self.spots.weights();
        let tot: f32 = w.iter().sum();
        let mut x = rng.random_range(0.0..tot.max(1e-6));
        let k = w.iter().position(|&wi| { if x < wi { true } else { x -= wi; false } }).unwrap_or(0);
        let mut u = || rng.random_range(0.0f32..1.0);
        let (mut pos, face, mut vel, rot) = our_spot(k, s, self, &mut u);
        let (pn, vn) = (self.pos_noise, self.vel_noise);
        pos += Vec3A::new((u() * 2.0 - 1.0) * pn, (u() * 2.0 - 1.0) * pn, 0.0);
        pos.x = pos.x.clamp(-3900.0, 3900.0);
        pos.y = pos.y.clamp(-5000.0, GOAL_Y - 100.0);
        vel += Vec3A::new((u() * 2.0 - 1.0) * vn, (u() * 2.0 - 1.0) * vn, 0.0);
        arena.set_ball_state(ball_from(frame, &s.ball));
        let mut gal = car_from(frame, &s.gal.body, quat_mat(s.gal.quat), s.gal.boost);
        set_flip(&mut gal, flip_from_s(s).is_some_and(|t| t <= 0.0));
        if s.gal.on_ground {
            gal.set_contact_flags(true, [true; 4]);
        }
        arena.set_car_state_full(attacker, gal);
        let defender = 1 - attacker;
        let grounded = rot.is_none() || s.our.on_ground;
        let mut our = car_from(frame, &Body { pos, vel, ang: if rot.is_some() { s.our.body.ang } else { Vec3A::ZERO } }, rot.unwrap_or_else(|| face_xy(face)), if rot.is_some() { s.our.boost } else { 33.0 + 34.0 * u() });
        set_flip(&mut our, grounded || s.our.has_dodge);
        if grounded {
            our.set_contact_flags(true, [true; 4]);
        }
        arena.set_car_state_full(defender, our);
        if grounded {
            arena.refresh_car_contacts(defender);
        }
        let port = self.attacker == Attacker::Galactus && port_available();
        let full = self.attacker == Attacker::Playback || self.full_playback.iter().any(|e| *e == s.event_id);
        let path_end = bank.paths[si].last().map_or(0.0, |r| r.dt);
        shared_info.start_drill(DrillEp {
            cfg: std::sync::Arc::new(self.clone()),
            bank,
            seed: si,
            spot: SPOT_NAMES[k],
            frame,
            attacker,
            def_team: defender as u8,
            start_tick: arena.tick_count(),
            playback_until: Some(if full || !port && self.attacker == Attacker::Galactus { path_end } else { self.handoff_s.min(path_end) }),
            port,
            port_ctl: None,
            start_side: s.ball.pos.y * if frame.turn { -1.0 } else { 1.0 } * if defender == 1 { 1.0 } else { -1.0 },
            attack_hit: None,
            touched_first: false,
            goal_side_done: false,
            goal_side: false,
            carry_steps: 0,
            carry_gs_steps: 0,
            bb_at: None,
            rb_closed: false,
            second_touch: false,
            def_air_rb: false,
            def_touch_rb: false,
            jump_before_hit: false,
            end: None,
            reported: false,
            prev_jumped: None,
            bonus: Vec::new(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roof_carry_and_goal_side_predicates() {
        let car = Vec3A::new(0.0, 0.0, 17.0);
        assert!(on_roof(Vec3A::new(50.0, 0.0, 150.0), car, true), "ball on the roof");
        assert!(!on_roof(Vec3A::new(50.0, 0.0, 150.0), car, false), "attacker airborne");
        assert!(!on_roof(Vec3A::new(400.0, 0.0, 150.0), car, true), "ball 400 uu to the side");
        assert!(!on_roof(Vec3A::new(0.0, 0.0, 600.0), car, true), "ball far above");
        let ball = Vec3A::new(0.0, 1000.0, 150.0);
        // defender's net at -y (sign -1): goal-side = smaller y than the ball
        assert!(goal_side_in_range(ball, Vec3A::new(0.0, -500.0, 17.0), -1.0, 2000.0));
        assert!(!goal_side_in_range(ball, Vec3A::new(0.0, 1800.0, 17.0), -1.0, 2000.0), "upfield of the ball");
        assert!(!goal_side_in_range(ball, Vec3A::new(0.0, -2500.0, 17.0), -1.0, 2000.0), "out of range");
    }

    #[test]
    fn offsets_filter_draws_only_those_seeds() {
        let mut x = 0.0f64;
        let mut u = move || {
            x = (x + 0.618_033_988_7) % 1.0;
            x
        };
        let b = bank("double_tap", None);
        for _ in 0..500 {
            let i = pick_offset(b, &[-0.5, -1.0], &mut u);
            assert!([-0.5f32, -1.0].contains(&b.seeds[i].offset_s));
        }
        let m = bank("musty", None);
        assert!((0..100).all(|_| m.seeds[pick_offset(m, &[-1.5], &mut u)].offset_s == -1.5));
    }

    #[test]
    fn banks_load_in_units_with_normalized_weights() {
        for set in ["musty", "double_tap"] {
            let b = bank(set, None);
            assert!((b.cum.last().copied().unwrap() - 1.0).abs() < 1e-9, "{set}: weights normalize to 1");
            assert!(b.cum.windows(2).all(|w| w[1] >= w[0]));
            for (s, p) in b.seeds.iter().zip(&b.paths) {
                // Galactus attacks +y in the bank (the defended net is +y): a musty moves the ball toward it by the hit
                // (seeds can start on a wall deep in Galactus's own half); a double tap is off our backboard.
                let at_hit = p.iter().find(|q| q.dt >= s.t_hit).unwrap();
                assert!(if set == "musty" { at_hit.ball.pos.y > s.ball.pos.y } else { at_hit.ball.pos.y > 2000.0 }, "{}: ball y {} -> {}", s.key, s.ball.pos.y, at_hit.ball.pos.y);
                // The playback starts at the seed state.
                assert!(p[0].dt.abs() < 0.04 && p[0].gal.pos.distance(s.gal.body.pos) < 60.0, "{}", s.key);
                assert!(p.last().unwrap().dt >= s.t_hit, "{}: path ends before the hit", s.key);
            }
        }
        let m = bank("musty", None);
        assert_eq!(m.seeds.len(), 28);
        assert!(m.seeds.iter().all(|s| s.offset_s == -1.0 || s.offset_s == -1.5));
        assert!(m.seeds.iter().all(|s| s.event_id != "V2e_79470M#5"), "goal-mouth musty excluded");
        let d = bank("double_tap", None);
        let dt: f64 = d.seeds.iter().filter(|s| s.event_type == "double_tap").map(|s| s.weight).sum();
        assert!((dt - 0.5).abs() < 1e-3, "true double taps get half the draws: {dt}");
    }

    #[test]
    fn frame_keeps_rotations_right_handed_and_spin_consistent() {
        let q = norm_quat([0.3, -0.2, 0.5, 0.78]);
        let m = quat_mat(q);
        let w = Vec3A::new(1.3, -2.1, 0.7);
        let dt = 1e-3;
        // d/dt R = [w]x R: compare a small step in the seed frame mapped to the world against the mapped spin.
        let step = |m: Mat3A, w: Vec3A| Mat3A::from_axis_angle(w.normalize().into(), w.length() * dt) * m;
        for (mirror, turn) in [(false, false), (true, false), (false, true), (true, true)] {
            let f = Frame { mirror, turn };
            let r = f.rot(m);
            assert!((r.determinant() - 1.0).abs() < 1e-4, "{f:?} det {}", r.determinant());
            let a = f.rot(step(m, w));
            let b = step(r, f.w(w));
            for (x, y) in [(a.x_axis, b.x_axis), (a.y_axis, b.y_axis), (a.z_axis, b.z_axis)] {
                assert!(x.distance(y) < 1e-4, "{f:?}: {x:?} vs {y:?}");
            }
        }
    }

    #[test]
    fn sample_interpolates_and_clamps() {
        let row = |dt: f32, x: f32| PathRow { dt, ball: Body { pos: Vec3A::new(x, 0.0, 93.0), ..Body::default() }, gal: Body::default(), quat: [0.0, 0.0, 0.0, 1.0] };
        let p = [row(0.0, 0.0), row(0.1, 10.0)];
        assert!((sample(&p, 0.05).ball.pos.x - 5.0).abs() < 1e-4);
        assert_eq!(sample(&p, 1.0).ball.pos.x, 10.0);
        assert_eq!(sample(&p, -1.0).ball.pos.x, 0.0);
    }

    #[test]
    fn play_on_drops_save_and_clear_only() {
        for e in [End::Save, End::Clear] {
            assert_eq!(drill_end(Some(e), true), None);
            assert_eq!(drill_end(Some(e), false), Some(e));
        }
        for e in [End::Goal { conceded: true }, End::Goal { conceded: false }, End::Timeout] {
            assert_eq!(drill_end(Some(e), true), Some(e));
        }
        assert_eq!(drill_end(None, true), None);
    }

    #[test]
    fn episode_ends_on_goal_save_clear_or_timeout() {
        let e = |scored, touch, by, vy, el| end_of(scored, touch, by, vy, 2000.0, el, 4.0);
        assert_eq!(e(true, false, 5200.0, 0.0, 1.0), Some(End::Goal { conceded: true }));
        assert_eq!(e(true, false, -5200.0, 0.0, 1.0), Some(End::Goal { conceded: false }));
        // A save needs our touch: the same upfield ball without it is not one.
        assert_eq!(e(false, true, 3000.0, -800.0, 1.0), Some(End::Save));
        assert_eq!(e(false, false, 3000.0, -800.0, 1.0), None);
        assert_eq!(e(false, false, -150.0, 0.0, 1.0), Some(End::Clear));
        assert_eq!(end_of(false, false, -150.0, 0.0, -1000.0, 1.0, 4.0), None, "start in their half: clear past it");
        assert_eq!(e(false, false, 3000.0, 0.0, 4.0), Some(End::Timeout));
        assert_eq!(e(false, false, 3000.0, 0.0, 3.9), None);
    }

    #[test]
    fn flip_state_is_explicit() {
        let mut c = CarState::DEFAULT;
        c.has_jumped = true;
        set_flip(&mut c, true);
        assert!(!c.has_jumped && !c.has_flipped && !c.has_double_jumped && c.air_time_since_jump == 0.0);
        set_flip(&mut c, false);
        assert!(c.has_jumped && c.has_flipped && c.has_double_jumped);
        let m = bank("musty", None);
        for s in &m.seeds {
            let t = flip_from_s(s).expect("musty seeds always get a flip");
            if s.event_type == "flip_reset" {
                assert!((t + s.offset_s).abs() < 1e-6, "{}: reset at the event", s.key);
            }
        }
    }

    /// V2j kickoff bank: 5 kickoff spawns, ball at rest on the centre spot, both cars grounded with a flip, facing the
    /// ball, ours the point reflection of Galactus's.
    #[test]
    fn kickoff_bank_parses() {
        let b = parse_bank("kickoff", include_str!("../assets/galactus_drill/kickoff_seeds.csv"), include_str!("../assets/galactus_drill/kickoff_paths.csv"));
        assert_eq!(b.seeds.len(), 5);
        for s in &b.seeds {
            assert!(s.ball.pos.x == 0.0 && s.ball.pos.y == 0.0 && s.ball.vel.length() == 0.0);
            assert!(s.gal.on_ground && s.our.on_ground && s.gal.has_dodge && s.our.has_dodge);
            assert!((s.our.body.pos + s.gal.body.pos).with_z(0.0).length() < 1e-3 && s.gal.body.pos.y < -2000.0);
            for c in [&s.gal, &s.our] {
                let f = quat_mat(c.quat).x_axis;
                assert!(f.dot((s.ball.pos - c.body.pos).with_z(0.0).normalize()) > 0.99, "{} faces the ball", s.key);
            }
        }
    }
}
