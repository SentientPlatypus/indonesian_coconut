//! Training-only critic inputs (TM12). The actor, the observation, and the
//! exported `.bpk` stay unchanged. Default is off (`extra_inputs` empty).
//!
//! Supported names: `role_onehot`, `eta_rank`, `mate_roles`, and (KWI-34)
//! `global_cars`, the MAPPO-style centralized block. The hysteretic
//! [`RoleTracker`] uses the same [`RoleParams`] as the rewards.
//!
//! `global_cars` ([`GLOBAL_WIDTH`] = 6 x [`GLOBAL_SLOT`] + [`GLOBAL_FLAGS`]):
//! per-car (V_i, no team value) agent-specific global state, fixed width in
//! 1v1/2v2/3v3. Slots: 0 = self; 1-2 = teammates in role order (First,
//! Second, Last, then demoed), padded; 3-5 = opponents by ETA to the ball
//! (living first), padded. Empty slots are all zero. Field-frame terms are
//! mirrored (x, y) for orange like the actor obs.

use std::sync::OnceLock;

use crate::state::StateView;
use crate::team::{Role, RoleParams, RoleTracker, eta_to_ball};

const ROLE_ONEHOT: usize = 3;
const ETA_RANK: usize = 1;
const MATE_ROLES: usize = 6; // 2 teammates * 3 one-hot
const MAX_MATES: usize = 2;
/// KWI-34 floats per car slot in `global_cars`.
pub const GLOBAL_SLOT: usize = 28;
/// Car slots in `global_cars`: self, 2 teammates, 3 opponents.
pub const GLOBAL_CARS: usize = 6;
/// Trailing flags: kickoff pending, self is the kickoff taker, teammates / 2,
/// opponents / 3.
pub const GLOBAL_FLAGS: usize = 4;
pub const GLOBAL_WIDTH: usize = GLOBAL_CARS * GLOBAL_SLOT + GLOBAL_FLAGS;

#[derive(Clone, Debug, Default)]
pub struct CriticExtraConfig {
    pub role_onehot: bool,
    pub eta_rank: bool,
    pub mate_roles: bool,
    pub global_cars: bool,
    pub roles: RoleParams,
}

impl CriticExtraConfig {
    pub fn from_names(names: &[String], roles: RoleParams) -> Result<Self, String> {
        let mut c = Self { roles, ..Self::default() };
        for n in names {
            match n.as_str() {
                "role_onehot" => c.role_onehot = true,
                "eta_rank" => c.eta_rank = true,
                "mate_roles" => c.mate_roles = true,
                "global_cars" => c.global_cars = true,
                other => {
                    return Err(format!(
                        "[critic].extra_inputs unknown {other:?}; expected role_onehot, eta_rank, mate_roles, global_cars"
                    ));
                }
            }
        }
        Ok(c)
    }

    pub fn width(&self) -> usize {
        (if self.role_onehot { ROLE_ONEHOT } else { 0 })
            + (if self.eta_rank { ETA_RANK } else { 0 })
            + (if self.mate_roles { MATE_ROLES } else { 0 })
            + (if self.global_cars { GLOBAL_WIDTH } else { 0 })
    }

    pub fn is_empty(&self) -> bool {
        self.width() == 0
    }
}

static CFG: OnceLock<CriticExtraConfig> = OnceLock::new();

/// Install the process-wide critic-extra config. Call once at trainer start.
/// Subsequent calls with the same width are ignored; a different width panics.
pub fn install(names: &[String], roles: RoleParams) {
    let cfg = CriticExtraConfig::from_names(names, roles).unwrap_or_else(|e| panic!("{e}"));
    match CFG.set(cfg.clone()) {
        Ok(()) => {
            if !cfg.is_empty() {
                println!(
                    "CRITIC extra_inputs {:?} width {}",
                    names, cfg.width()
                );
            }
        }
        Err(prev) => {
            assert_eq!(
                prev.width(),
                cfg.width(),
                "critic extra width changed mid-process ({} -> {})",
                prev.width(),
                cfg.width()
            );
        }
    }
}

pub fn config() -> CriticExtraConfig {
    CFG.get().cloned().unwrap_or_default()
}

pub fn width() -> usize {
    config().width()
}

fn role_onehot(role: Role) -> [f32; 3] {
    match role {
        Role::First => [1.0, 0.0, 0.0],
        Role::Second => [0.0, 1.0, 0.0],
        Role::Last => [0.0, 0.0, 1.0],
        Role::Out => [0.0, 0.0, 0.0],
    }
}

/// Per-car critic extras for `view`, advancing `tracker` once (same call
/// pattern as the rewards). Width is [`CriticExtraConfig::width`].
pub fn compute(tracker: &mut RoleTracker, view: &StateView) -> Vec<Vec<f32>> {
    compute_with(&config(), tracker, view)
}

/// [`compute`] for an explicit config (tests use this; the trainer uses the
/// process-wide one).
pub fn compute_with(cfg: &CriticExtraConfig, tracker: &mut RoleTracker, view: &StateView) -> Vec<Vec<f32>> {
    let n = view.cars.len();
    if cfg.is_empty() {
        return vec![Vec::new(); n];
    }
    let roles = tracker.update(view).to_vec();
    let mut out = vec![Vec::with_capacity(cfg.width()); n];
    let eta = if cfg.eta_rank || cfg.global_cars {
        (0..n).map(|i| eta_to_ball(view, i)).collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    for i in 0..n {
        if cfg.role_onehot {
            out[i].extend_from_slice(&role_onehot(roles[i]));
        }
        if cfg.eta_rank {
            // Rank among living teammates by ETA (0 = shortest). Demoed / alone = 0.
            // Normalized by 2 so 3v3 ranks sit in [0, 1].
            let team = view.cars[i].team;
            let mut ranks: Vec<usize> = (0..n)
                .filter(|&j| view.cars[j].team == team && !view.cars[j].is_demoed())
                .collect();
            ranks.sort_by(|&a, &b| eta[a].partial_cmp(&eta[b]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
            let v = if view.cars[i].is_demoed() {
                0.0
            } else {
                ranks.iter().position(|&j| j == i).unwrap_or(0) as f32 / 2.0
            };
            out[i].push(v);
        }
        if cfg.mate_roles {
            let team = view.cars[i].team;
            let mates: Vec<usize> = (0..n).filter(|&j| j != i && view.cars[j].team == team).collect();
            for k in 0..MAX_MATES {
                let row = mates.get(k).map(|&j| role_onehot(roles[j])).unwrap_or([0.0; 3]);
                out[i].extend_from_slice(&row);
            }
        }
        if cfg.global_cars {
            global_block(&mut out[i], view, &roles, &eta, i);
        }
        // Self-check: a wrong row width would silently misalign the critic.
        assert_eq!(out[i].len(), cfg.width(), "critic extra row width");
    }
    out
}

const ANG_VEL_COEF: f64 = 1.0 / 5.5;
const POS_COEF: f64 = 1.0 / 4096.0;
const VEL_COEF: f64 = 1.0 / 2300.0;
/// ETA is clamped to this many seconds and scaled to [0, 1].
const ETA_CAP: f64 = 6.0;

fn role_order(r: Role) -> u8 {
    match r {
        Role::First => 0,
        Role::Second => 1,
        Role::Last => 2,
        Role::Out => 3,
    }
}

/// Mirror (x, y) for orange, like the actor obs.
fn mirror(v: glam::DVec3, invert: bool) -> glam::DVec3 {
    if invert { glam::DVec3::new(-v.x, -v.y, v.z) } else { v }
}

/// KWI-34 slot order for car `i`: self, teammates (role order), opponents
/// (ETA order, living first). `None` = padding.
#[must_use]
pub fn global_order(view: &StateView, roles: &[Role], eta: &[f64], i: usize) -> [Option<usize>; GLOBAL_CARS] {
    let n = view.cars.len();
    let team = view.cars[i].team;
    let role = |j: usize| roles.get(j).copied().unwrap_or(Role::Out);
    let mut mates: Vec<usize> = (0..n).filter(|&j| j != i && view.cars[j].team == team).collect();
    mates.sort_by_key(|&j| (role_order(role(j)), j));
    let mut opps: Vec<usize> = (0..n).filter(|&j| view.cars[j].team != team).collect();
    opps.sort_by(|&a, &b| {
        view.cars[a]
            .is_demoed()
            .cmp(&view.cars[b].is_demoed())
            .then(eta[a].partial_cmp(&eta[b]).unwrap_or(std::cmp::Ordering::Equal))
            .then(a.cmp(&b))
    });
    let mut out = [None; GLOBAL_CARS];
    out[0] = Some(i);
    for (k, &j) in mates.iter().take(MAX_MATES).enumerate() {
        out[1 + k] = Some(j);
    }
    for (k, &j) in opps.iter().take(3).enumerate() {
        out[3 + k] = Some(j);
    }
    out
}

fn global_block(o: &mut Vec<f32>, view: &StateView, roles: &[Role], eta: &[f64], i: usize) {
    let me = &view.cars[i];
    let invert = me.is_orange();
    let (fwd, up) = (me.forward, me.up);
    let side = fwd.cross(up);
    let push3 = |o: &mut Vec<f32>, v: glam::DVec3, k: f64| {
        o.extend([(v.x * k) as f32, (v.y * k) as f32, (v.z * k) as f32]);
    };
    for slot in global_order(view, roles, eta, i) {
        let Some(j) = slot else {
            o.extend([0.0; GLOBAL_SLOT]);
            continue;
        };
        let c = &view.cars[j];
        let start = o.len();
        push3(o, mirror(c.pos, invert), POS_COEF);
        push3(o, mirror(c.vel, invert), VEL_COEF);
        push3(o, mirror(c.ang_vel, invert), ANG_VEL_COEF);
        push3(o, mirror(c.forward, invert), 1.0);
        push3(o, mirror(c.up, invert), 1.0);
        o.push((c.boost / 100.0) as f32);
        o.push(1.0); // present
        o.push(f32::from(c.is_demoed()));
        // Ego-frame relative terms (mirror invariant).
        let dp = c.pos - me.pos;
        let dv = c.vel - me.vel;
        o.extend([
            (dp.dot(fwd) * POS_COEF) as f32,
            (dp.dot(side) * POS_COEF) as f32,
            (dp.dot(up) * POS_COEF) as f32,
            (dv.dot(fwd) * VEL_COEF) as f32,
            (dv.dot(side) * VEL_COEF) as f32,
            (dv.dot(up) * VEL_COEF) as f32,
        ]);
        o.extend_from_slice(&role_onehot(roles.get(j).copied().unwrap_or(Role::Out)));
        o.push((eta[j].min(ETA_CAP) / ETA_CAP) as f32);
        debug_assert_eq!(o.len() - start, GLOBAL_SLOT);
    }
    let mates = view.cars.iter().enumerate().filter(|&(j, c)| j != i && c.team == me.team).count();
    let opps = view.cars.iter().filter(|c| c.team != me.team).count();
    let ko = crate::team::kickoff_pending(view);
    let first = roles.get(i).copied() == Some(Role::First);
    o.extend([f32::from(ko), f32::from(ko && first), mates as f32 / 2.0, opps as f32 / 3.0]);
}

/// Per-environment cache of the last computed extras, read by the collector.
#[derive(Clone, Debug, Default)]
pub struct ExtraState {
    tracker: Option<RoleTracker>,
    rows: Vec<Vec<f32>>,
}

impl ExtraState {
    pub fn reset(&mut self, view: &StateView) {
        let cfg = config();
        if cfg.is_empty() {
            self.tracker = None;
            self.rows.clear();
            return;
        }
        let mut t = RoleTracker::new(cfg.roles.clone());
        self.rows = compute(&mut t, view);
        self.tracker = Some(t);
    }

    pub fn update(&mut self, view: &StateView) {
        let cfg = config();
        if cfg.is_empty() {
            self.rows.clear();
            return;
        }
        let t = self.tracker.get_or_insert_with(|| RoleTracker::new(cfg.roles.clone()));
        self.rows = compute(t, view);
    }

    pub fn row(&self, car: usize) -> Vec<f32> {
        self.rows.get(car).cloned().unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{BallView, CarView, StateView};
    use glam::DVec3;

    fn view() -> StateView {
        let car = |team: u8, y: f64| CarView {
            team,
            pos: DVec3::new(0.0, y, 17.0),
            vel: DVec3::new(0.0, 500.0, 0.0),
            ..CarView::default()
        };
        StateView {
            tick_count: 0,
            ball: BallView {
                pos: DVec3::new(10.0, 0.0, 93.0),
                vel: DVec3::ZERO,
                ..BallView::default()
            },
            // Blue: first at -300, second at -700, last at -3000.
            cars: vec![car(0, -300.0), car(0, -700.0), car(0, -3000.0), car(1, 3000.0)],
        }
    }

    #[test]
    fn empty_config_has_zero_width() {
        let c = CriticExtraConfig::from_names(&[], RoleParams::default()).unwrap();
        assert!(c.is_empty());
        assert_eq!(c.width(), 0);
    }

    #[test]
    fn all_three_are_ten_wide() {
        let c = CriticExtraConfig::from_names(
            &["role_onehot".into(), "eta_rank".into(), "mate_roles".into()],
            RoleParams::default(),
        )
        .unwrap();
        assert_eq!(c.width(), 10);
    }

    #[test]
    fn compute_role_onehot_and_mates() {
        // Use a local config without touching the process OnceLock.
        let mut tracker = RoleTracker::new(RoleParams {
            margin: 300.0,
            hold: 8,
            obs_tiebreak: true,
            touch_mode: "hysteresis".into(),
        });
        // Temporarily compute with a hand-rolled layout, independent of install().
        let roles = tracker.update(&view()).to_vec();
        assert_eq!(roles[0], Role::First);
        assert_eq!(roles[1], Role::Second);
        assert_eq!(roles[2], Role::Last);
        assert_eq!(role_onehot(roles[0]), [1.0, 0.0, 0.0]);
        assert_eq!(role_onehot(Role::Out), [0.0, 0.0, 0.0]);
    }

    fn global_cfg() -> CriticExtraConfig {
        CriticExtraConfig::from_names(&["global_cars".into()], RoleParams::default()).unwrap()
    }

    fn mk(team: u8, x: f64, y: f64, vx: f64) -> CarView {
        CarView {
            team,
            pos: DVec3::new(x, y, 17.0),
            vel: DVec3::new(vx, 300.0, 0.0),
            ang_vel: DVec3::new(0.1, -0.2, 0.3),
            forward: DVec3::new(0.0, 1.0, 0.0),
            right: DVec3::new(1.0, 0.0, 0.0),
            up: DVec3::Z,
            boost: 33.0,
            ..CarView::default()
        }
    }

    #[test]
    fn global_cars_width_and_default_off() {
        assert_eq!(GLOBAL_WIDTH, 172);
        assert_eq!(global_cfg().width(), GLOBAL_WIDTH);
        // Default off: no names -> zero width and empty rows (the critic stays
        // 270-wide and rollouts are bit-identical to before).
        let off = CriticExtraConfig::from_names(&[], RoleParams::default()).unwrap();
        let mut t = RoleTracker::new(RoleParams::default());
        assert!(compute_with(&off, &mut t, &view()).iter().all(Vec::is_empty));
        let all = CriticExtraConfig::from_names(
            &["role_onehot".into(), "eta_rank".into(), "mate_roles".into(), "global_cars".into()],
            RoleParams::default(),
        )
        .unwrap();
        assert_eq!(all.width(), 10 + GLOBAL_WIDTH);
    }

    #[test]
    fn global_cars_1v1_pads_mates_and_extra_opps() {
        let v = StateView {
            tick_count: 0,
            ball: BallView { pos: DVec3::new(500.0, 800.0, 93.0), ..BallView::default() },
            cars: vec![mk(0, 0.0, -2000.0, 0.0), mk(1, 0.0, 2000.0, 0.0)],
        };
        let mut t = RoleTracker::new(RoleParams::default());
        let rows = compute_with(&global_cfg(), &mut t, &v);
        for r in &rows {
            assert_eq!(r.len(), GLOBAL_WIDTH);
            let slot = |k: usize| &r[k * GLOBAL_SLOT..(k + 1) * GLOBAL_SLOT];
            assert_eq!(slot(0)[16], 1.0, "self present");
            assert!(slot(1).iter().chain(slot(2)).all(|&x| x == 0.0), "mates padded");
            assert_eq!(slot(3)[16], 1.0, "one opponent present");
            assert!(slot(4).iter().chain(slot(5)).all(|&x| x == 0.0), "opps padded");
            let f = &r[GLOBAL_CARS * GLOBAL_SLOT..];
            assert_eq!(f[2], 0.0);
            assert!((f[3] - 1.0 / 3.0).abs() < 1e-6);
        }
    }

    #[test]
    fn global_cars_orange_mirror_matches_blue() {
        // 2v2 and its point mirror with the teams swapped: car i of the
        // original and car i of the mirror must get identical rows.
        let cars = vec![mk(0, 300.0, -500.0, 100.0), mk(0, -900.0, -3000.0, -50.0), mk(1, 700.0, 1500.0, 20.0), mk(1, -200.0, 3500.0, 0.0)];
        let m = |c: &CarView| CarView {
            team: 1 - c.team,
            pos: DVec3::new(-c.pos.x, -c.pos.y, c.pos.z),
            vel: DVec3::new(-c.vel.x, -c.vel.y, c.vel.z),
            ang_vel: DVec3::new(-c.ang_vel.x, -c.ang_vel.y, c.ang_vel.z),
            forward: DVec3::new(-c.forward.x, -c.forward.y, c.forward.z),
            right: DVec3::new(-c.right.x, -c.right.y, c.right.z),
            up: c.up,
            ..c.clone()
        };
        let ball = BallView { pos: DVec3::new(250.0, -400.0, 93.0), vel: DVec3::new(10.0, -20.0, 0.0), ..BallView::default() };
        let mball = BallView { pos: DVec3::new(-250.0, 400.0, 93.0), vel: DVec3::new(-10.0, 20.0, 0.0), ..BallView::default() };
        let a = StateView { tick_count: 0, ball, cars: cars.clone() };
        let b = StateView { tick_count: 0, ball: mball, cars: cars.iter().map(m).collect() };
        let ra = compute_with(&global_cfg(), &mut RoleTracker::new(RoleParams::default()), &a);
        let rb = compute_with(&global_cfg(), &mut RoleTracker::new(RoleParams::default()), &b);
        for (x, y) in ra.iter().zip(&rb) {
            for (p, q) in x.iter().zip(y) {
                assert!((p - q).abs() < 1e-5, "mirror mismatch {p} vs {q}");
            }
        }
        // Teammate slot follows role order: car 0 (closest) is First, so for
        // car 1 its first teammate slot holds car 0's position.
        assert_eq!(ra[1][GLOBAL_SLOT], (300.0 / 4096.0) as f32);
    }

    #[test]
    fn unknown_name_is_an_error() {
        let e = CriticExtraConfig::from_names(&["nope".into()], RoleParams::default()).unwrap_err();
        assert!(e.contains("nope"));
    }
}
