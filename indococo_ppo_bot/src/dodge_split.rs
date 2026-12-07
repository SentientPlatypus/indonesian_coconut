//! Dodge split (Chiefs, 2026-12-07): the per-tick link counter's direction mix and clean-landing rate mix two very
//! different things: two-wheel chain links (Titan: 94.7% of forward-diagonal links stay clean) and ordinary flips for
//! shots / speed. Every dodge is put in one of two buckets, from the pose at the press tick:
//!  * **A (link-like)**: the car is in floor pose (>= 2 wheels in contact, or z < 40) and upright (up.z > 0.7), and it
//!    got there within [`A_LANDING_TICKS`] (0.60 s) of a floor landing (first tick with >= 3 wheels and z < 40 after a
//!    tick with < 3 wheels);
//!  * **B**: every other dodge below z 150 (dodges at z >= 150 are counted, `high_dodges`, not bucketed: the per-tick
//!    counter ignores them too).
//! Per dodge: direction class ([`crate::h2h_counters::dodge_dir`]), the pose at the press tick (the state BEFORE the
//! press tick: wheels, z, vz, |roll|), the counter's `link` and `landed` (armed = "clean" landing <= 30 ticks), and the
//! pop-off: max z over the press tick + the next 12 ticks (the task's window) and + 48 ticks (0.4 s = Chiefs' 12 frames
//! at 30 Hz, the Titan numbers' window), each cut at the next dodge. Pop-off = max z > 40.
//! Fed once per physics tick with the post-tick state (`step_env_ticks`), per car; records merge across cars / threads.
use crate::h2h_counters::{TickLink, TICK_DIRS};

pub const A_LANDING_TICKS: u64 = 72;
pub const POP_Z: f32 = 40.0;
pub const POP_SHORT: u64 = 12;
pub const POP_LONG: u64 = 48;

/// One car's state after a physics tick (plain numbers, so the logic is testable without an arena).
#[derive(Clone, Copy, Debug, Default)]
pub struct Pose {
    pub has_flipped: bool,
    pub has_jumped: bool,
    pub wheels: usize,
    pub z: f32,
    pub vz: f32,
    pub up_z: f32,
    /// Roll about the car's forward axis, degrees (0 = upright).
    pub roll_deg: f32,
    /// `flip_rel_torque` (x, y).
    pub torque: (f32, f32),
}

impl Pose {
    /// From the car's rotation matrix columns (forward `x`, right `y`, up `z`) as `popoff` computes roll.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn from_axes(has_flipped: bool, has_jumped: bool, wheels: usize, z: f32, vz: f32, right_z: f32, up_z: f32, torque: (f32, f32)) -> Self {
        Self { has_flipped, has_jumped, wheels, z, vz, up_z, roll_deg: (-right_z).atan2(up_z).to_degrees(), torque }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DodgeRec {
    pub bucket_a: bool,
    /// Pose before the press was floor pose and upright (A without the landing-age condition).
    pub floor_pose: bool,
    pub dir: usize,
    pub link: bool,
    pub landed: bool,
    /// Pose before the press tick.
    pub wheels: usize,
    pub z: f32,
    pub vz: f32,
    pub abs_roll: f32,
    /// Ticks since the last floor landing (None = none yet this game).
    pub since_landing: Option<u64>,
    /// A jump since that landing: a `has_jumped` rising edge on a tick with no dodge start (a rock dodge raises
    /// has_jumped on its own press tick) / `jump_on_press`: has_jumped rose on the press tick (rock-dodge signature).
    pub jumped: bool,
    pub jump_on_press: bool,
    /// A link (Emmett 2026-12-07): bucket A and no jump since the landing (Titan presses jump on 1.06% of links).
    pub alink: bool,
    pub max_z_short: f32,
    pub max_z_long: f32,
    /// Max z from the press to the armed landing (or the 48-tick window / next dodge when it never lands): a jump after
    /// a clean landing does not count.
    pub max_z_land: f32,
    t0: u64,
}

#[derive(Clone, Debug)]
pub struct DodgeSplit {
    link: TickLink,
    prev: Pose,
    t: u64,
    last_landing: Option<u64>,
    open: Option<usize>,
    last_dodge: Option<usize>,
    pub recs: Vec<DodgeRec>,
    pub high_dodges: u64,
    jump_since_land: Option<u64>,
    last_land_armed: bool,
    cur_chain: u64,
    /// A chains: starts (armed landings whose dodge was not an A link), A links after an armed landing, and the
    /// finished chain lengths in dodges (index len-1, last bin = 8+).
    pub chain_starts: u64,
    pub chain_links: u64,
    pub chain_hist: [u64; 8],
}

impl DodgeSplit {
    #[must_use]
    pub fn new(start: Pose) -> Self {
        Self { link: TickLink::new(start.has_flipped), prev: start, t: 0, last_landing: None, open: None, last_dodge: None, recs: Vec::new(), high_dodges: 0,
            jump_since_land: None, last_land_armed: false, cur_chain: 0, chain_starts: 0, chain_links: 0, chain_hist: [0; 8] }
    }

    fn close_chain(&mut self) {
        if self.cur_chain > 0 {
            self.chain_hist[(self.cur_chain as usize).min(8) - 1] += 1;
            self.cur_chain = 0;
        }
    }

    /// End of game: the open A chain counts.
    pub fn finish(&mut self) {
        self.close_chain();
    }

    pub fn tick(&mut self, cur: Pose) {
        self.t += 1;
        let ev = self.link.tick(cur.has_flipped, cur.wheels, cur.z, cur.torque);
        let press = cur.has_flipped && !self.prev.has_flipped;
        // RocketSim sets has_jumped on the press tick of a rock (2-wheel, no jump) dodge too, together with
        // has_flipped: only a has_jumped edge without a dodge start on the same tick is a jump.
        let jump_edge = cur.has_jumped && !self.prev.has_jumped;
        if jump_edge && !press {
            self.jump_since_land = Some(self.t);
        }
        if press {
            self.open = None; // cut at the next dodge
        } else if let Some(i) = self.open {
            let r = &mut self.recs[i];
            let age = self.t - r.t0;
            if age <= POP_SHORT {
                r.max_z_short = r.max_z_short.max(cur.z);
            }
            r.max_z_long = r.max_z_long.max(cur.z);
            if !r.landed {
                r.max_z_land = r.max_z_land.max(cur.z);
            }
            if age >= POP_LONG {
                self.open = None;
            }
        }
        let mut armed_now = false;
        if let (Some((_, _)), Some(i)) = (ev.dash, self.last_dodge) {
            self.recs[i].landed = true;
            armed_now = true;
            if !self.recs[i].alink {
                self.close_chain();
                self.chain_starts += 1;
                self.cur_chain = 1;
            }
        }
        if let Some(d) = ev.dodge {
            let p = self.prev;
            let since = self.last_landing.map(|l| self.t - l);
            let floor_pose = (p.wheels >= 2 || p.z < 40.0) && p.up_z > 0.7;
            let bucket_a = floor_pose && since.is_some_and(|s| s <= A_LANDING_TICKS);
            let jumped = self.jump_since_land.is_some();
            let alink = bucket_a && !jumped;
            if alink && self.last_land_armed && self.cur_chain > 0 {
                self.chain_links += 1;
                self.cur_chain += 1;
            }
            self.recs.push(DodgeRec {
                bucket_a,
                jumped,
                jump_on_press: jump_edge,
                alink,
                floor_pose,
                dir: d,
                link: ev.link,
                landed: false,
                wheels: p.wheels,
                z: p.z,
                vz: p.vz,
                abs_roll: p.roll_deg.abs(),
                since_landing: since,
                max_z_short: cur.z,
                max_z_long: cur.z,
                max_z_land: cur.z,
                t0: self.t,
            });
            self.open = Some(self.recs.len() - 1);
            self.last_dodge = Some(self.recs.len() - 1);
        } else if press {
            self.high_dodges += 1; // z >= 150: not a link candidate
            self.last_dodge = None;
        }
        if cur.wheels >= 3 && cur.z < 40.0 && self.prev.wheels < 3 {
            self.last_landing = Some(self.t);
            self.jump_since_land = None;
            self.last_land_armed = armed_now;
        }
        self.prev = cur;
    }
}

fn quantile(v: &mut [f32], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f32::total_cmp);
    f64::from(v[((v.len() - 1) as f64 * q) as usize])
}

/// Stats of a set of dodge records: n, links, direction mix with the clean-landing and pop-off rate per direction, and
/// the press pose.
#[cfg(feature = "train")]
#[must_use]
pub fn summarize(recs: &[&DodgeRec]) -> serde_json::Value {
    let n = recs.len();
    let nn = n.max(1) as f64;
    let rate = |c: usize, d: usize| c as f64 / d.max(1) as f64;
    let mut dirs = serde_json::Map::new();
    for (c, name) in TICK_DIRS.iter().enumerate() {
        let g: Vec<&&DodgeRec> = recs.iter().filter(|r| r.dir == c).collect();
        let (land, p12, p48) = (g.iter().filter(|r| r.landed).count(), g.iter().filter(|r| r.max_z_short > POP_Z).count(), g.iter().filter(|r| r.max_z_long > POP_Z).count());
        dirs.insert((*name).into(), serde_json::json!({"n": g.len(), "share": g.len() as f64 / nn, "landed": land, "landed_rate": rate(land, g.len()),
            "pop12_rate": rate(p12, g.len()), "pop48_rate": rate(p48, g.len()),
            "pop_to_landing_rate": rate(g.iter().filter(|r| r.max_z_land > POP_Z).count(), g.len())}));
    }
    let col = |f: &dyn Fn(&DodgeRec) -> f32| -> Vec<f32> { recs.iter().map(|r| f(r)).collect() };
    let mean = |v: &[f32]| v.iter().map(|x| f64::from(*x)).sum::<f64>() / v.len().max(1) as f64;
    let (mut z, mut vz, mut roll) = (col(&|r| r.z), col(&|r| r.vz), col(&|r| r.abs_roll));
    let mut wh = [0usize; 5];
    for r in recs {
        wh[r.wheels.min(4)] += 1;
    }
    let (land, p12, p48) = (recs.iter().filter(|r| r.landed).count(), recs.iter().filter(|r| r.max_z_short > POP_Z).count(), recs.iter().filter(|r| r.max_z_long > POP_Z).count());
    serde_json::json!({
        "n": n, "links": recs.iter().filter(|r| r.link).count(), "landed": land, "landed_rate": rate(land, n),
        "pop12": p12, "pop12_rate": rate(p12, n), "pop48": p48, "pop48_rate": rate(p48, n), "pop_to_landing_rate": rate(recs.iter().filter(|r| r.max_z_land > POP_Z).count(), n),
        "dirs": dirs, "wheels_0_1_2_3_4": wh,
        "press_abs_roll_deg": {"mean": mean(&roll), "p50": quantile(&mut roll, 0.5), "p90": quantile(&mut roll, 0.9)},
        "press_z": {"mean": mean(&z), "p50": quantile(&mut z, 0.5)},
        "press_vz": {"mean": mean(&vz), "p50": quantile(&mut vz, 0.5)},
    })
}

/// The h2h / analysis block for one side: buckets A, B, A-links only, and the high-dodge count.
#[cfg(feature = "train")]
#[must_use]
pub fn report(recs: &[DodgeRec], high_dodges: u64) -> serde_json::Value {
    let pick = |f: &dyn Fn(&DodgeRec) -> bool| summarize(&recs.iter().filter(|r| f(r)).collect::<Vec<_>>());
    serde_json::json!({
        "A_floor_pose_within_0p6s_of_landing": pick(&|r| r.bucket_a), "B_other": pick(&|r| !r.bucket_a),
        "A_links_nojump": pick(&|r| r.alink), "A_jumped": pick(&|r| r.bucket_a && r.jumped),
        "A_counter_links": pick(&|r| r.bucket_a && r.link), "B_counter_links": pick(&|r| !r.bucket_a && r.link),
        "B_floor_pose_not_recent": pick(&|r| !r.bucket_a && r.floor_pose), "B_air": pick(&|r| !r.floor_pose), "all": pick(&|_| true), "high_dodges_z150": high_dodges,
        "definition": "A: pose before the press has >=2 wheels or z<40, up.z>0.7, and a floor landing (>=3 wheels, z<40, after <3) <= 72 ticks earlier; B: other dodges below z 150 (B_floor_pose_not_recent: floor pose but the landing was > 72 ticks ago; B_air: not floor pose; B_counter_links: B dodges the per-tick counter counts as links). pop12/pop48: max z > 40 within 12 / 48 ticks of the press, cut at the next dodge; pop_to_landing: max z > 40 between the press and the armed landing (same cut); landed = counter's armed landing <= 30 ticks",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(flipped: bool, wheels: usize, z: f32) -> Pose {
        Pose { has_flipped: flipped, has_jumped: false, wheels, z, vz: 0.0, up_z: 0.95, roll_deg: -17.0, torque: (0.0, 2.24) }
    }

    /// Floor landing, 5 ticks later a two-wheel dodge that rocks back down = a link-like (A) dodge with no pop-off; a
    /// dodge from the air long after = bucket B, and its car flying up to z 200 is a pop-off.
    #[test]
    fn splits_link_like_dodges_from_ordinary_flips() {
        let mut d = DodgeSplit::new(p(false, 4, 17.0));
        for _ in 0..3 {
            d.tick(p(false, 0, 80.0)); // airborne
        }
        d.tick(p(false, 4, 17.0)); // floor landing
        for _ in 0..4 {
            d.tick(p(false, 2, 28.0)); // rocked
        }
        d.tick(p(true, 2, 28.0)); // dodge from the two-wheel pose
        for _ in 0..3 {
            d.tick(p(true, 1, 29.0));
        }
        d.tick(p(true, 4, 20.0)); // clean landing
        for _ in 0..200 {
            d.tick(p(false, 4, 17.0)); // drives off, flip used up
        }
        for _ in 0..5 {
            d.tick(p(false, 0, 90.0));
        }
        d.tick(p(true, 0, 95.0)); // aerial flip, not floor pose
        for z in [120.0, 200.0] {
            d.tick(p(true, 0, z));
        }
        assert_eq!(d.recs.len(), 2);
        let (a, b) = (&d.recs[0], &d.recs[1]);
        assert!(a.bucket_a && a.landed && !a.link && a.max_z_short < POP_Z, "{a:?}");
        assert_eq!(a.since_landing, Some(5));
        assert!(a.floor_pose && !d.recs[1].floor_pose);
        assert!(a.max_z_land < POP_Z && d.recs[1].max_z_land > POP_Z);
        assert!(!b.bucket_a && !b.landed && b.max_z_short > POP_Z && b.max_z_long > POP_Z, "{b:?}");
        assert_eq!((a.dir, b.dir), (0, 0));
    }

    /// A dodge starting 73 ticks after the landing is B; one at z >= 150 is only counted.
    #[test]
    fn window_edge_and_high_dodge() {
        let mut d = DodgeSplit::new(p(false, 0, 80.0));
        d.tick(p(false, 4, 17.0));
        for _ in 0..71 {
            d.tick(p(false, 2, 28.0));
        }
        d.tick(p(true, 2, 28.0)); // 72 ticks after the landing: A
        d.tick(p(false, 0, 300.0));
        d.tick(p(false, 0, 300.0));
        d.tick(p(true, 0, 300.0)); // press at z 300: high
        assert_eq!((d.recs.len(), d.high_dodges), (1, 1));
        assert!(d.recs[0].bucket_a);
        let mut e = DodgeSplit::new(p(false, 0, 80.0));
        e.tick(p(false, 4, 17.0));
        for _ in 0..72 {
            e.tick(p(false, 2, 28.0));
        }
        e.tick(p(true, 2, 28.0));
        assert!(!e.recs[0].bucket_a);
    }

    /// A link = rock dodge with no jump since the landing; a jump-then-dodge hop is bucket A but not an A link and
    /// ends the A chain (dodges: entry, A link = length 2; then the hop starts a new chain of 1).
    #[test]
    fn a_links_exclude_hops_and_count_chains() {
        let pj = |flipped: bool, wheels: usize, z: f32| Pose { has_jumped: true, ..p(flipped, wheels, z) };
        let mut d = DodgeSplit::new(p(false, 0, 80.0));
        d.tick(p(true, 0, 60.0)); // air dodge
        d.tick(p(true, 4, 17.0)); // armed landing: chain start
        for _ in 0..3 {
            d.tick(p(false, 2, 28.0));
        }
        // rock dodge, no jump: A link (RocketSim raises has_jumped with has_flipped on its press tick)
        d.tick(pj(true, 2, 28.0));
        d.tick(pj(true, 1, 29.0));
        d.tick(p(true, 4, 20.0)); // armed landing of the A link: chain goes on
        d.tick(p(false, 4, 17.0));
        d.tick(p(false, 4, 17.0));
        d.tick(pj(false, 2, 30.0)); // jump
        d.tick(pj(true, 1, 35.0)); // dodge 1 tick later: a hop
        d.tick(pj(true, 4, 20.0)); // armed landing of a non-A-link dodge: new chain
        d.finish();
        assert_eq!(d.recs.len(), 3);
        assert!(d.recs[1].alink && d.recs[1].link && !d.recs[1].jumped && d.recs[1].jump_on_press);
        let h = &d.recs[2];
        assert!(h.bucket_a && h.jumped && !h.jump_on_press && !h.alink && h.link, "{h:?}");
        assert_eq!((d.chain_starts, d.chain_links), (2, 1));
        assert_eq!(&d.chain_hist[..2], &[1, 1]);
    }
}
