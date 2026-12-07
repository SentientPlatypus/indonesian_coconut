//! Named layout of the 81-slot `h2h` counter array in `src/bin/train.rs`, and the V2f [`FlipCounter`].
//!
//! The train binary still writes and reads raw indices (`tot[9 + k]`, …).
//! Wiring [`H2hCounters`] into `h2h` / `h2h_worker` is deferred until after
//! TM10: it needs a rebuilt eval binary, and the live TM10 binary must not be
//! replaced. The constants and tests here document the current mapping so a
//! later mechanical swap can be checked.

/// Length of the `h2h_worker` output array (`train.rs` `N_H2H`).
pub const N_H2H: usize = 81;

/// One named field of the `h2h` counter array.
///
/// Shared counters occupy a single slot (`index_b` is `None`). Per-side
/// counters occupy two consecutive slots: `a` at `index`, `b` at `index + 1`
/// (`index_b = Some(index + 1)`).
#[derive(Clone, Copy, Debug)]
pub struct H2hField {
    pub name: &'static str,
    pub index: usize,
    pub index_b: Option<usize>,
}

impl H2hField {
    const fn shared(name: &'static str, index: usize) -> Self {
        Self {
            name,
            index,
            index_b: None,
        }
    }

    const fn sides(name: &'static str, index: usize) -> Self {
        Self {
            name,
            index,
            index_b: Some(index + 1),
        }
    }

    /// Every slot this field occupies.
    #[must_use]
    pub fn slots(self) -> impl Iterator<Item = usize> {
        let b = self.index_b;
        std::iter::once(self.index).chain(b)
    }
}

/// The 81-slot `h2h` layout, one entry per named field.
///
/// Index map (matches `h2h` JSON / `h2h_worker` writes in `train.rs`):
/// 0 wins, 1 losses, 2 draws, 3–4 resets a/b, 5–6 uses a/b, 7–8 demos_against
/// a/b, 9–10 passes, 11–12 aerial_passes, 13–14 double_taps, 15–16
/// air_double_touches, 17–18 double_commit, 19 steps (shared), 20–21
/// kickoff_duplicate, 22 kickoffs (shared), 23–24 last_man_back, 25–26
/// pair_lt800, 27–28 two_near_ball1500, 29–30 double_commit_wide, 31–32
/// deep_last_man, 33–34 spacing_steps, 35–36 role_swaps, 37–38 touch_first,
/// 39–40 touch_second, 41–42 touch_last, 43–44 no_challenger, 45–46
/// opp_ball_own_half, 47–48 touches, 49–50 car_steps, 51–52 depth_count,
/// 53–54 deepest_car_depth (sum), 55–56 bumps, 57–58 demos, 59–60 wavedashes (replay proxy since 2026-12-07,
/// [`crate::rewards::chain_dash::ReplayProxyDash`]),
/// 61–62 chain_dashes (proxy links), 63–64 regain_steps (sum), 65–66 regains, 67–68 all_car_steps
/// (V2c: every mode, kickoffs included), 69–70 dodges, 71–72 kickoff_cars (car-kickoffs), 73–74 kickoff_flips,
/// 75–76 half_flips (V2f, [`FlipCounter`]), 77–78 links_trigger, 79–80 links_raw (V2f2 eval, [`LinkCounter`]).
pub const H2H_FIELDS: &[H2hField] = &[
    H2hField::shared("wins", 0),
    H2hField::shared("losses", 1),
    H2hField::shared("draws", 2),
    H2hField::sides("resets", 3),
    H2hField::sides("uses", 5),
    H2hField::sides("demos_against", 7),
    H2hField::sides("passes", 9),
    H2hField::sides("aerial_passes", 11),
    H2hField::sides("double_taps", 13),
    H2hField::sides("air_double_touches", 15),
    H2hField::sides("double_commit", 17),
    H2hField::shared("steps", 19),
    H2hField::sides("kickoff_duplicate", 20),
    H2hField::shared("kickoffs", 22),
    H2hField::sides("last_man_back", 23),
    H2hField::sides("pair_lt800", 25),
    H2hField::sides("two_near_ball1500", 27),
    H2hField::sides("double_commit_wide", 29),
    H2hField::sides("deep_last_man", 31),
    H2hField::sides("spacing_steps", 33),
    H2hField::sides("role_swaps", 35),
    H2hField::sides("touch_first", 37),
    H2hField::sides("touch_second", 39),
    H2hField::sides("touch_last", 41),
    H2hField::sides("no_challenger", 43),
    H2hField::sides("opp_ball_own_half", 45),
    H2hField::sides("touches", 47),
    H2hField::sides("car_steps", 49),
    H2hField::sides("depth_count", 51),
    H2hField::sides("deepest_car_depth", 53),
    H2hField::sides("bumps", 55),
    H2hField::sides("demos", 57),
    H2hField::sides("wavedashes", 59),
    H2hField::sides("chain_dashes", 61),
    H2hField::sides("regain_steps", 63),
    H2hField::sides("regains", 65),
    H2hField::sides("all_car_steps", 67),
    H2hField::sides("dodges", 69),
    H2hField::sides("kickoff_cars", 71),
    H2hField::sides("kickoff_flips", 73),
    H2hField::sides("half_flips", 75),
    H2hField::sides("links_trigger", 77),
    H2hField::sides("links_raw", 79),
];

/// Named `h2h` counters, one field per metric. Convertible to and from the
/// raw `[u64; N_H2H]` array the train binary uses today.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct H2hCounters {
    pub wins: u64,
    pub losses: u64,
    pub draws: u64,
    pub resets: [u64; 2],
    pub uses: [u64; 2],
    pub demos_against: [u64; 2],
    pub passes: [u64; 2],
    pub aerial_passes: [u64; 2],
    pub double_taps: [u64; 2],
    pub air_double_touches: [u64; 2],
    pub double_commit: [u64; 2],
    pub steps: u64,
    pub kickoff_duplicate: [u64; 2],
    pub kickoffs: u64,
    pub last_man_back: [u64; 2],
    pub pair_lt800: [u64; 2],
    pub two_near_ball1500: [u64; 2],
    pub double_commit_wide: [u64; 2],
    pub deep_last_man: [u64; 2],
    pub spacing_steps: [u64; 2],
    pub role_swaps: [u64; 2],
    pub touch_first: [u64; 2],
    pub touch_second: [u64; 2],
    pub touch_last: [u64; 2],
    pub no_challenger: [u64; 2],
    pub opp_ball_own_half: [u64; 2],
    pub touches: [u64; 2],
    pub car_steps: [u64; 2],
    pub depth_count: [u64; 2],
    pub deepest_car_depth: [u64; 2],
    pub bumps: [u64; 2],
    pub demos: [u64; 2],
    pub wavedashes: [u64; 2],
    pub chain_dashes: [u64; 2],
    pub regain_steps: [u64; 2],
    pub regains: [u64; 2],
    pub all_car_steps: [u64; 2],
    pub dodges: [u64; 2],
    pub kickoff_cars: [u64; 2],
    pub kickoff_flips: [u64; 2],
    pub half_flips: [u64; 2],
    pub links_trigger: [u64; 2],
    pub links_raw: [u64; 2],
}

impl H2hCounters {
    /// Copies a raw worker array into named fields.
    #[must_use]
    pub fn from_array(tot: [u64; N_H2H]) -> Self {
        let side = |i: usize| [tot[i], tot[i + 1]];
        Self {
            wins: tot[0],
            losses: tot[1],
            draws: tot[2],
            resets: side(3),
            uses: side(5),
            demos_against: side(7),
            passes: side(9),
            aerial_passes: side(11),
            double_taps: side(13),
            air_double_touches: side(15),
            double_commit: side(17),
            steps: tot[19],
            kickoff_duplicate: side(20),
            kickoffs: tot[22],
            last_man_back: side(23),
            pair_lt800: side(25),
            two_near_ball1500: side(27),
            double_commit_wide: side(29),
            deep_last_man: side(31),
            spacing_steps: side(33),
            role_swaps: side(35),
            touch_first: side(37),
            touch_second: side(39),
            touch_last: side(41),
            no_challenger: side(43),
            opp_ball_own_half: side(45),
            touches: side(47),
            car_steps: side(49),
            depth_count: side(51),
            deepest_car_depth: side(53),
            bumps: side(55),
            demos: side(57),
            wavedashes: side(59),
            chain_dashes: side(61),
            regain_steps: side(63),
            regains: side(65),
            all_car_steps: side(67),
            dodges: side(69),
            kickoff_cars: side(71),
            kickoff_flips: side(73),
            half_flips: side(75),
            links_trigger: side(77),
            links_raw: side(79),
        }
    }

    /// The raw `[u64; N_H2H]` layout `h2h_worker` returns.
    #[must_use]
    pub fn to_array(&self) -> [u64; N_H2H] {
        let mut tot = [0u64; N_H2H];
        tot[0] = self.wins;
        tot[1] = self.losses;
        tot[2] = self.draws;
        tot[3] = self.resets[0];
        tot[4] = self.resets[1];
        tot[5] = self.uses[0];
        tot[6] = self.uses[1];
        tot[7] = self.demos_against[0];
        tot[8] = self.demos_against[1];
        tot[9] = self.passes[0];
        tot[10] = self.passes[1];
        tot[11] = self.aerial_passes[0];
        tot[12] = self.aerial_passes[1];
        tot[13] = self.double_taps[0];
        tot[14] = self.double_taps[1];
        tot[15] = self.air_double_touches[0];
        tot[16] = self.air_double_touches[1];
        tot[17] = self.double_commit[0];
        tot[18] = self.double_commit[1];
        tot[19] = self.steps;
        tot[20] = self.kickoff_duplicate[0];
        tot[21] = self.kickoff_duplicate[1];
        tot[22] = self.kickoffs;
        tot[23] = self.last_man_back[0];
        tot[24] = self.last_man_back[1];
        tot[25] = self.pair_lt800[0];
        tot[26] = self.pair_lt800[1];
        tot[27] = self.two_near_ball1500[0];
        tot[28] = self.two_near_ball1500[1];
        tot[29] = self.double_commit_wide[0];
        tot[30] = self.double_commit_wide[1];
        tot[31] = self.deep_last_man[0];
        tot[32] = self.deep_last_man[1];
        tot[33] = self.spacing_steps[0];
        tot[34] = self.spacing_steps[1];
        tot[35] = self.role_swaps[0];
        tot[36] = self.role_swaps[1];
        tot[37] = self.touch_first[0];
        tot[38] = self.touch_first[1];
        tot[39] = self.touch_second[0];
        tot[40] = self.touch_second[1];
        tot[41] = self.touch_last[0];
        tot[42] = self.touch_last[1];
        tot[43] = self.no_challenger[0];
        tot[44] = self.no_challenger[1];
        tot[45] = self.opp_ball_own_half[0];
        tot[46] = self.opp_ball_own_half[1];
        tot[47] = self.touches[0];
        tot[48] = self.touches[1];
        tot[49] = self.car_steps[0];
        tot[50] = self.car_steps[1];
        tot[51] = self.depth_count[0];
        tot[52] = self.depth_count[1];
        tot[53] = self.deepest_car_depth[0];
        tot[54] = self.deepest_car_depth[1];
        tot[55] = self.bumps[0];
        tot[56] = self.bumps[1];
        tot[57] = self.demos[0];
        tot[58] = self.demos[1];
        for (i, s) in [
            self.wavedashes,
            self.chain_dashes,
            self.regain_steps,
            self.regains,
            self.all_car_steps,
            self.dodges,
            self.kickoff_cars,
            self.kickoff_flips,
            self.half_flips,
            self.links_trigger,
            self.links_raw,
        ]
        .into_iter()
            .enumerate()
        {
            tot[59 + 2 * i] = s[0];
            tot[60 + 2 * i] = s[1];
        }
        tot
    }
}

/// V2c time-to-possession: when one side touches the ball, the other side's clock starts (unless it is already
/// running); the side's next touch stops it and adds the elapsed steps to `regain_steps`. A new episode starts
/// both clocks (the kickoff counts as a loose ball).
#[derive(Clone, Copy, Debug, Default)]
pub struct PossessionClock {
    since: [Option<u64>; 2],
}

impl PossessionClock {
    #[must_use]
    pub fn new() -> Self {
        Self { since: [Some(0); 2] }
    }

    /// One step; `touched[k]` = side k touched the ball this step. Returns `(side, steps)` per finished regain.
    pub fn step(&mut self, touched: [bool; 2]) -> Vec<(usize, u64)> {
        let mut out = Vec::new();
        for s in self.since.iter_mut().flatten() {
            *s += 1;
        }
        for k in 0..2 {
            if touched[k] {
                if let Some(s) = self.since[k].take() {
                    out.push((k, s));
                }
                if !touched[1 - k] {
                    self.since[1 - k].get_or_insert(0);
                }
            }
        }
        out
    }
}

/// V2f flip metrics, once per 8-tick step per car (h2h mid-evals; the V2d baseline and the dodge gate read them):
/// * dodge: `has_flipped` rises, or `flip_time` drops while `has_flipped` was off (the chain detector's rule).
/// * kickoff flip: a car that dodged between the kickoff state and the kickoff's first touch.
/// * half-flip: a dodge after which the car is back on the ground within [`HALF_FLIP_STEPS`] facing more than ~135 deg
///   away from where it faced at the dodge.
/// shortcut: state-only heuristics at 8-tick resolution (no input direction); upgrade to the per-tick trace if a
/// replay audit disagrees.
#[derive(Clone, Debug, Default)]
pub struct FlipCounter {
    cars: Vec<FlipCar>,
    kickoff: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct FlipCar {
    prev_flipped: bool,
    prev_flip_time: f64,
    /// Facing (xy) at the last dodge and steps left to land turned around.
    half: Option<(glam::DVec2, u32)>,
    kickoff_dodged: bool,
}

/// One [`FlipCounter::step`]: per car (state order).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FlipEvents {
    pub dodges: Vec<bool>,
    pub half_flips: Vec<bool>,
    /// The kickoff ended this step (first touch): per car, it dodged during the kickoff.
    pub kickoff_done: Option<Vec<bool>>,
}

/// V2f2 eval metric: dash-landing-window links split by how the press reached the physics. The RocketGPU kernel counts
/// per car, mod 256, applied jump rising edges with a direction press from a link-ready pose (< 3 wheels, no jump
/// used, z < 150) inside the 36-tick window after a dash landing: `trig` = the trigger delayed a fresh press and
/// released it when the car became link-ready, `raw` = the press went straight through (armed or not: the 2-tick
/// fallback never counts, it jumps from 4 wheels). This turns the running counts into per-decision deltas.
#[derive(Clone, Debug, Default)]
pub struct LinkCounter {
    prev: Vec<(u8, u8)>,
}

/// One decision is 8 ticks and the kernel counts at most one link per tick; a bigger jump means the counter was
/// zeroed (arena reset), not 250 links.
fn delta(d: u8) -> u32 {
    if d <= 8 { u32::from(d) } else { 0 }
}

impl LinkCounter {
    /// `counts`: per car (state order) the kernel's running `(trig, raw)` counts.
    pub fn reset(&mut self, counts: &[(u32, u32)]) {
        self.prev = counts.iter().map(|&(t, r)| (t as u8, r as u8)).collect();
    }

    /// Links since the last call, per car `(trigger, raw)`; empty counts (counters not downloaded) give no cars.
    pub fn step(&mut self, counts: &[(u32, u32)]) -> Vec<(u32, u32)> {
        if self.prev.len() != counts.len() {
            self.reset(counts);
            return vec![(0, 0); counts.len()];
        }
        let out = counts
            .iter()
            .zip(&self.prev)
            .map(|(&(t, r), &(pt, pr))| (delta((t as u8).wrapping_sub(pt)), delta((r as u8).wrapping_sub(pr))))
            .collect();
        self.reset(counts);
        out
    }
}

/// Steps (8 ticks each, 1.0 s) a half-flip has from its dodge to the ground.
pub const HALF_FLIP_STEPS: u32 = 15;

impl FlipCounter {
    pub fn reset(&mut self, s: &crate::state::StateView) {
        self.cars = s
            .cars
            .iter()
            .map(|c| FlipCar { prev_flipped: c.has_flipped, prev_flip_time: c.flip_time, ..FlipCar::default() })
            .collect();
        self.kickoff = crate::team::kickoff_pending(s);
    }

    pub fn step(&mut self, s: &crate::state::StateView) -> FlipEvents {
        if self.cars.len() != s.cars.len() {
            self.reset(s);
        }
        let mut ev = FlipEvents::default();
        for (c, f) in s.cars.iter().zip(self.cars.iter_mut()) {
            let face = c.forward.truncate().normalize_or_zero();
            let dodged = !c.is_demoed() && !f.prev_flipped && (c.has_flipped || c.flip_time + 1e-6 < f.prev_flip_time);
            let mut half = false;
            if let Some((f0, left)) = f.half {
                if c.on_ground() && face.dot(f0) < -0.7 {
                    half = true;
                    f.half = None;
                } else {
                    f.half = (left > 1).then_some((f0, left - 1));
                }
            }
            if dodged {
                f.half = Some((face, HALF_FLIP_STEPS));
                f.kickoff_dodged |= self.kickoff;
            }
            f.prev_flipped = c.has_flipped;
            f.prev_flip_time = c.flip_time;
            ev.dodges.push(dodged);
            ev.half_flips.push(half);
        }
        if self.kickoff && !crate::team::kickoff_pending(s) {
            self.kickoff = false;
            ev.kickoff_done = Some(self.cars.iter_mut().map(|f| std::mem::take(&mut f.kickoff_dodged)).collect());
        }
        ev
    }
}

/// V2g per-tick link counter (Stage 0 truth, `chain_stage0::Truth`): dodge = `has_flipped` rising edge below
/// z 150; armed (clean) landing = the first tick with >= 3 wheels and z < 40 after the dodge, <= 30 ticks after it;
/// link = the next dodge <= 36 ticks after an armed landing. A chain starts at an armed landing whose dodge was not a
/// link. Per tick, so the 1-4 tick landings between two-wheel rocks that the 8-tick `ReplayProxyDash` misses count.
pub const TICK_LAND_MAX: u64 = 30;
pub const TICK_LINK_MAX: u64 = 36;
/// Dodge direction classes from `flip_rel_torque` (forward = torque.y, side = |torque.x|): angle from forward
/// < 22.5 deg, < 67.5, <= 112.5, larger; `none` = no torque (both stick axes in the deadzone).
pub const TICK_DIRS: [&str; 5] = ["fwd", "fwd_diag", "side", "back", "none"];

#[must_use]
pub fn dodge_dir(torque_x: f32, torque_y: f32) -> usize {
    if torque_x.abs() + torque_y.abs() < 1e-3 {
        return 4;
    }
    let a = torque_x.abs().atan2(torque_y).to_degrees();
    if a < 22.5 { 0 } else if a < 67.5 { 1 } else if a <= 112.5 { 2 } else { 3 }
}

#[derive(Clone, Debug, Default)]
pub struct TickLink {
    prev_flipped: bool,
    dodge_air: bool,
    t: u64,
    dodge: Option<(u64, usize, bool)>, // (tick, direction class, was a link)
    armed: Option<u64>,
}

/// One tick's events for one car.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TickLinkEvent {
    /// A dodge started (direction class).
    pub dodge: Option<usize>,
    /// That dodge is a link.
    pub link: bool,
    /// An armed landing: (its dodge's direction class, it starts a chain).
    pub dash: Option<(usize, bool)>,
}

impl TickLink {
    #[must_use]
    pub fn new(has_flipped: bool) -> Self {
        Self { prev_flipped: has_flipped, ..Self::default() }
    }

    pub fn tick(&mut self, has_flipped: bool, wheels: usize, z: f32, torque: (f32, f32)) -> TickLinkEvent {
        self.t += 1;
        let mut ev = TickLinkEvent::default();
        if has_flipped && !self.prev_flipped {
            if z < 150.0 {
                let d = dodge_dir(torque.0, torque.1);
                ev.link = self.armed.is_some_and(|a| self.t - a <= TICK_LINK_MAX);
                ev.dodge = Some(d);
                self.dodge = Some((self.t, d, ev.link));
            } else {
                self.dodge = None;
            }
            self.armed = None;
        }
        self.prev_flipped = has_flipped;
        if has_flipped && wheels < 3 {
            self.dodge_air = true;
        }
        if self.dodge_air && wheels >= 3 && z < 40.0 {
            self.dodge_air = false;
            if let Some((t0, d, linked)) = self.dodge.take() {
                if self.t - t0 <= TICK_LAND_MAX {
                    self.armed = Some(self.t);
                    ev.dash = Some((d, !linked));
                }
            }
        }
        ev
    }
}

/// Per side: 0 armed landings (dashes), 1 links, 2 chain starts, 3..8 dodges by [`TICK_DIRS`], 8..13 armed landings
/// by the dodge's direction (clean-landing rate = 8+c / 3+c).
pub const TICK_SIDE: usize = 13;
pub const N_TICK: usize = 2 * TICK_SIDE;

pub fn tick_link_add(out: &mut [u64; N_TICK], side: usize, e: TickLinkEvent) {
    let o = side * TICK_SIDE;
    if let Some(d) = e.dodge {
        out[o + 3 + d] += 1;
    }
    out[o + 1] += u64::from(e.link);
    if let Some((d, start)) = e.dash {
        out[o] += 1;
        out[o + 2] += u64::from(start);
        out[o + 8 + d] += 1;
    }
}

#[cfg(test)]
mod tests {
    use crate::state::{BallView, CarView, StateView};
    use glam::DVec3;

    fn view(ball: DVec3, cars: Vec<CarView>) -> StateView {
        StateView { tick_count: 0, ball: BallView { pos: ball, ..BallView::default() }, cars }
    }
    fn car(forward: DVec3, ground: bool, flipped: bool, flip_time: f64) -> CarView {
        CarView { forward, wheels_with_contact: [ground; 4], has_flipped: flipped, flip_time, ..CarView::default() }
    }

    /// Kickoff flip, front flip (no turn), half-flip (lands turned around within 1 s), and no false dodge on the
    /// `flip_time` wrap while `has_flipped` stays on.
    #[test]
    fn flip_counter_kickoff_front_and_half_flip() {
        let mid = DVec3::new(0.0, 0.0, 93.0);
        let away = DVec3::new(0.0, 500.0, 93.0);
        let (y, ny) = (DVec3::Y, -DVec3::Y);
        let mut fc = super::FlipCounter::default();
        fc.reset(&view(mid, vec![car(y, true, false, 0.0), car(y, true, false, 0.0)]));
        // car 0 dodges during the kickoff; car 1 does not
        let e = fc.step(&view(mid, vec![car(y, false, true, 0.05), car(y, true, false, 0.0)]));
        assert_eq!((e.dodges.clone(), e.kickoff_done.clone()), (vec![true, false], None));
        // first touch: the kickoff ends
        let e = fc.step(&view(away, vec![car(y, false, true, 0.3), car(y, true, false, 0.0)]));
        assert_eq!(e.kickoff_done, Some(vec![true, false]));
        assert_eq!(e.dodges, vec![false, false], "flip still on: no new dodge");
        // car 0 lands facing the same way: a front flip, not a half-flip
        let e = fc.step(&view(away, vec![car(y, true, false, 0.0), car(y, true, false, 0.0)]));
        assert_eq!(e.half_flips, vec![false, false]);
        // car 1 dodges (backflip), then lands turned around 3 steps later: half-flip
        let e = fc.step(&view(away, vec![car(y, true, false, 0.0), car(y, false, true, 0.05)]));
        assert_eq!(e.dodges, vec![false, true]);
        fc.step(&view(away, vec![car(y, true, false, 0.0), car(DVec3::X, false, true, 0.3)]));
        let e = fc.step(&view(away, vec![car(y, true, false, 0.0), car(ny, true, false, 0.0)]));
        assert_eq!(e.half_flips, vec![false, true]);
        assert_eq!(e.kickoff_done, None, "one kickoff per reset");
        // a turn-around later than 1 s after the dodge is not a half-flip
        fc.step(&view(away, vec![car(y, false, true, 0.05), car(ny, true, false, 0.0)]));
        let mut last = Vec::new();
        for _ in 0..super::HALF_FLIP_STEPS {
            last = fc.step(&view(away, vec![car(y, false, true, 0.5), car(ny, true, false, 0.0)])).half_flips;
        }
        assert_eq!(last, vec![false, false]);
        let e = fc.step(&view(away, vec![car(ny, true, false, 0.0), car(ny, true, false, 0.0)]));
        assert_eq!(e.half_flips, vec![false, false], "too late");
    }

    /// Per-decision deltas of the kernel's mod-256 link counts, per car, including the wrap and a car-count change.
    #[test]
    fn link_counter_deltas_wrap_and_split() {
        let mut lc = super::LinkCounter::default();
        lc.reset(&[(0, 0), (254, 255)]);
        assert_eq!(lc.step(&[(1, 0), (254, 255)]), vec![(1, 0), (0, 0)], "trigger link on car 0 only");
        assert_eq!(lc.step(&[(1, 2), (1, 1)]), vec![(0, 2), (3, 2)], "raw links; car 1 wrapped past 255");
        assert_eq!(lc.step(&[(1, 2), (1, 1)]), vec![(0, 0), (0, 0)], "no new link: zero");
        assert_eq!(lc.step(&[(4, 4), (4, 4)]), vec![(3, 2), (3, 3)]);
        assert_eq!(lc.step(&[(0, 0), (4, 4)]), vec![(0, 0), (0, 0)], "counter zeroed by a reset is not 252 links");
        assert_eq!(lc.step(&[]), vec![], "counters not downloaded: no cars");
    }

    #[test]
    fn possession_clock_times_regains() {
        let mut c = super::PossessionClock::new();
        assert_eq!(c.step([false, false]), vec![]);
        assert_eq!(c.step([true, false]), vec![(0, 2)]); // kickoff: side 0 first after 2 steps
        assert_eq!(c.step([true, false]), vec![]); // side 0 keeps it; side 1's clock still runs from the kickoff
        assert_eq!(c.step([false, false]), vec![]);
        assert_eq!(c.step([false, true]), vec![(1, 5)]); // side 1's first touch, 5 steps after the kickoff
        assert_eq!(c.step([true, true]), vec![(0, 1)]); // 50/50: side 0 regains, both clocks stopped
        assert_eq!(c.step([false, true]), vec![]); // side 0's clock starts
        assert_eq!(c.step([true, false]), vec![(0, 1)]);
    }

    use super::*;

    /// Every slot 0..N_H2H is claimed by exactly one field (no overlap, no
    /// hole). This is the "each field is written once" check for the current
    /// `h2h_worker` index arithmetic.
    #[test]
    fn each_field_is_written_once() {
        let mut owner = vec![None; N_H2H];
        for field in H2H_FIELDS {
            for slot in field.slots() {
                assert!(
                    slot < N_H2H,
                    "{} index {slot} is outside 0..{N_H2H}",
                    field.name
                );
                assert!(
                    owner[slot].is_none(),
                    "slot {slot} claimed by both {} and {}",
                    owner[slot].unwrap(),
                    field.name
                );
                owner[slot] = Some(field.name);
            }
        }
        for (i, name) in owner.iter().enumerate() {
            assert!(name.is_some(), "slot {i} is not written by any field");
        }
        assert_eq!(
            H2H_FIELDS.len() + H2H_FIELDS.iter().filter(|f| f.index_b.is_some()).count(),
            N_H2H
        );
    }

    #[test]
    fn from_array_round_trips() {
        let mut raw = [0u64; N_H2H];
        for (i, slot) in raw.iter_mut().enumerate() {
            *slot = (i as u64 + 1) * 3;
        }
        let named = H2hCounters::from_array(raw);
        assert_eq!(named.to_array(), raw);
        assert_eq!(named.wins, 3);
        assert_eq!(named.steps, 20 * 3);
        assert_eq!(named.passes, [10 * 3, 11 * 3]);
        assert_eq!(named.deepest_car_depth, [54 * 3, 55 * 3]);
        assert_eq!(named.bumps, [56 * 3, 57 * 3]);
        assert_eq!(named.demos, [58 * 3, 59 * 3]);
        assert_eq!(named.all_car_steps, [68 * 3, 69 * 3]);
        assert_eq!(named.half_flips, [76 * 3, 77 * 3]);
        assert_eq!((named.links_trigger, named.links_raw), ([78 * 3, 79 * 3], [80 * 3, 81 * 3]));
    }

    /// Dash (dodge, land 6 ticks later), link 10 ticks after landing that lands again (chain of 2), then a dodge 40
    /// ticks after landing (no link, its landing 35 ticks later is not clean), and direction classes.
    #[test]
    fn tick_link_counts_dashes_links_chains_and_directions() {
        use super::{dodge_dir, tick_link_add, TickLink, N_TICK, TICK_SIDE};
        assert_eq!([dodge_dir(0.0, 1.0), dodge_dir(-1.84, 1.58), dodge_dir(2.6, 0.0), dodge_dir(1.0, -1.0), dodge_dir(0.0, 0.0)], [0, 1, 2, 3, 4]);
        let mut tl = TickLink::new(false);
        let mut out = [0u64; N_TICK];
        // (has_flipped, wheels, z, torque) for n ticks
        let mut run = |f: bool, w: usize, z: f32, tq: (f32, f32), n: usize, out: &mut [u64; N_TICK]| {
            for _ in 0..n {
                let e = tl.tick(f, w, z, tq);
                tick_link_add(out, 0, e);
            }
        };
        run(false, 4, 17.0, (0.0, 0.0), 5, &mut out);
        run(true, 2, 30.0, (0.0, 1.0), 6, &mut out); // fwd dodge
        run(false, 4, 17.0, (0.0, 0.0), 10, &mut out); // landed (clean)
        run(true, 1, 30.0, (2.6, 0.0), 5, &mut out); // side link
        run(false, 3, 18.0, (0.0, 0.0), 40, &mut out); // landed (clean), then 40 ticks
        run(true, 0, 60.0, (1.0, -1.0), 35, &mut out); // back dodge, no link, slow landing
        run(false, 4, 17.0, (0.0, 0.0), 3, &mut out);
        let o = &out[..TICK_SIDE];
        assert_eq!((o[0], o[1], o[2]), (2, 1, 1), "dashes, links, chain starts");
        assert_eq!(&o[3..8], &[1, 0, 1, 1, 0], "dodges by direction");
        assert_eq!(&o[8..13], &[1, 0, 1, 0, 0], "clean landings by direction");
    }
}
