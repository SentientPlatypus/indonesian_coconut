//! TM14b `ChainDash`: pays a wavedash landing (a dodge that lands within
//! `max_dodge_to_land_s`) by the horizontal speed it gained, with a bonus for
//! chaining landings (Titan's boostless speed, EXPERIMENTS.md "TM14b").
//!
//! * **Dodge**: `has_flipped` turns on, or `flip_time` drops while `has_flipped` was off (RocketSim zeroes
//!   it on a dodge and clears `has_flipped` on landing, so a dodge that lands
//!   inside one 8-tick step only shows as the drop; the drop at the end of the 0.65 s flip torque, with
//!   `has_flipped` still on, is not a dodge). The horizontal speed of
//!   the step before is the dodge's start speed.
//! * **Landing**: not on the ground last step, on a world surface now (not the
//!   ball), with a dodge pending. Pays
//!   `min(1, max(0, |v_xy| - start) / CAR_MAX_SPEED) * min(cap, 1 + bonus * chain)`
//!   where `chain` counts landings each within `chain_window_s` of the last.
//! * **Gate**: forward speed or speed toward the ball must be positive, so a
//!   backward dash away from play pays 0.
//!
//! Individual (pays only the dashing car). [`ChainDashTracker`] also feeds the
//! `Events/Wavedashes per min` metrics, so it runs whatever the weight is.

use serde::{Deserialize, Serialize};

use super::StepReward;
use crate::consts::{BACK_WALL_Y, CAR_MAX_SPEED, TICKS_PER_SECOND};
use crate::state::{CarView, StateView};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ChainDashParams {
    /// A landing later than this after the dodge is not a wavedash.
    pub max_dodge_to_land_s: f64,
    /// Landings closer than this extend the chain.
    pub chain_window_s: f64,
    /// Multiplier is `min(chain_cap, 1 + chain_bonus * chain)`.
    pub chain_bonus: f64,
    pub chain_cap: f64,
    /// V2d: a landing that gains less horizontal speed than this (uu/s) pays 0 and ends the chain. 0 = off.
    pub min_gain: f64,
    /// V2d: a chain link whose landing speed is more than this (uu/s) below the previous landing's restarts the chain
    /// (stops brake-and-redash farming). The default is large = off.
    pub monotone_tol: f64,
    /// V2d: a landing with boost (0-100) below this pays `low_boost_mult` times (boostless speed is the point of a
    /// chain). 0 = off.
    pub low_boost_below: f64,
    pub low_boost_mult: f64,
    /// V2e (`INDOCOCO_V2E_CHAIN=1` only): pay x this (normalize expected dash reward per minute to V2d's level).
    pub v2e_pay_scale: f64,
    /// V2e: supersonic speed (uu/s); the pay is also x clamp((supersonic - landing speed) / supersonic, 0, 1), so a
    /// dash landing near supersonic pays ~0.
    pub v2e_supersonic: f64,
    /// V2e regulator: target share of the step's summed |weighted| reward for chain_dash, and the hard stop.
    pub v2e_reg_target: f64,
    pub v2e_reg_hard: f64,
    /// V2e final design: link window (s) from the last floor landing to the next floor-pose dodge start.
    pub v2e_link_window_s: f64,
    /// V2e: a link whose gap is <= this (s) pays in full; linear taper to 0 at `v2e_link_window_s`.
    pub v2e_link_full_s: f64,
    /// V2e: a chain starts only if the speed just before its entry dodge is below this (uu/s); checked once per chain.
    pub v2e_chain_start_max: f64,
    /// V2e: pay multiplier of a lone wavedash landing (base cut ~50%).
    pub v2e_wavedash_scale: f64,
    /// V2e: pay multiplier of chain links (double the per-link pay vs V2d).
    pub v2e_link_scale: f64,
    /// V2e: multiplier when the car moves neither forward nor toward the ball (soft direction bonus: 1 otherwise).
    pub v2e_away_scale: f64,
    /// V2e: cost (reward units, before the chain_dash weight) on a step whose jump+direction choice produced no dodge.
    pub v2e_no_dodge_cost: f64,
    /// V2f: charge `v2e_no_dodge_cost` only when the press was evaluated inside an armed link window and (V2f2) none of
    /// its armed ticks got an applied jump edge (`V2eStep::armed_press_failed`), never for a press outside it.
    pub v2f_no_dodge_armed_only: bool,
    /// V2f: flat bonus (reward units, before the weight) per settled 2nd+ link of a chain, on top of the net-gain pay.
    /// 0 = off. Paid only if the link's dodge started below `v2f_link_max_speed` and the link gained at least
    /// `v2f_link_min_gain` (settle speed - speed before its dodge).
    pub v2f_link_bonus: f64,
    /// V2f: total flat bonus per chain (6 = 12 bonus links at 0.5).
    pub v2f_link_bonus_cap: f64,
    pub v2f_link_min_gain: f64,
    pub v2f_link_max_speed: f64,
    /// V2f: the chain's flat bonus is clawed back when the chain ends more than this (uu/s) below its entry speed.
    /// 0 = off.
    pub v2f_clawback_drop: f64,
    /// V2g2: > 0 holds the 2nd+ link flat bonus until the car is back in floor pose (settled at a floor landing or a
    /// floor-pose dodge) with z never above this (uu) since the link's dodge. 0 = off (V2f/V2g).
    /// shortcut: z sampled at decision ends (8 ticks; the trace has no z); a pop above it shorter than 8 ticks is missed.
    pub v2g2_bonus_max_z: f64,
    /// V2g2: on the per-tick trace a dodge start is only a `has_flipped` rise. The decision-level rule "or flip_time
    /// drops while has_flipped was off" (a dodge + landing inside one 8-tick step) misfires per tick: flip_time keeps
    /// running after a dodge's landing and wraps ~0.65 s after the press, so a car back on 3-4 wheels gets a phantom
    /// dodge, a phantom link if inside the window (V2g 75262M 3v3: 485 of 530 tracker links, 87% of link pay).
    pub v2g2_tick_flip_rise_only: bool,
    /// V2h (Emmett 2026-12-11): flat bonus (reward units, before the weight) per settled link whose dodge started
    /// rocked onto exactly two floor wheels (Titan's pose; checked at the dodge tick and the tick before). It rides on
    /// the real-link guards of the 2nd+ link bonus (start below max speed, gain >= min gain, z held <= v2g2_bonus_max_z),
    /// so a pose that does not lead to a real link within the link window (0.3 s) pays nothing; no standalone pose pay.
    /// 0 = off. Total per chain capped at `v2h_landing_cap`; not clawed back (shortcut: the guards are the check).
    pub v2h_landing_bonus: f64,
    pub v2h_landing_cap: f64,
    /// V2j (Emmett / Chiefs 2026-12-12, after the TS4 scratch clip: popped side-dodges tumbling upside down to z 70-75
    /// farmed the tick counters): hack-proof guards on the per-tick detectors (`step_v2e` pay and the `car_ticks`
    /// metric). A touchdown (a dodge's floor landing, or the floor-pose dodge that settles a link) counts only if all hold;
    /// a failed one is no wavedash, pays nothing and ends the chain. 0 = off for each.
    /// * `v2j_min_up_z`: up.z at the touchdown above this (V2j 0.7).
    /// * `v2j_max_z`: car z on every tick from the dodge through the touchdown at or below this (uu; V2j 40).
    /// * `v2j_min_gain`: horizontal speed gained since the dodge start >= this (uu/s; V2j 200) ...
    /// * `v2j_escape_speed`: ... or touchdown speed >= this (uu/s; V2j 2000), so near-supersonic upkeep links still count.
    pub v2j_min_up_z: f64,
    pub v2j_max_z: f64,
    pub v2j_min_gain: f64,
    pub v2j_escape_speed: f64,
    /// V2j: a dodge that starts less than this (s) after the previous dodge start is never a chain link (V2j 0.08 = 10
    /// ticks; Titan's link-to-link p10 is 0.10 s). Kills multi-tick chatter without clipping Titan-speed chains. 0 = off.
    pub v2j_min_link_gap_s: f64,
    /// V2k (Emmett / Chiefs 2026-12-13, Titan chain mechanics). A link whose dodge came after a jump since the previous
    /// touchdown (a hop: `is_jumping` rose between the landing and the flip) pays this x its net-gain / flat link pay;
    /// a dodge-only link (rock dodge off two wheels, no jump) pays x1. 1.0 = off (V2j).
    pub v2k_hop_link_mult: f64,
    /// V2k: a guarded touchdown (the V2j guards, so it gained speed) with |roll| in [`v2k_tilt_min_deg`, `v2k_tilt_max_deg`],
    /// |roll rate about forward| >= `v2k_tilt_min_rate` (rad/s) and XY yaw slip (forward vs velocity) <= `v2k_tilt_max_slip_deg`
    /// pays this x the touchdown's own pay (the lone wavedash pay or the settled link pay; so it never pays without a real
    /// speed gain). Titan's two-wheel roll tilt, not a powerslide: the handbrake is NOT gated (Titan holds it on ~50% of
    /// chain entries); a flat sideways skid fails the slip gate. 0 = off. The four gates default to Titan's numbers and
    /// only matter once the bonus is on.
    pub v2k_tilt_bonus: f64,
    pub v2k_tilt_min_deg: f64,
    pub v2k_tilt_max_deg: f64,
    pub v2k_tilt_min_rate: f64,
    pub v2k_tilt_max_slip_deg: f64,
    /// V2k: a dodge-only link (not hop-interrupted, 2nd+ dash) whose touchdown roll has the opposite sign of the previous
    /// touchdown's roll in the chain, both |roll| >= `v2k_alt_min_deg`, pays this x the link's pay on top. 0 = off.
    pub v2k_alt_bonus: f64,
    pub v2k_alt_min_deg: f64,
    /// V2k-b (Emmett 2026-12-13, Gene "yeah do that. pay more."): the tilt bonus on a guarded chain ENTRY touchdown (the
    /// lone / entry wavedash pay), x that touchdown's own pay, with the same pose gates. Links keep `v2k_tilt_bonus`.
    /// 0 = entries use `v2k_tilt_bonus` like links (V2k).
    pub v2kb_entry_tilt_bonus: f64,
    /// V2k-b: the tilt pose's roll and roll rate are read over touchdown +-this many ticks: roll = the in-window tick with the
    /// largest |roll| still <= `v2k_tilt_max_deg` (so it must reach `v2k_tilt_min_deg` somewhere inside the band), roll
    /// rate = the window's max |rate|. Slip and the V2j guards stay at the touchdown tick. The bonus is paid when the window
    /// closes (up to this many ticks later, maybe the next decision). 0 = the touchdown tick only, paid at once (V2k).
    pub v2kb_tilt_window_ticks: u32,
    /// V2k-c (Emmett 2026-12-13, after the V2k-b pay-share audit): a dodge-only link's net-gain base pay x this (the
    /// settled link pay the link tilt and alternating bonuses multiply). Hop-interrupted links keep `v2k_hop_link_mult` x the
    /// unscaled base (V2k-b's absolute hop pay); the flat V2f 2nd+ link bonus and the V2h landing bonus are not scaled.
    /// 1.0 = off (V2k-b).
    pub v2kc_dodge_link_mult: f64,
    /// V2k-c: a link touchdown that passes the V2j speed guard only through the `v2j_escape_speed` clause (gain since its
    /// dodge < `v2j_min_gain`) must also hold horizontal speed: v_xy at the link's touchdown >= v_xy at the chain's previous
    /// clean floor touchdown - [`V2KC_HOLD_TOL`]. A failed hold is a failed V2j guard (no pay, the chain ends), so supersonic
    /// dash spam that bleeds speed cannot farm the bigger link pay. Gain-clause links are untouched. false = off (V2k-b).
    pub v2kc_escape_hold: bool,
    /// V2k-d (Emmett 2026-12-13, Gene "uh yeah lets increase payouts per link"): chain-length ramp on dodge-only links. Link k
    /// (k = 1 for the first link after the entry, `V2eChain.link_idx`) multiplies its net-gain base pay (the `v2kc_dodge_link_mult`
    /// base, which the link tilt and alternating bonuses then multiply) by min(`v2kd_link_ramp_cap`, 1 + `v2kd_link_ramp_step` x
    /// (k - 1)). Hop-interrupted links are not ramped (they pay `v2k_hop_link_mult` x the unramped dodge base when
    /// `v2kd_hop_of_dodge_base`, else V2k-c's `v2k_hop_link_mult` x the unscaled base). The flat V2f 2nd+ link bonus and the V2h
    /// landing bonus are not ramped. false = off (V2k-c).
    pub v2kd_link_ramp: bool,
    pub v2kd_link_ramp_step: f64,
    pub v2kd_link_ramp_cap: f64,
    /// V2k-d: hop-interrupted links pay `v2k_hop_link_mult` x the unramped dodge base (`v2kc_dodge_link_mult`), so "hop links x0.1"
    /// stays 0.1 of a dodge-only first link. false = V2k-c (hop links x `v2k_hop_link_mult` of the unscaled base).
    pub v2kd_hop_of_dodge_base: bool,
    /// V2k-e (Emmett 2026-12-14, after V2k-d lost its H2H vs 1797194517): a settled link (dodge-only or hop) pays only on a real
    /// speed gain: v_xy at its settle tick - v_xy just before its dodge >= `v2j_min_gain` (200 uu/s), the same dv the acceleration
    /// logging reads. The `v2j_escape_speed` clause (touchdown v_xy >= 2000) still keeps a fast link structurally valid (the chain
    /// goes on, the logging counts it as fast-clause-only) but it pays nothing: no net-gain base (so no link tilt / alternating), no
    /// V2f flat and no V2h landing bonus. Its high-water gain is still credited (never paid by a later link), and an unpaid
    /// dodge-only link does not advance the chain-length ramp (the next dodge-only link keeps its k). The V2k-c escape-hold guard
    /// only acts on fast-clause links, so it no longer changes pay. false = off (V2k-d).
    pub v2ke_link_gain_only: bool,
    /// V2k-e hold tier (Gene / Emmett 2026-12-14, off by default): with `v2ke_link_gain_only`, a dodge-only link that misses the gain
    /// rule but started at v_xy >= `v2ke_hold_min_speed` (2000) pays `v2ke_hold_link_mult` x its normal (ramped) dodge-link pay, incl.
    /// tilt / alternating / flat bonuses, when it lost no speed (dv_xy >= 0) and the car's horizontal velocity heads toward the ball OR
    /// toward its own net (team decision 2026-12-14: max(cos(velocity, car->ball), cos(velocity, car->own goal)) >= `v2ke_hold_min_cos`,
    /// 0.5 = 60 deg; see [`v2ke_hold_cos`]). A hold-paid link advances the ramp like a paid link. Hop links are unaffected (strict rule).
    /// 0.0 = off, exactly the strict rule (planned value 0.25).
    /// shortcut: the heading is read from the decision-end state (car vel / ball pos), not the settle tick (the trace has no vel vector).
    pub v2ke_hold_link_mult: f64,
    pub v2ke_hold_min_speed: f64,
    pub v2ke_hold_min_cos: f64,
    /// V2k-e share limiter: cap on the chain_dash term's share of the summed |weighted| reward (see [`ShareLimiter`]). Above it, all
    /// chain_dash pay (and the no-dodge cost) is scaled by one factor so the share sits at the cap; below it the factor is exactly 1.
    /// 0 = off. Must be in [0, 1).
    pub v2ke_share_cap: f64,
    /// V2k-e rev 4 (Emmett 2026-12-14, after Gene's V2k-d playtest: many chain starts, almost no links): the whole chain-entry pay
    /// bundle (the lone / entry wavedash pay `V2ePay::wavedash` and its entry tilt bonus `entry_tilt`) is held on the chain the
    /// entry dodge opened and paid only on the settle step of that chain's first PAID link (`link_mult` > 0: the V2k-e gain rule,
    /// or the hold tier when on), into the same two buckets. A chain that ends without a paid link (demo, new non-link dodge, failed
    /// guard, dirty touchdown, link-window timeout) drops it, and a wavedash that opens no chain (start speed >=
    /// `v2e_chain_start_max`) pays nothing. Tilt counts (`entry_tilt_n`) are still taken at the touchdown. false = V2k-e rev 3.
    pub v2ke_defer_entry_pay: bool,
    /// V2k-e rev 5 (Emmett 2026-12-14: with the whole entry held, V2k-e's chain share fell to ~0.0002 as ~99.7% of starts never
    /// linked): with `v2ke_defer_entry_pay`, this fraction of a chain start's entry pay (wavedash + entry tilt) is paid at once (the
    /// touchdown / its tilt-window close) and only the rest is held for the first paid link; a chain end drops only the held rest.
    /// 0.0 = rev 4 exactly (all held). Ignored when `v2ke_defer_entry_pay` is false. Must be in [0, 1].
    /// Guardrail (Emmett): if `V2h/chain starts per car-min` climbs vs V2k-c while `V2h/links per chain` stays flat, set it back to 0.
    pub v2ke_entry_pay_now_frac: f64,
    /// V2k-e rev 4 flip-cancel guard: a non-link dodge whose pitch input is reversed before its touchdown (RocketSim scales the
    /// dodge's pitch torque by 1 - |pitch| when the pitch input has the sign of that torque, i.e. the opposite sign of the dodge's own
    /// pitch: a flip cancel / speedflip) never counts as a chain entry: its touchdown is dirty (no wavedash pay, no tilt, the chain
    /// it opened ends). Signal: the queued pitch (`CarView::pitch_choice`) of the decision with the dodge vs a later decision while
    /// the dodge is still pending (see [`v2ke_cancelled`]). false = off.
    pub v2ke_cancel_guard: bool,
    /// V2k-e rev 4 quick re-dodge: a paid dodge-only link dodged <= `v2ke_quick_full_ticks` after the previous floor touchdown pays
    /// x`v2ke_quick_mult`, linear to x1 at `v2ke_quick_zero_ticks` (x1 after). It multiplies the net-gain base together with the
    /// chain ramp (so the link tilt / alternating bonuses follow, the V2f flat / V2h landing bonuses do not), ramp x quick capped at
    /// `v2kd_link_ramp_cap`; an unpaid link stays 0. Hop links: x1. 1.0 = off.
    pub v2ke_quick_mult: f64,
    pub v2ke_quick_full_ticks: f64,
    pub v2ke_quick_zero_ticks: f64,
    /// V2k-e rev 6 (Emmett 2026-12-14: rev 5's drill link rate stayed ~2% through its first 50M): on `chain_link_drill` steps only
    /// (the tracker was armed by [`ChainDashTracker::arm_seed`] this episode), a paid link's net-gain base pay (base x ramp x quick x
    /// gain / hold mult) is x this. Link tilt and alternating tilt are x that base, so they follow; entry pay, the V2f flat / V2h landing
    /// bonuses and the no-dodge cost do not. Normal play is never affected. Drill steps stay out of the share limiter / V2e regulator
    /// (combined.rs). 1.0 = rev 5 exactly. Must be finite and >= 0.
    pub v2ke_drill_link_mult: f64,
    /// V2k-e rev 7 (Emmett 2026-12-14: drill episodes were 12.3% of episodes but ~0.6% of collected decisions, ~30 vs ~578 decisions):
    /// this fraction of each collector pool's games ([`crate::env::is_drill_env`]: game ids 0, ~1/frac, ~2/frac, ...; at least one game
    /// when > 0) run only `chain_link_drill` episodes, back to back, and every other game drops `chain_link_drill` from its setter mix
    /// ([`crate::env::drill_slice_mix`]). 0.0 = rev 6 exactly (the drill stays one weighted entry of every game's mix). Must be in [0, 1].
    pub v2ke_drill_env_frac: f64,
}

/// V2k-e rev 4: the decision's queued pitch `pitch` reverses a dodge pressed with pitch `dodge_pitch` (flip cancel). Both must be
/// past the dodge deadzone (0.5).
/// shortcut: a partial cancel (|pitch| < 0.5, which only scales the pitch torque down) is not flagged; lower the threshold if
/// Chiefs' replays show half-cancelled entries.
fn v2ke_cancelled(dodge_pitch: f64, pitch: f64) -> bool {
    dodge_pitch.abs() >= 0.5 && pitch.abs() >= 0.5 && dodge_pitch.signum() != pitch.signum()
}

/// V2k-c: speed slack (uu/s) of the escape-clause hold guard (float noise at the 2300 uu/s cap).
/// shortcut: fixed 1 uu/s, make it a param if Chiefs' replays show legit supersonic links shedding a few uu/s on touchdown.
pub const V2KC_HOLD_TOL: f64 = 1.0;


/// V2k-e hold tier heading: the best cosine between the car's horizontal velocity and the horizontal directions car -> ball and
/// car -> its own goal center (x 0, y = -`attack_sign` x `BACK_WALL_Y`: blue defends -5120, orange +5120). 0 for a zero velocity or a car on a target.
fn v2ke_hold_cos(c: &CarView, state: &StateView) -> f64 {
    let h = c.vel.truncate().normalize_or_zero();
    let to_ball = (state.ball.pos - c.pos).truncate().normalize_or_zero();
    let own_goal_y = -c.attack_sign() * BACK_WALL_Y;
    let to_net = (glam::DVec2::new(0.0, own_goal_y) - c.pos.truncate()).normalize_or_zero();
    h.dot(to_ball).max(h.dot(to_net))
}
impl ChainDashParams {
    /// V2k: tilt bonus for an entry / link touchdown (V2k-b: entries may have their own; 0 = the link bonus).
    fn v2k_tilt_mult(&self, entry: bool) -> f64 {
        if entry && self.v2kb_entry_tilt_bonus > 0.0 {
            self.v2kb_entry_tilt_bonus
        } else {
            self.v2k_tilt_bonus
        }
    }

    /// V2k: Titan's two-wheel roll-tilt pose (see `v2k_tilt_bonus`) of a closed window: `roll` = best in-band |roll| (deg,
    /// None if no tick was <= the ceiling), `rate` = max |roll rate|, `slip` = touchdown |yaw slip|.
    fn v2k_tilt_pose(&self, roll: Option<f64>, rate: f64, slip: f64) -> bool {
        roll.is_some_and(|r| r >= self.v2k_tilt_min_deg && r <= self.v2k_tilt_max_deg)
            && rate >= self.v2k_tilt_min_rate
            && slip <= self.v2k_tilt_max_slip_deg
    }

    /// V2k: the touchdown roll `cur` (deg) flips side against the chain's previous touchdown roll `prev`, both steep enough.
    fn v2k_alternates(&self, prev: Option<f64>, cur: f64) -> bool {
        self.v2k_alt_bonus > 0.0
            && prev.is_some_and(|p| p.abs() >= self.v2k_alt_min_deg && cur.abs() >= self.v2k_alt_min_deg && p.signum() != cur.signum())
    }

    /// V2k-c: the escape-clause hold guard of a link touchdown at `speed` that gained `gain` since its dodge, against the
    /// previous floor touchdown's speed `prev` (None = unknown: passes). True when off or the gain clause passes.
    fn v2kc_hold_ok(&self, gain: f64, speed: f64, prev: Option<f64>) -> bool {
        !self.v2kc_escape_hold
            || self.v2j_min_gain <= 0.0
            || gain >= self.v2j_min_gain
            || prev.is_none_or(|v| speed + V2KC_HOLD_TOL >= v)
    }

    /// V2k-d: chain-length ramp multiplier of link `k` (1 = first link after the entry): 1 + step x (k - 1), capped. 1 when off.
    fn v2kd_ramp(&self, k: u32) -> f64 {
        if !self.v2kd_link_ramp || k == 0 {
            return 1.0;
        }
        (1.0 + self.v2kd_link_ramp_step * (f64::from(k) - 1.0)).min(self.v2kd_link_ramp_cap)
    }

    /// V2k-e: a settled link that gained `dv` (uu/s, v_xy at the settle tick - v_xy just before its dodge) may be paid. True when
    /// off (or with no `v2j_min_gain`).
    fn v2ke_gain_ok(&self, dv: f64) -> bool {
        !self.v2ke_link_gain_only || self.v2j_min_gain <= 0.0 || dv >= self.v2j_min_gain
    }

    /// V2k-e hold tier: a link that started at `start` uu/s, gained `dv` and settled with heading cosine `cos` ([`v2ke_hold_cos`]) is hold-paid
    /// (the caller also requires: not a hop, failed the gain rule). False when the tier is off.
    fn v2ke_hold_ok(&self, start: f64, dv: f64, cos: f64) -> bool {
        self.v2ke_hold_link_mult > 0.0 && start >= self.v2ke_hold_min_speed && dv >= 0.0 && cos >= self.v2ke_hold_min_cos
    }

    /// V2k-e rev 4: quick re-dodge multiplier of a link dodged `gap` ticks after the previous floor touchdown (1 when off).
    fn v2ke_quick(&self, gap: u64) -> f64 {
        if self.v2ke_quick_mult <= 1.0 {
            return 1.0;
        }
        let g = gap as f64;
        if g <= self.v2ke_quick_full_ticks {
            self.v2ke_quick_mult
        } else if g >= self.v2ke_quick_zero_ticks {
            1.0
        } else {
            let u = (g - self.v2ke_quick_full_ticks) / (self.v2ke_quick_zero_ticks - self.v2ke_quick_full_ticks);
            self.v2ke_quick_mult + (1.0 - self.v2ke_quick_mult) * u
        }
    }

    /// V2k-e rev 4: chain ramp x quick multiplier, capped at `v2kd_link_ramp_cap` (never below the ramp alone). `ramp` when quick is x1.
    fn v2ke_ramp_quick(&self, ramp: f64, quick: f64) -> f64 {
        if quick > 1.0 {
            (ramp * quick).min(self.v2kd_link_ramp_cap.max(ramp))
        } else {
            ramp
        }
    }

    /// V2j: any hack-proof guard on.
    fn v2j_on(&self) -> bool {
        self.v2j_min_up_z > 0.0 || self.v2j_max_z > 0.0 || self.v2j_min_gain > 0.0 || self.v2j_min_link_gap_s > 0.0
    }

    /// V2j touchdown guard at tick `s`: upright, z held low since the dodge (`max_z` = highest z since the dodge start),
    /// and a real speed gain (`gain` uu/s since the dodge start) or the supersonic escape. True when the guards are off.
    fn v2j_touchdown_ok(&self, s: &TickSample, max_z: f64, gain: f64) -> bool {
        (self.v2j_min_up_z <= 0.0 || s.up_z > self.v2j_min_up_z)
            && (self.v2j_max_z <= 0.0 || max_z.max(s.pos_z) <= self.v2j_max_z)
            && (self.v2j_min_gain <= 0.0
                || gain >= self.v2j_min_gain
                || (self.v2j_escape_speed > 0.0 && s.hspeed >= self.v2j_escape_speed))
    }

    /// V2j: a dodge at `tick` is far enough after the previous dodge start to be a link.
    fn v2j_gap_ok(&self, last_dodge: Option<u64>, tick: u64) -> bool {
        let min = (self.v2j_min_link_gap_s * TICKS_PER_SECOND - 1e-9).ceil();
        self.v2j_min_link_gap_s <= 0.0 || last_dodge.is_none_or(|t| tick.saturating_sub(t) as f64 >= min)
    }
}

/// V2j: the reward config's per-tick guards, copied into the `Events/* (tick)` metric tracker ([`tick_metric_params`]).
static TICK_METRIC_GUARDS: std::sync::OnceLock<ChainDashParams> = std::sync::OnceLock::new();

/// V2j: called where the chain_dash reward is built (rewards/config.rs); the first call wins (one reward config per process).
pub fn set_tick_metric_guards(p: &ChainDashParams) {
    let _ = TICK_METRIC_GUARDS.set(p.clone());
}

/// Params of the `Events/Wavedashes (tick)` / `Events/Chain dashes (tick)` tracker (env.rs): the metric detector
/// (dodge-to-land <= 0.25 s) with the reward's per-tick dodge rule (`v2g2_tick_flip_rise_only`) and V2j guards, so the
/// metric counts exactly what the reward could pay. Without a reward config: the plain metric detector.
#[must_use]
pub fn tick_metric_params() -> ChainDashParams {
    let mut m = ChainDashParams { max_dodge_to_land_s: WAVEDASH_MAX_DODGE_TO_LAND_S, ..ChainDashParams::default() };
    if let Some(g) = TICK_METRIC_GUARDS.get() {
        m.v2g2_tick_flip_rise_only = g.v2g2_tick_flip_rise_only;
        m.v2j_min_up_z = g.v2j_min_up_z;
        m.v2j_max_z = g.v2j_max_z;
        m.v2j_min_gain = g.v2j_min_gain;
        m.v2j_escape_speed = g.v2j_escape_speed;
        m.v2j_min_link_gap_s = g.v2j_min_link_gap_s;
    }
    m
}

/// V2e regulator state (process-wide: all envs share one multiplier). EMA of the chain_dash share of |reward|, and the
/// multiplier applied to the chain_dash pay.
pub static V2E_REG_MULT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static V2E_REG_EMA: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn load(a: &std::sync::atomic::AtomicU64) -> Option<f64> {
    let b = a.load(std::sync::atomic::Ordering::Relaxed);
    (b != 0).then(|| f64::from_bits(b))
}

#[must_use]
pub fn v2e_reg_mult() -> f64 {
    load(&V2E_REG_MULT).unwrap_or(1.0)
}

/// V2e regulator step, called once per env-step with the chain_dash share of this step's summed |weighted| reward
/// (after the multiplier). Cap only (V2e final design: no chain-share target): while the EMA is above `hard` the
/// multiplier is cut x0.9 per step; below `hard` it relaxes back toward 1 (x1.01 per step), never above 1. Clamped to
/// [0.05, 1]. `target` is ignored (kept for config compatibility). The 8% kill switch stays a manual watch.
pub fn v2e_regulate(share: f64, _target: f64, hard: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let ema = load(&V2E_REG_EMA).map_or(share, |e| 0.99 * e + 0.01 * share);
    V2E_REG_EMA.store(ema.to_bits(), Relaxed);
    let mut m = v2e_reg_mult();
    if ema > hard {
        m *= 0.9;
    } else if m < 1.0 {
        m = (m * 1.01).min(1.0);
    }
    V2E_REG_MULT.store(m.clamp(0.05, 1.0).to_bits(), Relaxed);
}

/// V2k-e share limiter: EMA weight of one bucket (one learner iteration, 300k steps). The per-iteration share is already an average
/// over ~10^5 car-steps; 0.2 (effective window ~9 iterations, ~2.7M steps, half-life ~3 iterations) smooths the mode / setter mix noise
/// between iterations and still reacts ~100x faster than V2k-d's drift (~200M steps from passing to failing H2H).
pub const V2KE_SHARE_EMA: f64 = 0.2;
/// V2k-e: floor of the limiter scale (keeps the unscaling chain / scale finite). shortcut: fixed 0.01, only reached at a raw share of
/// ~72% with the 2.5% cap; make it a param if a run ever sits there.
pub const V2KE_MIN_SCALE: f64 = 0.01;
/// V2k-e: fixed-point units per reward unit of the limiter's bucket sums (integer adds commute, so a bucket's sums do not depend on
/// the order the env threads report in).
const V2KE_FIX: f64 = 1e9;

/// V2k-e share limiter (Emmett 2026-12-14): keeps the chain_dash term's share of the summed |weighted| reward at or below `cap`
/// (`[chain_dash] v2ke_share_cap`).
/// * share = sum over a bucket of |chain_dash weighted| / sum of |all terms weighted| (ratio of sums: the literal "total chain-dash
///   reward / total reward"; the per-step mean `V2h/chain pay share total` is dominated by steps with a tiny |reward|).
/// * bucket = the steps rewarded while the learner's published cumulative step count (`team::global_step`, updated once per
///   iteration) has one value. When it changes, the closed bucket's raw share (its chain sum unscaled by the bucket's own scale; every
///   chain_dash pay and the no-dodge cost carry the scale, so this is exact) enters an EMA (`V2KE_SHARE_EMA`), and the next bucket's
///   scale is [`ShareLimiter::scale_for`] of it: exactly 1 at or below the cap, else the factor that puts that share at the cap.
/// * deterministic: the scale is constant within a bucket and a pure function of the closed buckets' integer sums.
///   shortcut: a step that straddles the iteration boundary can land in either bucket (thread timing); one step of ~10^5, ignored.
/// * no step source (h2h / evals / tests) = one bucket forever = scale 1. A restart starts again at scale 1 (the first iteration).
#[derive(Clone, Debug, PartialEq)]
pub struct ShareLimiter {
    cap: f64,
    key: u64,
    chain: u64,
    total: u64,
    ema: Option<f64>,
    scale: f64,
}

impl ShareLimiter {
    #[must_use]
    pub const fn new(cap: f64) -> Self {
        Self { cap, key: 0, chain: 0, total: 0, ema: None, scale: 1.0 }
    }

    /// Scale that puts a raw (unscaled) chain share `share` at `cap`: m C / (m C + O) = cap with C / O = share / (1 - share), i.e.
    /// m = cap (1 - share) / ((1 - cap) share). Exactly 1 when off, at or below the cap.
    #[must_use]
    pub fn scale_for(cap: f64, share: f64) -> f64 {
        if cap <= 0.0 || share.is_nan() || share <= cap {
            return 1.0;
        }
        (cap * (1.0 - share) / ((1.0 - cap) * share)).clamp(V2KE_MIN_SCALE, 1.0)
    }

    fn roll(&mut self, key: u64) {
        if key == self.key {
            return;
        }
        if self.total > 0 {
            let chain = self.chain as f64 / V2KE_FIX / self.scale;
            let other = self.total.saturating_sub(self.chain) as f64 / V2KE_FIX;
            if chain + other > 0.0 {
                let raw = chain / (chain + other);
                let e = self.ema.map_or(raw, |e| e + V2KE_SHARE_EMA * (raw - e));
                self.ema = Some(e);
                self.scale = Self::scale_for(self.cap, e);
            }
        }
        self.key = key;
        self.chain = 0;
        self.total = 0;
    }

    /// The scale for a step rewarded at learner step `key`.
    pub fn scale(&mut self, key: u64) -> f64 {
        self.roll(key);
        self.scale
    }

    /// Adds one step's |chain_dash weighted| and summed |weighted| (all terms, chain_dash included) at learner step `key`.
    /// Returns (the scale of this bucket, the EMA raw share so far).
    pub fn observe(&mut self, key: u64, chain_abs: f64, total_abs: f64) -> (f64, Option<f64>) {
        self.roll(key);
        let fix = |x: f64| if x.is_finite() && x > 0.0 { (x * V2KE_FIX).round() as u64 } else { 0 };
        self.chain = self.chain.saturating_add(fix(chain_abs));
        self.total = self.total.saturating_add(fix(total_abs));
        (self.scale, self.ema)
    }

    /// V2k-e rev 7 (Emmett 2026-12-14): [`Self::observe`] for a normal-game step only. A `chain_link_drill` step (`drill`) is not counted at
    /// all (neither its chain pay nor its total), so drill pay can never move the measured share or the scale. None for a drill step.
    pub fn observe_step(&mut self, drill: bool, key: u64, chain_abs: f64, total_abs: f64) -> Option<(f64, Option<f64>)> {
        (!drill).then(|| self.observe(key, chain_abs, total_abs))
    }
}

/// V2k-e rev 7: the (V2e regulator mult, share limiter scale) a step's chain_dash pay is multiplied by: both 1 on a `chain_link_drill` step
/// (`drill`), because both controls measure normal games only and must not act on the drill either.
#[must_use]
pub fn drill_free_scales(drill: bool, reg: f64, lim: f64) -> (f64, f64) {
    if drill { (1.0, 1.0) } else { (reg, lim) }
}

/// V2k-e: the process-wide limiter (all envs share one scale, like the V2e regulator).
static SHARE_LIMITER: std::sync::Mutex<ShareLimiter> = std::sync::Mutex::new(ShareLimiter::new(0.0));

fn share_limiter() -> std::sync::MutexGuard<'static, ShareLimiter> {
    SHARE_LIMITER.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// V2k-e: set from the reward config where chain_dash is built (rewards/config.rs). A changed cap restarts the limiter.
///
/// # Panics
/// If `cap` is not in [0, 1) (1 would divide by zero in the scale).
pub fn set_share_limiter_cap(cap: f64) {
    assert!((0.0..1.0).contains(&cap), "chain_dash v2ke_share_cap must be in [0, 1), got {cap}");
    let mut l = share_limiter();
    if l.cap != cap {
        *l = ShareLimiter::new(cap);
    }
}

/// V2k-e: the configured cap (0 = off).
#[must_use]
pub fn share_limiter_cap() -> f64 {
    share_limiter().cap
}

/// V2k-e: the chain_dash pay scale at learner step `key` (1 when off).
#[must_use]
pub fn share_limiter_scale(key: u64) -> f64 {
    share_limiter().scale(key)
}

/// V2k-e: one step's shares into the limiter (combined.rs). See [`ShareLimiter::observe`].
pub fn share_limiter_observe(key: u64, chain_abs: f64, total_abs: f64) -> (f64, Option<f64>) {
    share_limiter().observe(key, chain_abs, total_abs)
}

/// V2k-e rev 7: one step into the limiter, normal games only ([`ShareLimiter::observe_step`]; None = a drill step, not counted).
pub fn share_limiter_observe_step(drill: bool, key: u64, chain_abs: f64, total_abs: f64) -> Option<(f64, Option<f64>)> {
    share_limiter().observe_step(drill, key, chain_abs, total_abs)
}

impl Default for ChainDashParams {
    fn default() -> Self {
        // shortcut: window values reasoned from a ts8 jump/release/dodge cycle
        // (~24 ticks + fall), not fit to replays; tune from Events/Chain length.
        Self {
            max_dodge_to_land_s: 0.5,
            chain_window_s: 0.5,
            chain_bonus: 0.5,
            chain_cap: 3.0,
            min_gain: 0.0,
            monotone_tol: 1e9,
            low_boost_below: 0.0,
            low_boost_mult: 1.0,
            v2e_pay_scale: 1.0,
            v2e_supersonic: 2200.0,
            v2e_reg_target: 0.015,
            v2e_reg_hard: 0.03,
            v2e_link_window_s: 0.3,
            v2e_link_full_s: 0.1,
            v2e_chain_start_max: 1600.0,
            v2e_wavedash_scale: 0.5,
            v2e_link_scale: 2.0,
            v2e_away_scale: 0.5,
            // Smoke (exp_V2e_smoke, 2026-12-04): 0.01 x chain weight 40 made the cost ~4% of |reward| and pinned the regulator
            // at its 0.05 floor; 0.001 keeps the cost ~0.4% share.
            v2e_no_dodge_cost: 0.001,
            v2f_no_dodge_armed_only: false,
            v2f_link_bonus: 0.0,
            v2f_link_bonus_cap: 6.0,
            v2f_link_min_gain: 50.0,
            v2f_link_max_speed: 2200.0,
            v2f_clawback_drop: 200.0,
            v2g2_bonus_max_z: 0.0,
            v2g2_tick_flip_rise_only: false,
            v2h_landing_bonus: 0.0,
            v2h_landing_cap: 1.5,
            v2j_min_up_z: 0.0,
            v2j_max_z: 0.0,
            v2j_min_gain: 0.0,
            v2j_escape_speed: 0.0,
            v2j_min_link_gap_s: 0.0,
            v2k_hop_link_mult: 1.0,
            v2k_tilt_bonus: 0.0,
            v2k_tilt_min_deg: 10.0,
            v2k_tilt_max_deg: 28.0,
            v2k_tilt_min_rate: 2.5,
            v2k_tilt_max_slip_deg: 25.0,
            v2k_alt_bonus: 0.0,
            v2k_alt_min_deg: 8.0,
            v2kb_entry_tilt_bonus: 0.0,
            v2kb_tilt_window_ticks: 0,
            v2kc_dodge_link_mult: 1.0,
            v2kc_escape_hold: false,
            v2kd_link_ramp: false,
            v2kd_link_ramp_step: 0.5,
            v2kd_link_ramp_cap: 3.0,
            v2kd_hop_of_dodge_base: false,
            v2ke_link_gain_only: false,
            v2ke_hold_link_mult: 0.0,
            v2ke_hold_min_speed: 2000.0,
            v2ke_hold_min_cos: 0.5,
            v2ke_share_cap: 0.0,
            v2ke_defer_entry_pay: false,
            v2ke_entry_pay_now_frac: 0.0,
            v2ke_cancel_guard: false,
            v2ke_quick_mult: 1.0,
            v2ke_quick_full_ticks: 20.0,
            v2ke_quick_zero_ticks: 40.0,
            v2ke_drill_link_mult: 1.0,
            v2ke_drill_env_frac: 0.0,
        }
    }
}

/// One wavedash landing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Landing {
    /// Clipped horizontal speed gain over `CAR_MAX_SPEED`, in `[0, 1]`.
    pub gain: f64,
    /// Earlier landings in this chain (0 = first dash).
    pub chain: u32,
    /// Forward speed or speed toward the ball is positive.
    pub toward_play: bool,
    /// Horizontal speed gained over the dodge's start speed (uu/s, unclipped).
    pub gain_uu: f64,
    /// Boost (0-100) at the landing.
    pub boost: f64,
    /// Horizontal speed at the landing (uu/s).
    pub land_speed: f64,
}

#[derive(Clone, Debug, Default)]
struct CarDash {
    prev_hspeed: f64,
    prev_on_ground: bool,
    prev_has_flipped: bool,
    prev_flip_time: f64,
    /// (tick, start speed) of the dodge awaiting a landing.
    dodge: Option<(u64, f64)>,
    last_land: Option<u64>,
    /// Horizontal speed at the previous landing (V2d monotone gate).
    last_speed: f64,
    chain: u32,
    /// Previous tick: >= 3 floor wheels.
    prev_floor: bool,
    /// A chain link whose net gain is not settled yet (V2e).
    pending_link: bool,
    /// The pending dodge (awaiting its landing) was a chain link (V2e).
    dodge_is_link: bool,
    /// V2e net chain state.
    v2e: V2eChain,
    /// V2g2: max decision-end z since the pending link's dodge.
    link_max_z: f64,
    /// V2h: floor wheels on the previous tick (the pose the press was made in).
    prev_floor_wheels: u8,
    /// V2j: highest per-tick z since the last dodge start, and that dodge's tick.
    dodge_max_z: f64,
    last_dodge: Option<u64>,
    /// V2k: `is_jumping` on the previous tick, and a jump (a rise of it) since the last floor touchdown (a hop).
    prev_is_jumping: bool,
    hop_since_land: bool,
    /// V2k-b: (|roll| deg, |roll rate|) of the last two ticks (newest last; `tilt_hist_n` valid) and the touchdown whose
    /// tilt window is still open.
    tilt_hist: [(f64, f64); 2],
    tilt_hist_n: u8,
    tilt_open: Option<TiltWindow>,
    /// V2k-e rev 4: queued pitch of the pending dodge's decision and whether a later decision reversed it (flip cancel).
    dodge_pitch: f64,
    dodge_cancelled: bool,
    /// V2k-e rev 4: serial of the last chain opened (tilt windows remember theirs), and a drill spawn pre-armed as a landed entry
    /// (until its first dodge a settle onto 3+ wheels is not a dirty touchdown).
    chain_seq: u32,
    seeded: bool,
}

/// V2k-b: a guarded touchdown's tilt window (touchdown +-`v2kb_tilt_window_ticks`), closed after `left` more ticks.
#[derive(Clone, Copy, Debug)]
struct TiltWindow {
    left: u32,
    /// Largest |roll| (deg) seen in the window that is still <= the ceiling; max |roll rate| (rad/s) seen.
    roll: Option<f64>,
    rate: f64,
    /// |yaw slip| (deg) at the touchdown tick.
    slip: f64,
    /// The touchdown's own pay (the tilt bonus multiplies it) and whether it was a chain entry (lone / entry wavedash).
    base: f64,
    entry: bool,
    /// V2k-e rev 4: the chain (`V2eChain::seq`) current at the touchdown; a deferred entry tilt only joins that chain's held pay.
    seq: u32,
}

impl TiltWindow {
    fn add(&mut self, roll_abs: f64, rate_abs: f64, max_deg: f64) {
        if roll_abs <= max_deg && self.roll.is_none_or(|r| roll_abs > r) {
            self.roll = Some(roll_abs);
        }
        self.rate = self.rate.max(rate_abs);
    }
}

/// V2e: one chain = an entry dodge (speed before it < `v2e_chain_start_max`, checked once) and the links after it.
/// Pay is on the chain's NET speed gain: a link pays only for how far it pushes the chain's high-water speed above
/// the entry speed, so a backward entry's loss must be earned back first.
#[derive(Clone, Copy, Debug, Default)]
struct V2eChain {
    active: bool,
    /// Horizontal speed just before the entry dodge.
    start_speed: f64,
    /// Highest horizontal speed reached since the entry dodge.
    hwm: f64,
    /// Part of `hwm - start_speed` already paid (uu/s).
    credited: f64,
    /// Tick of the last floor landing (any landing on the floor).
    last_floor_land: Option<u64>,
    /// V2k-c: horizontal speed at that clean floor landing (the escape-clause hold guard's reference).
    last_land_speed: Option<f64>,
    /// Links in this chain.
    links: u32,
    /// Taper / direction factor of the latest link.
    taper: f64,
    dir: f64,
    /// V2f: speed just before the pending link's dodge, and its index in the chain (1 = first link).
    link_start: f64,
    link_idx: u32,
    /// V2f: flat link bonus paid in this chain (clawed back on a slow chain end).
    bonus_paid: f64,
    /// V2h: the pending link's dodge started on exactly two floor wheels; the chain's landing bonus paid so far.
    link_two: bool,
    landing_paid: f64,
    /// V2k: the pending link's dodge followed a jump since the last touchdown, and the roll (deg) of the chain's last
    /// clean touchdown.
    link_hop: bool,
    last_roll: Option<f64>,
    /// V2k-d fix: ramp index of the pending link = dodge-only links since the entry or the last hop link (0 after a hop
    /// link, so the next dodge-only link is k = 1). Only read when `v2kd_link_ramp`.
    ramp_k: u32,
    /// V2k-e rev 4: this chain's serial (`CarDash::chain_seq`); its entry pay held for the first paid link (`v2ke_defer_entry_pay`:
    /// wavedash and entry tilt parts); the pending link's dodge tick - the previous floor touchdown tick (quick re-dodge).
    seq: u32,
    entry_held: bool,
    held_wd: f64,
    held_tilt: f64,
    link_gap: u64,
}

/// V2k / V2k-b: a guarded touchdown with pay `base` (`entry`: lone / entry wavedash, else a settled link) opens its tilt
/// window from the last `v2kb_tilt_window_ticks` ticks of `hist` (newest last, `hist_n` valid) and the touchdown `s`;
/// with window 0 it closes (pays) at once, exactly the V2k touchdown-tick rule.
#[allow(clippy::too_many_arguments)]
fn v2kb_open_tilt(
    p: &ChainDashParams,
    open: &mut Option<TiltWindow>,
    hist: &[(f64, f64); 2],
    hist_n: u8,
    s: &TickSample,
    base: f64,
    entry: bool,
    pay: &mut V2ePay,
    chain: &mut V2eChain,
) {
    if let Some(w) = open.take() {
        // cannot happen at the V2j link gap (>= 10 ticks between touchdowns) with a 2-tick window; close it, never drop it
        v2kb_close_tilt(p, &w, pay, chain);
    }
    let mut w = TiltWindow { left: p.v2kb_tilt_window_ticks, roll: None, rate: 0.0, slip: s.yaw_slip_deg.abs(), base, entry, seq: chain.seq };
    let k = (p.v2kb_tilt_window_ticks as usize).min(usize::from(hist_n)).min(2);
    for &(r, q) in &hist[2 - k..] {
        w.add(r, q, p.v2k_tilt_max_deg);
    }
    w.add(s.roll_deg().abs(), s.roll_rate.abs(), p.v2k_tilt_max_deg);
    if w.left == 0 {
        v2kb_close_tilt(p, &w, pay, chain);
    } else {
        *open = Some(w);
    }
}

/// V2k / V2k-b: pays a closed tilt window if its pose is Titan's (entry -> `entry_tilt`, link -> `tilt`). The touchdown is
/// counted as scored here, not at the touchdown, so a window closing in the next decision keeps its scored / qualified counts
/// in the same step (the per-step tilted shares would otherwise drop the deferred qualifiers).
fn v2kb_close_tilt(p: &ChainDashParams, w: &TiltWindow, pay: &mut V2ePay, chain: &mut V2eChain) {
    pay.landing_n += 1;
    pay.entry_landing_n += u32::from(w.entry);
    let mult = p.v2k_tilt_mult(w.entry);
    if mult > 0.0 && p.v2k_tilt_pose(w.roll, w.rate, w.slip) {
        pay.tilt_n += 1;
        if w.entry {
            let amt = mult * w.base;
            if p.v2ke_defer_entry_pay {
                // V2k-e rev 4: held on its chain for the first paid link; the window of an ended / replaced chain is dropped
                if chain.active && chain.seq == w.seq && chain.entry_held {
                    // V2k-e rev 5: the now-part is paid at the window close, the rest held (frac 0: all held, rev 4)
                    // shortcut: a chain that ends inside the +-2 tick window loses the now-part too (rev 4 gating kept); pay it
                    // regardless if V2h/entry pay deferred-dropped frac shows many such ends.
                    let now = p.v2ke_entry_pay_now_frac * amt;
                    pay.entry_tilt += now;
                    chain.held_tilt += amt - now;
                }
            } else {
                pay.entry_tilt += amt;
            }
            pay.entry_tilt_n += 1;
        } else {
            pay.tilt += mult * w.base;
        }
    }
}

/// V2f: the chain's flat bonus to claw back when it ends at `end_speed` (0 if it ended within `v2f_clawback_drop`).
fn v2f_clawback(v: &V2eChain, end_speed: f64, p: &ChainDashParams) -> f64 {
    if v.active && p.v2f_clawback_drop > 0.0 && v.bonus_paid > 0.0 && end_speed < v.start_speed - p.v2f_clawback_drop {
        v.bonus_paid
    } else {
        0.0
    }
}

fn hspeed(c: &CarView) -> f64 {
    c.vel.truncate().length()
}

/// V2c: dodge-to-landing window of the *metric* detector (`ChainDashTracker::default()`: training
/// `Events/Wavedashes per min`, h2h `wavedashes_per_car_min_*`). subtr-actor's wavedashes land 0.07-0.23 s after the
/// dodge; 0.5 s also counted flips that merely landed (EXPERIMENTS.md "V2c", step 2). The reward keeps its configured
/// `[chain_dash] max_dodge_to_land_s` (default 0.5, so older configs are unchanged; v2c.toml sets 0.25).
pub const WAVEDASH_MAX_DODGE_TO_LAND_S: f64 = 0.25;

/// Per-car wavedash / chain detector.
#[derive(Clone, Debug)]
pub struct ChainDashTracker {
    params: ChainDashParams,
    cars: Vec<CarDash>,
    /// V2k-d logging of the current step (chain ends, settled link indices); copied by `ChainDash::get_rewards`.
    log: ChainLog,
    /// V2k-e rev 6: this episode is a `chain_link_drill` (set by [`Self::arm_seed`], cleared by [`Self::reset`]).
    drill: bool,
}

impl Default for ChainDashTracker {
    fn default() -> Self {
        Self::new(ChainDashParams { max_dodge_to_land_s: WAVEDASH_MAX_DODGE_TO_LAND_S, ..ChainDashParams::default() })
    }
}

impl ChainDashTracker {
    #[must_use]
    pub fn new(params: ChainDashParams) -> Self {
        Self { params, cars: Vec::new(), log: ChainLog::default(), drill: false }
    }

    /// V2e links in car `car`'s current chain (0 when no chain / a new chain just started); eval read-out.
    #[must_use]
    pub fn v2e_chain_links(&self, car: usize) -> u32 {
        self.cars.get(car).map_or(0, |d| d.v2e.links)
    }

    pub fn reset(&mut self, initial: &StateView) {
        self.drill = false;
        self.cars = initial
            .cars
            .iter()
            .map(|c| CarDash {
                prev_hspeed: hspeed(c),
                prev_on_ground: c.on_ground(),
                prev_has_flipped: c.has_flipped,
                prev_flip_time: c.flip_time,
                ..CarDash::default()
            })
            .collect();
    }

    /// Landings this step, in car order.
    pub fn step(&mut self, state: &StateView) -> Vec<Option<Landing>> {
        if self.cars.len() != state.cars.len() {
            self.reset(state);
            return vec![None; state.cars.len()];
        }
        let p = &self.params;
        let tick = state.tick_count;
        let max_age = (p.max_dodge_to_land_s * TICKS_PER_SECOND) as u64;
        let window = (p.chain_window_s * TICKS_PER_SECOND) as u64;
        state
            .cars
            .iter()
            .zip(self.cars.iter_mut())
            .map(|(c, d)| {
                let hs = hspeed(c);
                let mut out = None;
                if c.is_demoed() {
                    *d = CarDash::default();
                } else {
                    // The `flip_time` drop only counts when the car was not flipping last step: RocketSim also resets
                    // `flip_time` when the 0.65 s flip torque ends (has_flipped stays true), and that wrap is not a dodge
                    // (it paid and chained any flip that landed 0.65-0.9 s after its dodge).
                    let dodged = !d.prev_has_flipped && (c.has_flipped || c.flip_time + 1e-6 < d.prev_flip_time);
                    if dodged {
                        d.dodge = Some((tick, d.prev_hspeed));
                    }
                    if let Some((t0, start)) = d.dodge {
                        if tick.saturating_sub(t0) > max_age {
                            d.dodge = None;
                        } else if !d.prev_on_ground && c.on_world_surface() {
                            let gain_uu = (hs - start).max(0.0);
                            let linked = matches!(d.last_land, Some(t) if tick.saturating_sub(t) <= window);
                            // V2d gates (defaults = off): a link must not land slower than the last one, and a landing
                            // that gains < min_gain does not extend or restart a chain.
                            let monotone = hs + p.monotone_tol >= d.last_speed;
                            d.chain = if linked && monotone && gain_uu >= p.min_gain { d.chain + 1 } else { 0 };
                            d.last_land = if gain_uu >= p.min_gain { Some(tick) } else { None };
                            d.last_speed = hs;
                            d.dodge = None;
                            let to_ball = (state.ball.pos - c.pos).truncate().normalize_or_zero();
                            let toward_play = c.vel.dot(c.forward) > 0.0 || c.vel.truncate().dot(to_ball) > 0.0;
                            let gain = (gain_uu / CAR_MAX_SPEED).min(1.0);
                            out = Some(Landing { gain, chain: d.chain, toward_play, gain_uu, boost: c.boost, land_speed: hs });
                        }
                    }
                }
                d.prev_hspeed = hs;
                d.prev_on_ground = c.on_ground();
                d.prev_has_flipped = c.has_flipped;
                d.prev_flip_time = c.flip_time;
                out
            })
            .collect()
    }
}

/// Floor pose of Chiefs' replay proxy (`replay-tools/chain_analysis.py` `floor_pose`): low, inside the walls, wheels down.
#[must_use]
pub fn replay_floor_pose(c: &CarView) -> bool {
    c.pos.z <= 40.0 && c.pos.x.abs() <= 4000.0 && c.pos.y.abs() <= 5040.0 && c.up.z > 0.5
}

/// Link window of the replay proxy: a new dash that dodges within 0.3 s of the previous short dash's floor landing.
pub const REPLAY_PROXY_LINK_S: f64 = 0.3;

/// What [`ReplayProxyDash::step`] saw for one car this step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProxyEvent {
    /// A short dash landed: dodge then 3+ world-surface wheels in [`replay_floor_pose`] within
    /// [`WAVEDASH_MAX_DODGE_TO_LAND_S`].
    pub dash: bool,
    /// This step's dodge started within [`REPLAY_PROXY_LINK_S`] of the previous short dash's landing.
    pub link: bool,
}

#[derive(Clone, Debug, Default)]
struct ProxyCar {
    prev_on_ground: bool,
    prev_has_flipped: bool,
    prev_flip_time: f64,
    dodge: Option<u64>,
    last_land: Option<u64>,
}

/// Eval wavedash / link counter that matches Chiefs' replay proxy, so sim h2h rates compare 1:1 with replay counts:
/// a dash is a dodge pulse <= 0.25 s that ends in floor pose (walls, ceiling and ball landings do not count; no speed
/// gate), and a link is a new dodge within 0.3 s of the previous dash's floor landing (no gain/monotone gates).
/// shortcut: sampled once per decision step (8 ticks), so durations are +-1 step; upgrade to the V2e tick ring if the
/// sim-vs-replay comparison needs finer timing.
#[derive(Clone, Debug, Default)]
pub struct ReplayProxyDash {
    cars: Vec<ProxyCar>,
}

impl ReplayProxyDash {
    pub fn reset(&mut self, initial: &StateView) {
        self.cars = initial
            .cars
            .iter()
            .map(|c| ProxyCar {
                prev_on_ground: c.on_ground(),
                prev_has_flipped: c.has_flipped,
                prev_flip_time: c.flip_time,
                ..ProxyCar::default()
            })
            .collect();
    }

    /// Events this step, in car order.
    pub fn step(&mut self, state: &StateView) -> Vec<ProxyEvent> {
        if self.cars.len() != state.cars.len() {
            self.reset(state);
            return vec![ProxyEvent::default(); state.cars.len()];
        }
        let tick = state.tick_count;
        let max_age = (WAVEDASH_MAX_DODGE_TO_LAND_S * TICKS_PER_SECOND) as u64;
        let link_window = (REPLAY_PROXY_LINK_S * TICKS_PER_SECOND) as u64;
        state
            .cars
            .iter()
            .zip(self.cars.iter_mut())
            .map(|(c, d)| {
                let mut ev = ProxyEvent::default();
                if c.is_demoed() {
                    *d = ProxyCar::default();
                } else {
                    // Same dodge rule as `ChainDashTracker::step`.
                    if !d.prev_has_flipped && (c.has_flipped || c.flip_time + 1e-6 < d.prev_flip_time) {
                        d.dodge = Some(tick);
                        ev.link = matches!(d.last_land, Some(t) if tick.saturating_sub(t) <= link_window);
                    }
                    if let Some(t0) = d.dodge {
                        if tick.saturating_sub(t0) > max_age {
                            d.dodge = None;
                        } else if !d.prev_on_ground && c.on_world_surface() {
                            d.dodge = None;
                            if replay_floor_pose(c) {
                                ev.dash = true;
                                d.last_land = Some(tick);
                            }
                        }
                    }
                }
                d.prev_on_ground = c.on_ground();
                d.prev_has_flipped = c.has_flipped;
                d.prev_flip_time = c.flip_time;
                ev
            })
            .collect()
    }
}

/// The reward term over [`ChainDashTracker`].
pub struct ChainDash {
    tracker: ChainDashTracker,
    /// V2e per-tick trace of the step being rewarded.
    v2e: Option<crate::v2e::V2eStep>,
    /// V2h logging of the last step (see [`StepReward::extra_metrics`]).
    log: ChainLog,
    /// V2k-e rev 8: a drill-slice episode (link or demo drill): no share limiter / V2e regulator scaling (set per episode).
    drill_free: bool,
}

/// V2h per-step chain pay split and press stats (all cars of the step).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct ChainLog {
    /// Sum over cars of |scaled pay| by source (before the term weight).
    entry: f64,
    link: f64,
    landing: f64,
    dodge_n: u32,
    repress: u32,
    /// Dodge-step cars, and those whose queued controls carried roll.
    press_cars: u32,
    roll_cars: u32,
    /// V2k: summed |scaled pay| of the tilt / alternating bonuses and the counters behind their shares.
    tilt: f64,
    alt: f64,
    landing_n: u32,
    tilt_n: u32,
    entry_tilt: f64,
    entry_landing_n: u32,
    entry_tilt_n: u32,
    alt_elig: u32,
    alt_n: u32,
    link_n: u32,
    hop_links: u32,
    /// V2k-d logging: chains that ended in this step and the links they had (links per chain = links / chains), settled links
    /// by index k (1, 2, 3, 4, 5+; the chain-length ramp's k) and the summed ramp multiplier of the settled dodge-only links.
    chains_ended: u32,
    chain_links_ended: u32,
    link_k: [u32; 5],
    ramp_sum: f64,
    ramp_n: u32,
    /// Acceleration logging (2026-12-14, Gene "add acceleration to dashboard"): settled links' dv_xy = v_xy at the settle
    /// tick - v_xy just before the link's dodge (signed), summed separately for dodge-only and hop links, plus how many
    /// settled links gained >= v2j_min_gain and how many passed the speed guard only through the v_xy >= escape clause.
    dv_dodge_sum: f64,
    dv_dodge_n: u32,
    dv_hop_sum: f64,
    dv_hop_n: u32,
    gain_n: u32,
    fast_only_n: u32,
    /// V2k-e: settled links paid through the hold tier (`v2ke_hold_link_mult` > 0).
    hold_n: u32,
    /// V2k-e rev 4: summed quick re-dodge multiplier of the paid dodge-only links (`ramp_n` of them, `quick_n` here), and the
    /// deferred entry pays released by a paid link / dropped (chain ended first, or no chain opened).
    quick_sum: f64,
    quick_n: u32,
    entry_released_n: u32,
    entry_dropped_n: u32,
    /// V2k-e rev 5: |held| entry pay (the deferred part only, after the now-part) released by a first paid link / dropped at a chain end,
    /// and chain starts (entry wavedash touchdowns that open / keep a chain, deferral on or off) over `cars` cars this step.
    entry_held_released: f64,
    entry_held_dropped: f64,
    chain_start_n: u32,
    cars: u32,
    /// Ended chains with >= 1 link: summed chain entry speed (v_xy before the entry dodge) and exit speed (v_xy at the
    /// chain's last clean floor touchdown).
    chain_entry_sum: f64,
    chain_exit_sum: f64,
    chain_speed_n: u32,
}

impl ChainLog {
    /// V2k-d: a chain with `links` links ended.
    fn end_chain(&mut self, links: u32) {
        self.chains_ended += 1;
        self.chain_links_ended += links;
    }

    /// Acceleration logging: a chain of `v` ended now (at speed `now`). Only chains with >= 1 link count; the exit speed is
    /// the chain's last clean floor touchdown (`last_land_speed`), or `now` if none is recorded.
    fn end_chain_speed(&mut self, v: &V2eChain, now: f64) {
        // V2k-e rev 4: a chain ending with its entry pay still held drops it (every chain end calls this, active chains only)
        self.entry_dropped_n += u32::from(v.entry_held);
        if v.entry_held {
            self.entry_held_dropped += v.held_wd.abs() + v.held_tilt.abs();
        }
        if v.links >= 1 {
            self.chain_entry_sum += v.start_speed;
            self.chain_exit_sum += v.last_land_speed.unwrap_or(now);
            self.chain_speed_n += 1;
        }
    }
}

impl ChainDash {
    #[must_use]
    pub fn new(params: ChainDashParams) -> Self {
        Self { tracker: ChainDashTracker::new(params), v2e: None, log: ChainLog::default(), drill_free: false }
    }

    /// V2e supersonic headroom: clamp((supersonic - landing speed) / supersonic, 0, 1). The landing speed is the
    /// dodge start speed + gain (gain is clipped at 0).
    fn v2e_headroom(&self, l: &Landing) -> f64 {
        let ss = self.tracker.params.v2e_supersonic;
        if ss <= 0.0 {
            return 1.0;
        }
        ((ss - l.land_speed) / ss).clamp(0.0, 1.0)
    }

    fn pay(&self, l: &Landing) -> f64 {
        let p = &self.tracker.params;
        if !l.toward_play || l.gain_uu < p.min_gain {
            return 0.0;
        }
        let low = if l.boost < p.low_boost_below { p.low_boost_mult } else { 1.0 };
        l.gain * (1.0 + p.chain_bonus * f64::from(l.chain)).min(p.chain_cap) * low
    }
}

/// V2e: one physics tick of one car from the RocketGPU trace (reported flags, v3 wheel order masks).
#[derive(Clone, Copy, Debug, Default)]
pub struct TickSample {
    pub tick: u64,
    pub has_flipped: bool,
    pub flip_time: f64,
    /// >= 3 wheels in contact (world or ball), as `CarView::on_ground`.
    pub on_ground: bool,
    /// >= 3 wheels on a world surface with an upward normal (floor); walls / ceiling / ball excluded.
    pub on_floor: bool,
    pub hspeed: f64,
    pub forward_speed: f64,
    pub boost: f64,
    pub demoed: bool,
    /// >= 1 wheel on a world surface with an upward normal (floor pose, e.g. rocked onto 2 wheels).
    pub floor_pose: bool,
    /// V2h: wheels on a floor-type surface (0-4; 0 when the trace is unavailable).
    pub floor_wheels: u8,
    /// V2j: car z (uu) and up.z of this tick (rocketgpu-v2j-pose.patch; the decision-end state without a trace).
    pub pos_z: f64,
    pub up_z: f64,
    /// V2k (rocketgpu-v2k-roll.patch; the decision-end state without a trace): right.z, roll rate about the forward axis
    /// (rad/s), XY yaw slip of forward vs velocity (deg, 0 below 100 uu/s) and the game's `is_jumping`.
    pub right_z: f64,
    pub roll_rate: f64,
    pub yaw_slip_deg: f64,
    pub is_jumping: bool,
}

impl TickSample {
    /// Roll about the forward axis in degrees, 0 upright (the `dodge_split` convention: atan2(-right.z, up.z)).
    #[must_use]
    pub fn roll_deg(&self) -> f64 {
        (-self.right_z).atan2(self.up_z).to_degrees()
    }
}

/// XY angle (deg) between the car's forward and its velocity; 0 below 100 uu/s, like the trace.
fn yaw_slip_deg(c: &CarView) -> f64 {
    let (f, v) = (c.forward.truncate(), c.vel.truncate());
    if f.length() < 1e-4 || v.length() <= 100.0 {
        return 0.0;
    }
    (f.dot(v) / (f.length() * v.length())).clamp(-1.0, 1.0).acos().to_degrees()
}

/// One car's V2e chain result for a decision.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V2ePay {
    /// Lone wavedash landings (dodge -> floor landing), V2d pay formula x `v2e_wavedash_scale`.
    pub wavedash: f64,
    /// Chain links (floor-pose dodge starts within the link window of the last floor landing), net high-water pay.
    pub links: f64,
    /// A dodge started in this decision.
    pub dodged: bool,
    /// V2h: bonus for settled links that started from the two-wheel pose (see `v2h_landing_bonus`).
    pub landing: f64,
    /// V2h logging: dodge starts in this decision, and those within 0.60 s of the last floor landing (re-presses).
    pub dodge_n: u32,
    pub repress: u32,
    /// V2k: roll-tilt touchdown bonus and alternating-tilt link bonus (see `v2k_tilt_bonus` / `v2k_alt_bonus`).
    pub tilt: f64,
    pub alt: f64,
    /// V2k-b: the tilt bonus of chain-entry touchdowns (lone / entry wavedash); `tilt` holds the link touchdowns'. Logging
    /// counts of the entry touchdowns scored for tilt and those that qualified (also inside `landing_n` / `tilt_n`).
    pub entry_tilt: f64,
    pub entry_landing_n: u32,
    pub entry_tilt_n: u32,
    /// V2k logging: guarded touchdowns scored for tilt, those that qualified; settled dodge-only 2nd+ links and those that
    /// alternated; link dodges and the hop-interrupted ones.
    pub landing_n: u32,
    pub tilt_n: u32,
    pub alt_elig: u32,
    pub alt_n: u32,
    pub link_n: u32,
    pub hop_links: u32,
}

fn popcount(m: u8) -> usize {
    (m & 0xF).count_ones() as usize
}

/// Samples of car `c` for the decision ending at `end_tick` (oldest first). The trace can hold ticks of earlier
/// decisions only if fewer than 8 were recorded; keep the last 8.
#[must_use]
pub fn samples_from_trace(v2e: &crate::v2e::V2eStep, c: usize, end_tick: u64) -> Vec<TickSample> {
    let t = v2e.ticks(c);
    let n = t.len() as u64;
    t.iter()
        .enumerate()
        .map(|(k, s)| TickSample {
            tick: end_tick.saturating_sub(n - 1 - k as u64),
            has_flipped: s.reported_has_flipped != 0,
            flip_time: f64::from(s.flip_time),
            on_ground: popcount(s.wheel_contact) >= 3,
            on_floor: popcount(s.wheel_floor) >= 3,
            hspeed: f64::from(s.hspeed),
            forward_speed: f64::from(s.forward_speed),
            boost: f64::from(s.boost),
            demoed: s.demoed != 0,
            floor_pose: popcount(s.wheel_floor) >= 1,
            floor_wheels: popcount(s.wheel_floor) as u8,
            pos_z: f64::from(s.pos_z),
            up_z: f64::from(s.up_z),
            right_z: f64::from(s.right_z),
            roll_rate: f64::from(s.roll_rate),
            yaw_slip_deg: f64::from(s.yaw_slip_deg),
            is_jumping: s.is_jumping != 0,
        })
        .collect()
}

impl ChainDashTracker {
    /// V2e: tick-by-tick detection. `samples[c]` = the ticks of this decision for car `c`, oldest first, the last one
    /// being the decision's end state. Floor-only: a landing needs >= 3 wheels on the floor. Returns, per car, every
    /// landing inside the decision (0, 1 or more). Falls back to the once-per-step [`Self::step`] for a car without
    /// samples.
    pub fn step_ticks(&mut self, state: &StateView, samples: &[Vec<TickSample>]) -> Vec<Vec<Landing>> {
        if self.cars.len() != state.cars.len() {
            self.reset(state);
            return vec![Vec::new(); state.cars.len()];
        }
        let p = self.params.clone();
        let max_age = (p.max_dodge_to_land_s * TICKS_PER_SECOND) as u64;
        let window = (p.chain_window_s * TICKS_PER_SECOND) as u64;
        let mut out = Vec::with_capacity(state.cars.len());
        for (i, (c, d)) in state.cars.iter().zip(self.cars.iter_mut()).enumerate() {
            let empty = Vec::new();
            let smp = samples.get(i).unwrap_or(&empty);
            let lands = if smp.is_empty() {
                // No trace (V2e download off / unavailable): once-per-step detection on the end state.
                let one = vec![TickSample {
                    tick: state.tick_count,
                    has_flipped: c.has_flipped,
                    flip_time: c.flip_time,
                    on_ground: c.on_ground(),
                    on_floor: c.on_world_surface(),
                    hspeed: hspeed(c),
                    forward_speed: c.vel.dot(c.forward),
                    boost: c.boost,
                    demoed: c.is_demoed(),
                    floor_pose: c.on_world_surface(),
                    floor_wheels: 0,
                    pos_z: c.pos.z,
                    up_z: c.up.z,
                    right_z: c.right.z,
                    roll_rate: c.ang_vel.dot(c.forward),
                    yaw_slip_deg: yaw_slip_deg(c),
                    is_jumping: false,
                }];
                Self::car_ticks(d, c, state, &one, &p, max_age, window)
            } else {
                Self::car_ticks(d, c, state, smp, &p, max_age, window)
            };
            out.push(lands);
        }
        out
    }

    fn car_ticks(
        d: &mut CarDash,
        c: &CarView,
        state: &StateView,
        smp: &[TickSample],
        p: &ChainDashParams,
        max_age: u64,
        window: u64,
    ) -> Vec<Landing> {
        let mut lands = Vec::new();
        let guards = p.v2j_on();
        for s in smp {
            if s.demoed {
                *d = CarDash::default();
                continue;
            }
            let tick = s.tick;
            // V2g2 / V2j: the reward's per-tick dodge rule (has_flipped rise only) when it is on.
            let dodged = !d.prev_has_flipped
                && (s.has_flipped || (!p.v2g2_tick_flip_rise_only && s.flip_time + 1e-6 < d.prev_flip_time));
            if dodged {
                d.dodge = Some((tick, d.prev_hspeed));
                // V2j: a re-dodge sooner than the min link gap cannot extend a chain
                if !p.v2j_gap_ok(d.last_dodge, tick) {
                    d.last_land = None;
                }
                d.last_dodge = Some(tick);
                d.dodge_max_z = s.pos_z;
            } else {
                d.dodge_max_z = d.dodge_max_z.max(s.pos_z);
            }
            if let Some((t0, start)) = d.dodge {
                if tick.saturating_sub(t0) > max_age {
                    d.dodge = None;
                } else if !d.prev_on_ground && s.on_floor && guards && !p.v2j_touchdown_ok(s, d.dodge_max_z, s.hspeed - start) {
                    // V2j: popped / upside-down / no-gain touchdown: not a wavedash, ends the chain
                    d.dodge = None;
                    d.chain = 0;
                    d.last_land = None;
                } else if !d.prev_on_ground && s.on_floor {
                    let gain_uu = (s.hspeed - start).max(0.0);
                    let linked = matches!(d.last_land, Some(t) if tick.saturating_sub(t) <= window);
                    let monotone = s.hspeed + p.monotone_tol >= d.last_speed;
                    d.chain = if linked && monotone && gain_uu >= p.min_gain { d.chain + 1 } else { 0 };
                    d.last_land = if gain_uu >= p.min_gain { Some(tick) } else { None };
                    d.last_speed = s.hspeed;
                    d.dodge = None;
                    let to_ball = (state.ball.pos - c.pos).truncate().normalize_or_zero();
                    let toward_play = s.forward_speed > 0.0 || c.vel.truncate().dot(to_ball) > 0.0;
                    lands.push(Landing {
                        gain: (gain_uu / CAR_MAX_SPEED).min(1.0),
                        chain: d.chain,
                        toward_play,
                        gain_uu,
                        boost: s.boost,
                        land_speed: s.hspeed,
                    });
                }
            }
            d.prev_hspeed = s.hspeed;
            d.prev_on_ground = s.on_ground;
            d.prev_has_flipped = s.has_flipped;
            d.prev_flip_time = s.flip_time;
        }
        lands
    }
}

impl ChainDashTracker {
    /// V2e final design, per physics tick (trace) and per car:
    /// * dodge start: `has_flipped` rises, or `flip_time` drops while `has_flipped` was off (as [`Self::step`]).
    /// * floor landing: not on the floor last tick, >= 3 floor wheels now.
    /// * chain: starts at a dodge whose speed just before it is < `v2e_chain_start_max` (checked once). A later
    ///   floor-pose dodge start (>= 1 floor wheel) within `v2e_link_window_s` of the last floor landing is a link; full
    ///   pay if that gap is <= `v2e_link_full_s`, linear taper to 0 at the window. The chain ends when the window since
    ///   the last floor landing has passed without a link.
    /// * link pay = net high-water gain, settled at every floor landing after a link: max(0, chain hwm - chain start
    ///   speed) minus what was already credited, / max speed, x the link's taper x direction (1, or `v2e_away_scale` if
    ///   neither forward nor toward the ball) x `v2e_link_scale`. A backward entry's loss must be earned back first.
    /// * lone wavedash (a dodge's floor landing within `max_dodge_to_land_s`, dodge not a link) pays the V2d formula x
    ///   `v2e_wavedash_scale`.
    /// shortcut: "floor pose" = >= 1 floor wheel in the trace (no z in the ring); a 0-wheel low pose is missed.
    /// V2k-e rev 4 `chain_link_drill` spawn (call after [`Self::reset`]): car `i`, spawned in a Titan link `land` pose (on the
    /// floor, tilted), starts as an already-landed chain entry: chain active, start / high-water speed = its spawn v_xy, last floor
    /// touchdown = the spawn tick, so its next floor-pose dodge within the link window is link 1, paid under the gain rule (and the
    /// quick re-dodge clock runs from the spawn). Nothing is held: the spawned entry was not earned, so there is no deferred entry
    /// pay to release. Armed even at v_xy >= `v2e_chain_start_max` (the drill's point is the link; the gain rule still guards pay).
    pub fn arm_seed(&mut self, i: usize, state: &StateView) {
        let (Some(d), Some(c)) = (self.cars.get_mut(i), state.cars.get(i)) else { return };
        let hs = hspeed(c);
        d.chain_seq = d.chain_seq.wrapping_add(1);
        d.v2e = V2eChain {
            active: true,
            start_speed: hs,
            hwm: hs,
            last_floor_land: Some(state.tick_count),
            last_land_speed: Some(hs),
            seq: d.chain_seq,
            ..V2eChain::default()
        };
        d.seeded = true;
        // V2k-e rev 6: only the drill setter arms seeds (combined.rs), so an armed tracker = a drill episode
        self.drill = true;
    }

    pub fn step_v2e(&mut self, state: &StateView, samples: &[Vec<TickSample>]) -> Vec<V2ePay> {
        // V2k-d logging is per call (other callers never read it, so it must not accumulate)
        self.log = ChainLog { cars: u32::try_from(state.cars.len()).unwrap_or(u32::MAX), ..ChainLog::default() };
        if self.cars.len() != state.cars.len() {
            self.reset(state);
            return vec![V2ePay::default(); state.cars.len()];
        }
        let p = self.params.clone();
        // V2k-e rev 6: drill-only link pay multiplier (1 in normal play)
        let drill_mult = if self.drill { p.v2ke_drill_link_mult } else { 1.0 };
        let tps = TICKS_PER_SECOND;
        let max_age = (p.max_dodge_to_land_s * tps) as u64;
        let link_window = (p.v2e_link_window_s * tps) as u64;
        let link_full = (p.v2e_link_full_s * tps) as u64;
        let repress_window = (0.6 * tps) as u64;
        let guards = p.v2j_on();
        let mut out = Vec::with_capacity(state.cars.len());
        for (i, (c, d)) in state.cars.iter().zip(self.cars.iter_mut()).enumerate() {
            let mut pay = V2ePay::default();
            let empty = Vec::new();
            let smp = samples.get(i).unwrap_or(&empty);
            let one;
            let smp = if smp.is_empty() {
                one = vec![TickSample {
                    tick: state.tick_count,
                    has_flipped: c.has_flipped,
                    flip_time: c.flip_time,
                    on_ground: c.on_ground(),
                    on_floor: c.on_world_surface(),
                    hspeed: hspeed(c),
                    forward_speed: c.vel.dot(c.forward),
                    boost: c.boost,
                    demoed: c.is_demoed(),
                    floor_pose: c.on_world_surface(),
                    floor_wheels: 0,
                    pos_z: c.pos.z,
                    up_z: c.up.z,
                    right_z: c.right.z,
                    roll_rate: c.ang_vel.dot(c.forward),
                    yaw_slip_deg: yaw_slip_deg(c),
                    is_jumping: false,
                }];
                &one
            } else {
                smp
            };
            let to_ball = (state.ball.pos - c.pos).truncate().normalize_or_zero();
            let toward_ball = c.vel.truncate().dot(to_ball) > 0.0;
            // V2k-e hold tier: heading of the horizontal velocity vs car -> ball or car -> own goal (best of the two)
            let hold_cos = v2ke_hold_cos(c, state);
            // V2k-e rev 4 flip-cancel guard: this decision's queued pitch reverses the pending non-link dodge's pitch while it is
            // still waiting for its touchdown (the controls hold for every tick of the decision, the ones before the touchdown too)
            if p.v2ke_cancel_guard && d.dodge.is_some() && !d.dodge_is_link && v2ke_cancelled(d.dodge_pitch, c.pitch_choice) {
                d.dodge_cancelled = true;
            }
            if d.pending_link {
                d.link_max_z = d.link_max_z.max(c.pos.z);
            }
            for s in smp {
                if s.demoed {
                    if d.v2e.active {
                        self.log.end_chain(d.v2e.links);
                        self.log.end_chain_speed(&d.v2e, s.hspeed);
                    }
                    *d = CarDash::default();
                    continue;
                }
                let tick = s.tick;
                // V2k-b: an open tilt window takes this tick (touchdown +1 .. +window) and pays when it closes
                if let Some(w) = d.tilt_open.as_mut() {
                    w.add(s.roll_deg().abs(), s.roll_rate.abs(), p.v2k_tilt_max_deg);
                    w.left = w.left.saturating_sub(1);
                    if w.left == 0 {
                        let w = *w;
                        d.tilt_open = None;
                        v2kb_close_tilt(&p, &w, &mut pay, &mut d.v2e);
                    }
                }
                // V2k: a jump that starts after the last touchdown makes the next dodge a hop-dash (a rock dodge has no jump)
                if s.is_jumping && !d.prev_is_jumping {
                    d.hop_since_land = true;
                }
                let dodged = !d.prev_has_flipped
                    && (s.has_flipped || (!p.v2g2_tick_flip_rise_only && s.flip_time + 1e-6 < d.prev_flip_time));
                pay.dodged |= dodged;
                let landed = !d.prev_floor && s.on_floor;
                let two_wheel = s.floor_wheels == 2 || d.prev_floor_wheels == 2;
                let dir = if s.forward_speed > 0.0 || toward_ball { 1.0 } else { p.v2e_away_scale };
                // an earlier link is settled when its floor landing comes, or when the next dodge starts
                let settle_before = d.pending_link && (landed || dodged);
                let (pend_start, pend_idx, pend_two, pend_hop) = (d.v2e.link_start, d.v2e.link_idx, d.v2e.link_two, d.v2e.link_hop);
                let pend_ramp_k = d.v2e.ramp_k;
                // V2k-e rev 4: quick re-dodge multiplier of the pending dodge-only link (x1 when off / for hops)
                let quick = if pend_hop { 1.0 } else { p.v2ke_quick(d.v2e.link_gap) };
                let hop_mult = if pend_hop { p.v2k_hop_link_mult } else { 1.0 };
                // V2k-c: the settled link's net-gain base pay (tilt / alt multiply it); hops keep their V2k-b absolute pay
                // V2k-d: dodge-only links x the chain-length ramp of their index; hop links x hop mult of the unramped dodge base
                // V2k-d fix (Emmett): k counts dodge-only links since the last hop link, which resets the ramp
                let ramp = if pend_hop { 1.0 } else { p.v2kd_ramp(pend_ramp_k) };
                let base_mult = if pend_hop {
                    if p.v2kd_hop_of_dodge_base { p.v2k_hop_link_mult * p.v2kc_dodge_link_mult } else { p.v2k_hop_link_mult }
                } else {
                    p.v2kc_dodge_link_mult * p.v2ke_ramp_quick(ramp, quick)
                };
                // V2j: touchdown guards of the pending dodge (z max through this tick). A floor landing is clean only after
                // a live dodge that passes them; a dirty one opens no link window, pays nothing and ends the chain.
                let pend_max_z = d.dodge_max_z.max(s.pos_z);
                // V2k-e rev 4: a flip-cancelled non-link dodge never lands as a clean entry
                let cancelled = p.v2ke_cancel_guard && d.dodge_cancelled && !d.dodge_is_link;
                let clean = landed
                    && !cancelled
                    && (!guards
                        || d.dodge.is_some_and(|(t0, st)| {
                            tick.saturating_sub(t0) <= max_age
                                && p.v2j_touchdown_ok(s, pend_max_z, s.hspeed - st)
                                && (!d.dodge_is_link || p.v2kc_hold_ok(s.hspeed - st, s.hspeed, d.v2e.last_land_speed))
                        }));
                // V2k-e rev 4: a seeded drill car settling onto 3+ wheels before its first dodge is not a dirty touchdown
                let dirty = landed && !clean && !(d.seeded && d.dodge.is_none());
                let settle_ok = if landed {
                    clean
                } else {
                    !guards
                        || (p.v2j_touchdown_ok(s, pend_max_z, s.hspeed - pend_start)
                            && p.v2kc_hold_ok(s.hspeed - pend_start, s.hspeed, d.v2e.last_land_speed))
                };
                if clean {
                    d.v2e.last_floor_land = Some(tick);
                    d.v2e.last_land_speed = Some(s.hspeed);
                } else if dirty {
                    d.v2e.last_floor_land = None;
                    d.v2e.last_land_speed = None;
                }
                if dodged {
                    let v = &d.v2e;
                    let gap = v.last_floor_land.map(|l| tick.saturating_sub(l));
                    pay.dodge_n += 1;
                    pay.repress += u32::from(matches!(gap, Some(g) if g <= repress_window));
                    let is_link = v.active
                        && s.floor_pose
                        && matches!(gap, Some(g) if g <= link_window)
                        && p.v2j_gap_ok(d.last_dodge, tick);
                    d.dodge = Some((tick, d.prev_hspeed));
                    d.last_dodge = Some(tick);
                    d.dodge_pitch = c.pitch_choice;
                    d.dodge_cancelled = false;
                    d.seeded = false;
                    if is_link {
                        let g = gap.unwrap_or(0);
                        let taper = if g <= link_full {
                            1.0
                        } else {
                            (1.0 - (g - link_full) as f64 / link_window.saturating_sub(link_full).max(1) as f64).max(0.0)
                        };
                        let v = &mut d.v2e;
                        v.links += 1;
                        v.link_gap = g;
                        v.taper = taper;
                        v.dir = dir;
                        v.link_start = d.prev_hspeed;
                        v.link_idx = v.links;
                        v.link_two = two_wheel;
                        v.link_hop = d.hop_since_land;
                        // V2k-d fix (Emmett): a hop link resets the ramp; a dodge-only link advances it
                        v.ramp_k = if d.hop_since_land { 0 } else { v.ramp_k + 1 };
                        pay.link_n += 1;
                        pay.hop_links += u32::from(d.hop_since_land);
                        d.pending_link = true;
                        d.dodge_is_link = true;
                        d.link_max_z = c.pos.z;
                    } else {
                        d.pending_link = false;
                        d.dodge_is_link = false;
                        // a new (non-link) dodge ends the current chain
                        if v.active {
                            self.log.end_chain(v.links);
                            self.log.end_chain_speed(v, d.prev_hspeed);
                        }
                        pay.links -= v2f_clawback(&d.v2e, d.prev_hspeed, &p);
                        let (last, last_speed) = (d.v2e.last_floor_land, d.v2e.last_land_speed);
                        if d.prev_hspeed < p.v2e_chain_start_max {
                            d.chain_seq = d.chain_seq.wrapping_add(1);
                            d.v2e = V2eChain {
                                seq: d.chain_seq,
                                active: true,
                                start_speed: d.prev_hspeed,
                                hwm: d.prev_hspeed,
                                last_floor_land: last,
                                last_land_speed: last_speed,
                                ..V2eChain::default()
                            };
                        } else {
                            d.v2e.active = false;
                        }
                    }
                }
                d.dodge_max_z = if dodged { s.pos_z } else { pend_max_z };
                let v = &mut d.v2e;
                if v.active {
                    v.hwm = v.hwm.max(s.hspeed);
                }
                if settle_before && v.active && !settle_ok {
                    // V2j: the link's touchdown failed a guard: no pay, the chain ends
                    self.log.end_chain(v.links);
                    self.log.end_chain_speed(v, s.hspeed);
                    pay.links -= v2f_clawback(v, s.hspeed, &p);
                    v.active = false;
                    d.pending_link = false;
                } else if settle_before && v.active {
                    let net = (v.hwm - v.start_speed).max(0.0);
                    let inc = (net - v.credited).max(0.0);
                    v.credited += inc;
                    // V2k-e: a link is paid only on a real speed gain (a fast-clause link keeps the chain, pays nothing, and its
                    // credited gain is never paid later). Same dv as the acceleration logging below.
                    let gain_ok = p.v2ke_gain_ok(s.hspeed - pend_start);
                    // V2k-e hold tier (off at mult 0): a fast dodge-only link that held speed toward the ball or own net pays a fraction
                    let hold = !gain_ok && !pend_hop && p.v2ke_hold_ok(pend_start, s.hspeed - pend_start, hold_cos);
                    let link_mult = if gain_ok { 1.0 } else if hold { p.v2ke_hold_link_mult } else { 0.0 };
                    if link_mult <= 0.0 && !pend_hop {
                        // an unpaid dodge-only link does not count toward the ramp: undo its k step. If the next dodge already
                        // registered a dodge-only link this tick (k + 1), that link takes this one's k; a hop (0) or a new chain
                        // (0) stays 0.
                        v.ramp_k = v.ramp_k.saturating_sub(1);
                    }
                    let base = if link_mult > 0.0 {
                        (inc / CAR_MAX_SPEED).min(1.0) * v.taper * v.dir * p.v2e_link_scale * base_mult * link_mult * drill_mult
                    } else {
                        0.0
                    };
                    pay.links += base;
                    // V2k-e rev 4: the chain's first paid link releases its held entry pay (wavedash + entry tilt) on this step
                    if link_mult > 0.0 && v.entry_held {
                        self.log.entry_held_released += v.held_wd.abs() + v.held_tilt.abs();
                        pay.wavedash += v.held_wd;
                        pay.entry_tilt += v.held_tilt;
                        v.entry_held = false;
                        v.held_wd = 0.0;
                        v.held_tilt = 0.0;
                        self.log.entry_released_n += 1;
                    }
                    // V2k-d logging: settled links by index k, and the ramp of the settled (V2k-e: paid) dodge-only ones
                    if pend_idx >= 1 {
                        self.log.link_k[(pend_idx as usize).min(5) - 1] += 1;
                        if !pend_hop && link_mult > 0.0 {
                            self.log.ramp_sum += ramp;
                            self.log.ramp_n += 1;
                            self.log.quick_sum += quick;
                            self.log.quick_n += 1;
                        }
                        // Acceleration logging only (no pay change): signed dv_xy across the link, split dodge / hop
                        let dv = s.hspeed - pend_start;
                        let lg = &mut self.log;
                        if pend_hop {
                            lg.dv_hop_sum += dv;
                            lg.dv_hop_n += 1;
                        } else {
                            lg.dv_dodge_sum += dv;
                            lg.dv_dodge_n += 1;
                        }
                        let gained = p.v2j_min_gain <= 0.0 || dv >= p.v2j_min_gain;
                        lg.gain_n += u32::from(gained);
                        lg.fast_only_n += u32::from(!gained && p.v2j_escape_speed > 0.0 && s.hspeed >= p.v2j_escape_speed);
                        lg.hold_n += u32::from(hold && link_mult > 0.0);
                    }
                    if landed {
                        // V2k: Titan roll-tilt touchdown (x this link's pay) and alternating tilt (dodge-only 2nd+ links)
                        v2kb_open_tilt(&p, &mut d.tilt_open, &d.tilt_hist, d.tilt_hist_n, s, base, false, &mut pay, v);
                        let roll = s.roll_deg();
                        if !pend_hop && v.last_roll.is_some() {
                            pay.alt_elig += 1;
                            if p.v2k_alternates(v.last_roll, roll) {
                                pay.alt += p.v2k_alt_bonus * base;
                                pay.alt_n += 1;
                            }
                        }
                        v.last_roll = Some(roll);
                    }
                    // V2f flat bonus for a 2nd+ link (guards: started below max speed, gained >= min gain; capped)
                    let v2f_bonus = p.v2f_link_bonus * hop_mult;
                    if p.v2f_link_bonus > 0.0
                        && link_mult > 0.0
                        && pend_idx >= 2
                        && pend_idx <= v.links
                        && pend_start < p.v2f_link_max_speed
                        && s.hspeed - pend_start >= p.v2f_link_min_gain
                        && (p.v2g2_bonus_max_z <= 0.0 || ((landed || s.floor_pose) && d.link_max_z <= p.v2g2_bonus_max_z))
                    {
                        let b = (v2f_bonus * link_mult).min((p.v2f_link_bonus_cap - v.bonus_paid).max(0.0));
                        v.bonus_paid += b;
                        pay.links += b;
                    }
                    // V2h: two-wheel-pose link that settled with the real-link guards
                    if p.v2h_landing_bonus > 0.0
                        && link_mult > 0.0
                        && pend_two
                        && pend_idx >= 1
                        && pend_idx <= v.links
                        && pend_start < p.v2f_link_max_speed
                        && s.hspeed - pend_start >= p.v2f_link_min_gain
                        && (p.v2g2_bonus_max_z <= 0.0 || ((landed || s.floor_pose) && d.link_max_z <= p.v2g2_bonus_max_z))
                    {
                        let b = (p.v2h_landing_bonus * link_mult).min((p.v2h_landing_cap - v.landing_paid).max(0.0));
                        v.landing_paid += b;
                        pay.landing += b;
                    }
                    if landed {
                        d.pending_link = false;
                    }
                }
                if dirty && v.active {
                    self.log.end_chain(v.links);
                    self.log.end_chain_speed(v, s.hspeed);
                    pay.links -= v2f_clawback(v, s.hspeed, &p);
                    v.active = false;
                    d.pending_link = false;
                }
                // lone wavedash: the pending dodge lands on the floor within max_dodge_to_land_s and was not a link
                if landed {
                    if let Some((t0, start)) = d.dodge {
                        if clean && tick > t0 && tick.saturating_sub(t0) <= max_age && !d.dodge_is_link {
                            let gain_uu = (s.hspeed - start).max(0.0);
                            let low = if s.boost < p.low_boost_below { p.low_boost_mult } else { 1.0 };
                            let w = (gain_uu / CAR_MAX_SPEED).min(1.0) * low * dir * p.v2e_wavedash_scale;
                            self.log.chain_start_n += u32::from(v.active);
                            if p.v2ke_defer_entry_pay {
                                // V2k-e rev 4: held on the chain this entry dodge opened, paid by its first paid link (none: dropped);
                                // rev 5: the now-part is paid at this touchdown, only the rest is held (frac 0: rev 4 exactly)
                                if v.active {
                                    let now = p.v2ke_entry_pay_now_frac * w;
                                    pay.wavedash += now;
                                    v.entry_held = true;
                                    v.held_wd += w - now;
                                } else {
                                    self.log.entry_dropped_n += 1;
                                }
                            } else {
                                pay.wavedash += w;
                            }
                            // V2k: roll-tilt touchdown of a lone / chain-entry wavedash, x its pay (V2k-b: entry bonus)
                            v2kb_open_tilt(&p, &mut d.tilt_open, &d.tilt_hist, d.tilt_hist_n, s, w, true, &mut pay, v);
                            v.last_roll = Some(s.roll_deg());
                        }
                        d.dodge = None;
                    }
                }
                // chain timeout: the window since the last floor landing passed without a new link
                if v.active && !dodged && !d.pending_link {
                    if let Some(l) = v.last_floor_land {
                        if tick.saturating_sub(l) > link_window {
                            self.log.end_chain(v.links);
                            self.log.end_chain_speed(v, s.hspeed);
                            pay.links -= v2f_clawback(v, s.hspeed, &p);
                            v.active = false;
                        }
                    }
                }
                d.prev_hspeed = s.hspeed;
                d.prev_floor = s.on_floor;
                d.prev_floor_wheels = s.floor_wheels;
                d.prev_has_flipped = s.has_flipped;
                d.prev_flip_time = s.flip_time;
                d.prev_is_jumping = s.is_jumping;
                if landed {
                    d.hop_since_land = false;
                }
                d.tilt_hist = [d.tilt_hist[1], (s.roll_deg().abs(), s.roll_rate.abs())];
                d.tilt_hist_n = (d.tilt_hist_n + 1).min(2);
            }
            out.push(pay);
        }
        out
    }
}

impl StepReward for ChainDash {
    fn reset(&mut self, initial: &StateView) {
        self.tracker.reset(initial);
        self.v2e = None;
    }

    fn set_v2e(&mut self, v2e: Option<&crate::v2e::V2eStep>) {
        self.v2e = v2e.cloned();
    }

    fn arm_chain_seed(&mut self, cars: &[usize], initial: &StateView) {
        for &i in cars {
            self.tracker.arm_seed(i, initial);
        }
    }

    fn set_drill_free(&mut self, on: bool) {
        self.drill_free = on;
    }

    fn extra_metrics(&self) -> Vec<(&'static str, f64, bool)> {
        let l = &self.log;
        let kn: u32 = l.link_k.iter().sum();
        // pay: (key, summed |scaled pay| of the step, always); the rates only count on steps with a dodge
        vec![
            ("pay entry", l.entry, true),
            ("pay link", l.link, true),
            ("pay landing", l.landing, true),
            ("re-press within 0.60s share", f64::from(l.repress) / f64::from(l.dodge_n.max(1)), l.dodge_n > 0),
            ("press roll rate", f64::from(l.roll_cars) / f64::from(l.press_cars.max(1)), l.press_cars > 0),
            ("pay tilt", l.tilt, true),
            ("pay entry tilt", l.entry_tilt, true),
            ("pay alt", l.alt, true),
            ("tilted landing share", f64::from(l.tilt_n) / f64::from(l.landing_n.max(1)), l.landing_n > 0),
            ("tilted entry share", f64::from(l.entry_tilt_n) / f64::from(l.entry_landing_n.max(1)), l.entry_landing_n > 0),
            ("alternating tilt link share", f64::from(l.alt_n) / f64::from(l.alt_elig.max(1)), l.alt_elig > 0),
            ("hop link share", f64::from(l.hop_links) / f64::from(l.link_n.max(1)), l.link_n > 0),
            // V2k-d logging (chains that ended in the step; links counted at the chain's end, failed links included)
            ("links per chain", f64::from(l.chain_links_ended) / f64::from(l.chains_ended.max(1)), l.chains_ended > 0),
            ("link k share 1", f64::from(l.link_k[0]) / f64::from(kn), kn > 0),
            ("link k share 2", f64::from(l.link_k[1]) / f64::from(kn), kn > 0),
            ("link k share 3", f64::from(l.link_k[2]) / f64::from(kn), kn > 0),
            ("link k share 4", f64::from(l.link_k[3]) / f64::from(kn), kn > 0),
            ("link k share 5+", f64::from(l.link_k[4]) / f64::from(kn), kn > 0),
            ("mean link ramp mult", l.ramp_sum / f64::from(l.ramp_n.max(1)), l.ramp_n > 0),
            // Acceleration logging (per step with such a link / chain; combined.rs averages over those steps)
            ("link dv_xy mean", (l.dv_dodge_sum + l.dv_hop_sum) / f64::from((l.dv_dodge_n + l.dv_hop_n).max(1)), l.dv_dodge_n + l.dv_hop_n > 0),
            ("link dv_xy mean dodge", l.dv_dodge_sum / f64::from(l.dv_dodge_n.max(1)), l.dv_dodge_n > 0),
            ("link dv_xy mean hop", l.dv_hop_sum / f64::from(l.dv_hop_n.max(1)), l.dv_hop_n > 0),
            ("chain entry speed", l.chain_entry_sum / f64::from(l.chain_speed_n.max(1)), l.chain_speed_n > 0),
            ("chain exit speed", l.chain_exit_sum / f64::from(l.chain_speed_n.max(1)), l.chain_speed_n > 0),
            ("link speed-gain frac", f64::from(l.gain_n) / f64::from((l.dv_dodge_n + l.dv_hop_n).max(1)), l.dv_dodge_n + l.dv_hop_n > 0),
            ("link fast-clause-only frac", f64::from(l.fast_only_n) / f64::from((l.dv_dodge_n + l.dv_hop_n).max(1)), l.dv_dodge_n + l.dv_hop_n > 0),
            ("link hold-paid frac", f64::from(l.hold_n) / f64::from((l.dv_dodge_n + l.dv_hop_n).max(1)), l.dv_dodge_n + l.dv_hop_n > 0),
            // V2k-e rev 4
            ("link quick mult mean", l.quick_sum / f64::from(l.quick_n.max(1)), l.quick_n > 0),
            // V2k-e rev 5: the HELD part only (|pay| dropped / (dropped + released)); the now-part and no-chain wavedashes are not in it
            (
                "entry pay deferred-dropped frac",
                l.entry_held_dropped / (l.entry_held_dropped + l.entry_held_released).max(f64::MIN_POSITIVE),
                l.entry_held_dropped + l.entry_held_released > 0.0,
            ),
            // V2k-e rev 5 guardrail: chain starts per car per game minute (every step with cars counts, so the mean is a rate)
            // shortcut: includes chain_link_drill / chain_seed steps; split by setter if the guardrail reads ambiguous.
            (
                "chain starts per car-min",
                f64::from(l.chain_start_n) / f64::from(l.cars.max(1)) * crate::consts::STEPS_PER_SECOND * 60.0,
                l.cars > 0,
            ),
        ]
    }

    fn get_rewards(&mut self, state: &StateView) -> Vec<f64> {
        if crate::v2e::v2e_chain() {
            let samples: Vec<Vec<TickSample>> = match &self.v2e {
                Some(v) if v.cars.len() == state.cars.len() => {
                    (0..state.cars.len()).map(|c| samples_from_trace(v, c, state.tick_count)).collect()
                }
                _ => Vec::new(),
            };
            let p = self.tracker.params.clone();
            // V2k-e: the share limiter's scale multiplies every chain_dash pay and the no-dodge cost (1 when off / at or below the cap)
            // V2k-e rev 7: neither the limiter nor the V2e regulator scales a chain_link_drill step (both measure normal games only)
            // V2k-e rev 8: any drill-slice episode (link drill: tracker armed; demo drills: set_drill_free)
            let drill = self.tracker.drill || self.drill_free;
            let lim = if p.v2ke_share_cap > 0.0 && !drill { share_limiter_scale(crate::team::global_step()) } else { 1.0 };
            let (reg, lim) = drill_free_scales(drill, v2e_reg_mult(), lim);
            let scale = p.v2e_pay_scale * reg * lim;
            // V2k-d: the tracker logs chain ends / link indices into its own ChainLog during the step
            let pays = self.tracker.step_v2e(state, &samples);
            self.log = self.tracker.log;
            for (x, c) in pays.iter().zip(&state.cars) {
                let l = &mut self.log;
                l.entry += (x.wavedash * scale).abs();
                l.link += (x.links * scale).abs();
                l.landing += (x.landing * scale).abs();
                l.tilt += (x.tilt * scale).abs();
                l.entry_tilt += (x.entry_tilt * scale).abs();
                l.entry_landing_n += x.entry_landing_n;
                l.entry_tilt_n += x.entry_tilt_n;
                l.alt += (x.alt * scale).abs();
                l.landing_n += x.landing_n;
                l.tilt_n += x.tilt_n;
                l.alt_elig += x.alt_elig;
                l.alt_n += x.alt_n;
                l.link_n += x.link_n;
                l.hop_links += x.hop_links;
                l.dodge_n += x.dodge_n;
                l.repress += x.repress;
                if x.dodged {
                    l.press_cars += 1;
                    l.roll_cars += u32::from(c.roll_choice);
                }
            }
            return pays
                .iter()
                .zip(&state.cars)
                .enumerate()
                .map(|(i, (x, c))| {
                    // small boost_waste-style cost: a jump+direction choice that produced no dodge in this step
                    let dodged = x.dodged;
                    // V2f2: only an armed press that also failed raw (no jump / dodge / link edge reached the physics).
                    let armed = !p.v2f_no_dodge_armed_only || self.v2e.as_ref().is_some_and(|v| v.armed_press_failed(i));
                    let cost = if c.jump_dir_choice && !dodged && armed { p.v2e_no_dodge_cost } else { 0.0 };
                    (x.wavedash + x.links + x.landing + x.tilt + x.entry_tilt + x.alt) * scale - cost * lim
                })
                .collect();
        }
        self.tracker.step(state).iter().map(|l| l.as_ref().map_or(0.0, |l| self.pay(l))).collect()
    }
}

#[cfg(test)]
mod tests {
    use glam::DVec3;

    use super::*;
    use crate::state::BallView;

    fn car(z: f64, speed: f64, ground: bool, flipped: bool, flip_time: f64) -> CarView {
        CarView {
            pos: DVec3::new(0.0, 0.0, z),
            vel: DVec3::new(0.0, speed, 0.0),
            forward: DVec3::Y,
            right: DVec3::X,
            up: DVec3::Z,
            wheels_with_contact: [ground; 4],
            has_flipped: flipped,
            flip_time,
            ..CarView::default()
        }
    }

    fn st(tick: u64, c: CarView) -> StateView {
        StateView {
            tick_count: tick,
            ball: BallView { pos: DVec3::new(0.0, 3000.0, 93.0), ..BallView::default() },
            cars: vec![c],
        }
    }

    /// One dash from `tick`: hop (airborne, 1000 uu/s), dodge, land at `land_speed`.
    fn dash(r: &mut ChainDash, tick: u64, land_speed: f64) -> f64 {
        r.get_rewards(&st(tick, car(40.0, 1000.0, false, false, 1.0)));
        r.get_rewards(&st(tick + 8, car(30.0, 1300.0, false, true, 0.02)));
        r.get_rewards(&st(tick + 16, car(17.0, land_speed, true, false, 0.1)))[0]
    }

    #[test]
    fn replay_proxy_counts_floor_dashes_and_links_only() {
        let mut p = ReplayProxyDash::default();
        p.reset(&st(0, car(17.0, 1000.0, true, false, 1.0)));
        let mut run = |tick: u64, c: CarView| p.step(&st(tick, c))[0];
        // Dash 1: hop, dodge, floor landing 16 ticks later -> dash, not a link.
        run(100, car(40.0, 1000.0, false, false, 1.0));
        assert_eq!(run(108, car(30.0, 1300.0, false, true, 0.02)), ProxyEvent::default());
        assert_eq!(run(116, car(17.0, 1400.0, true, false, 0.1)), ProxyEvent { dash: true, link: false });
        // Dash 2 dodges 24 ticks (0.2 s) after that landing -> link; lands -> dash.
        run(132, car(40.0, 1400.0, false, false, 1.0));
        assert_eq!(run(140, car(30.0, 1500.0, false, true, 0.02)), ProxyEvent { dash: false, link: true });
        assert!(run(148, car(17.0, 1500.0, true, false, 0.1)).dash);
        // A dodge that lands after 0.4 s is a flip, not a dash.
        run(400, car(40.0, 1000.0, false, false, 1.0));
        run(408, car(80.0, 1000.0, false, true, 0.02));
        assert_eq!(run(456, car(17.0, 1000.0, true, false, 0.4)), ProxyEvent::default());
        // A short dodge that lands on a wall (z 500, up sideways) is not a floor dash.
        let mut wall = car(500.0, 1000.0, true, false, 0.1);
        wall.up = DVec3::X;
        run(600, car(500.0, 1000.0, false, false, 1.0));
        run(608, car(500.0, 1000.0, false, true, 0.02));
        assert_eq!(run(616, wall), ProxyEvent::default());
    }

    #[test]
    fn landing_with_gain_pays_without_gain_does_not_and_chains_multiply() {
        // V2d formula; with INDOCOCO_V2E_CHAIN=1 the term is the V2e net-chain / clearing path (own tests).
        if crate::v2e::v2e_chain() {
            return;
        }
        let mut r = ChainDash::new(ChainDashParams::default());
        r.reset(&st(0, car(17.0, 1000.0, true, false, 1.0)));
        let first = dash(&mut r, 100, 1460.0);
        assert!((first - 460.0 / CAR_MAX_SPEED).abs() < 1e-9, "first {first}");
        // Next dash 32 ticks later (< 0.5 s): chain 1 -> x1.5.
        let second = dash(&mut r, 124, 1460.0);
        assert!((second - 1.5 * 460.0 / CAR_MAX_SPEED).abs() < 1e-9, "second {second}");
        // No speed gain pays 0 (chain still counts).
        assert_eq!(dash(&mut r, 148, 900.0), 0.0);
        // Long gap resets the chain to x1.
        let late = dash(&mut r, 1000, 1460.0);
        assert!((late - 460.0 / CAR_MAX_SPEED).abs() < 1e-9, "late {late}");
        // A plain landing with no dodge pays nothing.
        r.get_rewards(&st(2000, car(200.0, 1000.0, false, false, 2.0)));
        assert_eq!(r.get_rewards(&st(2008, car(17.0, 1500.0, true, false, 2.1)))[0], 0.0);
        // Dodge + landing inside one step (flip_time drop only) still pays.
        r.get_rewards(&st(3000, car(40.0, 1000.0, false, false, 3.0)));
        let same = r.get_rewards(&st(3008, car(17.0, 1460.0, true, false, 0.03)))[0];
        assert!((same - 460.0 / CAR_MAX_SPEED).abs() < 1e-9, "same-step {same}");
        // Backward dash away from the ball pays 0.
        let mut b = ChainDash::new(ChainDashParams::default());
        b.reset(&st(0, car(17.0, 0.0, true, false, 1.0)));
        b.get_rewards(&st(8, car(40.0, 0.0, false, false, 1.0)));
        b.get_rewards(&st(16, car(30.0, -300.0, false, true, 0.02)));
        assert_eq!(b.get_rewards(&st(24, car(17.0, -500.0, true, false, 0.1)))[0], 0.0);
    }

    /// V2c: the metric detector (default tracker) drops a landing 0.3 s after the dodge; the reward default keeps it.
    #[test]
    fn metric_detector_window_is_quarter_second() {
        let run = |mut t: ChainDashTracker| {
            t.reset(&st(0, car(40.0, 1000.0, false, false, 1.0)));
            t.step(&st(8, car(40.0, 1000.0, false, true, 0.02)));
            t.step(&st(24, car(30.0, 1300.0, false, true, 0.2)));
            t.step(&st(44, car(17.0, 1400.0, true, false, 0.3)))[0].is_some() // 36 ticks = 0.3 s after the dodge
        };
        assert!(!run(ChainDashTracker::default()));
        assert!(run(ChainDashTracker::new(ChainDashParams::default())));
    }

    /// `flip_time` also wraps to ~0 when the 0.65 s flip torque ends (has_flipped stays on). A flip that lands 0.65-0.9 s
    /// after its dodge is not a wavedash and its wrap is not a dodge (found by `chain_truth`: 3% of ts8 landings in
    /// scripted dashes, and a fake chain link when it lands within 0.5 s of a real landing).
    #[test]
    fn flip_torque_wrap_is_not_a_dodge() {
        let run = || {
            let mut t = ChainDashTracker::default();
            t.reset(&st(0, car(300.0, 1000.0, false, true, 0.60)));
            t.step(&st(8, car(310.0, 1000.0, false, true, 0.66)));
            // wrap: flip_time 0.66 -> 0.01 with has_flipped still true; then the car lands within 0.25 s.
            let wrap = t.step(&st(16, car(300.0, 1000.0, false, true, 0.01)));
            assert!(wrap[0].is_none());
            let land = t.step(&st(24, car(17.0, 1400.0, true, false, 0.07)));
            land[0].is_some()
        };
        assert!(!run());
        // a real dodge whose landing shares its step with the dodge (flip_time drop, has_flipped off) still counts.
        let mut t = ChainDashTracker::default();
        t.reset(&st(0, car(40.0, 1000.0, false, false, 1.0)));
        assert!(t.step(&st(8, car(17.0, 1460.0, true, false, 0.03)))[0].is_some());
    }

    /// V2d: min_gain, monotone_tol and the low-boost multiplier (defaults leave the V2c behaviour; see the tests above).
    #[test]
    fn v2d_gates_and_low_boost_bonus() {
        // V2d formula; with INDOCOCO_V2E_CHAIN=1 the term is the V2e net-chain / clearing path (own tests).
        if crate::v2e::v2e_chain() {
            return;
        }
        let params = ChainDashParams { min_gain: 100.0, monotone_tol: 50.0, low_boost_below: 15.0, low_boost_mult: 2.0, chain_bonus: 1.0, chain_cap: 4.0, ..ChainDashParams::default() };
        let mut r = ChainDash::new(params);
        r.reset(&st(0, car(17.0, 1000.0, true, false, 1.0)));
        // boost 0 (CarView default): first dash +460 pays gain x 2 (low boost).
        let first = dash(&mut r, 100, 1460.0);
        assert!((first - 2.0 * 460.0 / CAR_MAX_SPEED).abs() < 1e-9, "first {first}");
        // chain link 1, faster landing: x(1 + 1.0) x 2.
        let second = dash(&mut r, 124, 1900.0);
        assert!((second - 2.0 * 2.0 * 900.0 / CAR_MAX_SPEED).abs() < 1e-9, "second {second}");
        // a link landing > tol slower than the last (brake and redash) restarts the chain: x1.
        let slow = dash(&mut r, 148, 1700.0);
        assert!((slow - 2.0 * 700.0 / CAR_MAX_SPEED).abs() < 1e-9, "slow {slow}");
    }

    #[test]
    fn v2d_min_gain_pays_zero_and_ends_chain() {
        // V2d formula; with INDOCOCO_V2E_CHAIN=1 the term is the V2e net-chain / clearing path (own tests).
        if crate::v2e::v2e_chain() {
            return;
        }
        let mut r = ChainDash::new(ChainDashParams { min_gain: 100.0, ..ChainDashParams::default() });
        r.reset(&st(0, car(17.0, 1000.0, true, false, 1.0)));
        assert!(dash(&mut r, 100, 1460.0) > 0.0);
        // +50 uu/s is below min_gain: pays 0 ...
        assert_eq!(dash(&mut r, 124, 1050.0), 0.0);
        // ... and the next dash (inside the window) starts a fresh chain at x1, not x1.5.
        let next = dash(&mut r, 140, 1460.0);
        assert!((next - 460.0 / CAR_MAX_SPEED).abs() < 1e-9, "next {next}");
    }

    fn ts(tick: u64, air: bool, flipped: bool, flip_time: f64, speed: f64, floor: bool) -> TickSample {
        TickSample {
            tick,
            has_flipped: flipped,
            flip_time,
            on_ground: !air,
            on_floor: floor,
            hspeed: speed,
            forward_speed: speed,
            boost: 0.0,
            demoed: false,
            floor_pose: floor,
            floor_wheels: if floor { 4 } else { 0 },
            pos_z: 17.0,
            up_z: 1.0,
            right_z: 0.0,
            roll_rate: 0.0,
            yaw_slip_deg: 0.0,
            is_jumping: false,
        }
    }

    /// V2e: a dodge and its landing that both fall between two ts8 samples (ticks 3 and 5 of one 8-tick decision) are
    /// found by the per-tick trace; a wall / ceiling landing (contact but no floor wheels) is not a dash.
    #[test]
    fn v2e_tick_trace_finds_intra_step_link_floor_only() {
        let c = car(40.0, 1000.0, false, false, 1.0);
        let state = st(108, c);
        let mut t = ChainDashTracker::new(ChainDashParams { min_gain: 100.0, ..ChainDashParams::default() });
        t.reset(&st(100, car(17.0, 1000.0, true, false, 1.0)));
        // ticks 101..108: airborne from 101, dodge at 103, floor landing at 105.
        let air = |k: u64, flipped: bool, ft: f64, sp: f64| ts(k, true, flipped, ft, sp, false);
        let contact = |k: u64, ft: f64, sp: f64, floor: bool| TickSample { on_ground: true, ..ts(k, false, false, ft, sp, floor) };
        // ticks 101..108: airborne, dodge at 103, contact at 105; `floor` = that contact is the floor.
        let dodge_land = |floor: bool| {
            vec![
                air(101, false, 1.0, 1000.0),
                air(102, false, 1.0, 1000.0),
                air(103, true, 0.0, 1100.0),
                air(104, true, 0.02, 1300.0),
                contact(105, 0.04, 1460.0, floor),
                contact(106, 0.06, 1450.0, floor),
                contact(107, 0.08, 1440.0, floor),
                contact(108, 0.10, 1430.0, floor),
            ]
        };
        let floor = t.step_ticks(&state, &[dodge_land(true)]);
        assert_eq!(floor[0].len(), 1, "intra-step dodge+landing: {floor:?}");
        assert!((floor[0][0].gain_uu - 460.0).abs() < 1e-9);
        // Same ticks, landing on a wall (wheels in contact, none on the floor): no dash.
        let mut w = ChainDashTracker::new(ChainDashParams { min_gain: 100.0, ..ChainDashParams::default() });
        w.reset(&st(100, car(17.0, 1000.0, true, false, 1.0)));
        let wall = w.step_ticks(&state, &[dodge_land(false)]);
        assert!(wall[0].is_empty(), "wall landing counted: {wall:?}");
    }

    /// V2e regulator (cap only): share above the 3% hard stop cuts x0.9 per step; below it relaxes back to 1, never above.
    #[test]
    fn v2e_regulator_hard_stop_and_target() {
        use std::sync::atomic::Ordering::Relaxed;
        V2E_REG_MULT.store(0, Relaxed);
        V2E_REG_EMA.store(0, Relaxed);
        for _ in 0..5 {
            v2e_regulate(0.06, 0.015, 0.03);
        }
        let cut = v2e_reg_mult();
        assert!(cut < 0.8, "hard stop did not cut: {cut}");
        V2E_REG_MULT.store(0, Relaxed);
        V2E_REG_EMA.store(0, Relaxed);
        for _ in 0..50 {
            v2e_regulate(0.005, 0.015, 0.03);
        }
        let up = v2e_reg_mult();
        assert!((up - 1.0).abs() < 1e-9, "below the cap the multiplier stays 1: {up}");
        V2E_REG_MULT.store(0, Relaxed);
        V2E_REG_EMA.store(0, Relaxed);
    }

    /// V2e net chain pay: a backward entry (1000 -> 600 uu/s) earns nothing; the first link that only gets back to the
    /// entry speed (950) pays 0; the link that pushes the chain above it (1300) pays the net gain 300 / max speed x
    /// `v2e_link_scale`.
    #[test]
    fn v2e_net_chain_backward_entry_must_earn_back() {
        let ground = |k: u64, sp: f64| TickSample { on_ground: true, ..ts(k, false, false, 1.0, sp, true) };
        let dodge = |k: u64, sp: f64| TickSample { on_ground: true, floor_pose: true, ..ts(k, true, true, 0.0, sp, true) };
        let air = |k: u64, sp: f64| TickSample { has_flipped: true, flip_time: 0.02, ..ts(k, true, true, 0.02, sp, false) };
        let mut t = ChainDashTracker::new(ChainDashParams::default());
        t.reset(&st(0, car(17.0, 1000.0, true, false, 1.0)));
        let p = ChainDashParams::default();
        let run = |t: &mut ChainDashTracker, ticks: Vec<TickSample>| -> f64 {
            let last = ticks.last().unwrap().tick;
            t.step_v2e(&st(last, car(17.0, 0.0, true, false, 1.0)), &[ticks]).iter().map(|x| x.links).sum()
        };
        // entry dodge at 1 from 1000, lands at 3 at 600
        let entry = run(&mut t, vec![ground(1, 1000.0), dodge(2, 950.0), air(3, 800.0), ground(4, 600.0)]);
        assert_eq!(entry, 0.0, "entry pay");
        // link at 6 (2 ticks after landing), lands at 8 at 950: below the entry speed
        let l1 = run(&mut t, vec![ground(5, 600.0), dodge(6, 600.0), air(7, 800.0), ground(8, 950.0)]);
        assert_eq!(l1, 0.0, "link below entry speed paid {l1}");
        // link at 10, lands at 12 at 1300: net 300 above the entry speed
        let l2 = run(&mut t, vec![ground(9, 950.0), dodge(10, 950.0), air(11, 1200.0), ground(12, 1300.0)]);
        let want = (300.0 / CAR_MAX_SPEED) * p.v2e_link_scale;
        assert!((l2 - want).abs() < 1e-9, "net link pay {l2} want {want}");
    }

    /// V2f2 (Chiefs / Emmett): a link is paid only if the dodge STARTS in floor pose (`floor_pose`: >= 1 floor wheel at
    /// the dodge tick) within `v2e_link_window_s` of a floor landing; nothing here reads the trigger's armed flag. The
    /// smoke trace's t=2648 case: entry dash lands, the car jumps (0 wheels, flip left) and air-dodges 22 ticks
    /// later with a raw press -> no link pay (the chain ends; the later landing is a lone wavedash). The same dodge
    /// started from the floor pose pays the net link gain.
    #[test]
    fn v2f2_air_dodge_after_a_jump_inside_the_window_is_not_a_link() {
        let ground = |k: u64, sp: f64| TickSample { on_ground: true, ..ts(k, false, false, 1.0, sp, true) };
        let dodge = |k: u64, sp: f64| TickSample { on_ground: true, floor_pose: true, ..ts(k, true, true, 0.0, sp, true) };
        let air = |k: u64, sp: f64| TickSample { has_flipped: true, flip_time: 0.02, ..ts(k, true, true, 0.02, sp, false) };
        let flying = |k: u64, sp: f64| ts(k, true, false, 1.0, sp, false); // jumped, 0 wheels, flip left
        let air_dodge = |k: u64, sp: f64| TickSample { has_flipped: true, flip_time: 0.0, ..ts(k, true, true, 0.0, sp, false) };
        let run = |t: &mut ChainDashTracker, ticks: Vec<TickSample>| -> V2ePay {
            let last = ticks.last().unwrap().tick;
            let mut sum = V2ePay::default();
            for x in t.step_v2e(&st(last, car(17.0, 0.0, true, false, 1.0)), &[ticks]) {
                sum.links += x.links;
                sum.wavedash += x.wavedash;
            }
            sum
        };
        let play = |floor_start: bool| -> V2ePay {
            let mut t = ChainDashTracker::new(ChainDashParams::default());
            t.reset(&st(0, car(17.0, 600.0, true, false, 1.0)));
            // entry dash: dodge at 2, floor landing at 4 (opens the 0.3 s window)
            run(&mut t, vec![ground(1, 600.0), dodge(2, 600.0), air(3, 700.0), ground(4, 700.0)]);
            // jump at 6 (0 wheels), 22 ticks after the landing the second dodge starts and lands at 1300
            let second = if floor_start { dodge(26, 700.0) } else { air_dodge(26, 700.0) };
            let mut ticks = vec![ground(5, 700.0)];
            ticks.extend((6..26).map(|k| flying(k, 700.0)));
            ticks.extend([second, air(27, 1100.0), ground(28, 1300.0)]);
            run(&mut t, ticks)
        };
        let air_started = play(false);
        assert_eq!(air_started.links, 0.0, "jump then air dodge (0 wheels, raw press) must not pay a link");
        assert!(air_started.wavedash > 0.0, "it is a lone wavedash instead: {air_started:?}");
        let floor_started = play(true);
        assert!(floor_started.links > 0.0, "the same dodge from the floor pose is a link: {floor_started:?}");
    }

    /// V2f flat link bonus: 0.5 per settled 2nd+ link (not the 1st), only with >= +50 uu/s and a start below 2200,
    /// capped at 6 per chain, clawed back when the chain ends > 200 uu/s below its entry speed.
    #[test]
    fn v2f_link_bonus_guards_cap_and_clawback() {
        let ground = |k: u64, sp: f64| TickSample { on_ground: true, ..ts(k, false, false, 1.0, sp, true) };
        let dodge = |k: u64, sp: f64| TickSample { on_ground: true, floor_pose: true, ..ts(k, true, true, 0.0, sp, true) };
        let air = |k: u64, sp: f64| TickSample { has_flipped: true, flip_time: 0.02, ..ts(k, true, true, 0.02, sp, false) };
        let p = ChainDashParams { v2f_link_bonus: 0.5, ..ChainDashParams::default() };
        let run = |t: &mut ChainDashTracker, ticks: Vec<TickSample>| -> f64 {
            let last = ticks.last().unwrap().tick;
            t.step_v2e(&st(last, car(17.0, 0.0, true, false, 1.0)), &[ticks]).iter().map(|x| x.links).sum()
        };
        // one dash cycle from tick k: start speed a, land at b
        let cycle = |t: &mut ChainDashTracker, k: u64, a: f64, b: f64| run(t, vec![ground(k, a), dodge(k + 1, a), air(k + 2, a), ground(k + 3, b)]);
        let net = |uu: f64| (uu / CAR_MAX_SPEED) * p.v2e_link_scale;
        let mut t = ChainDashTracker::new(p.clone());
        t.reset(&st(0, car(17.0, 1000.0, true, false, 1.0)));
        assert_eq!(cycle(&mut t, 1, 1000.0, 1100.0), 0.0, "entry dodge: no link pay");
        let l1 = cycle(&mut t, 5, 1100.0, 1200.0);
        assert!((l1 - net(200.0)).abs() < 1e-9, "1st link: net gain only, no bonus ({l1})");
        let l2 = cycle(&mut t, 9, 1200.0, 1300.0);
        assert!((l2 - (net(100.0) + 0.5)).abs() < 1e-9, "2nd link: net + 0.5 ({l2})");
        let l3 = cycle(&mut t, 13, 1300.0, 1320.0);
        assert!((l3 - net(20.0)).abs() < 1e-9, "+20 uu/s link: no bonus ({l3})");
        // chain ends (window passes) at 700 < 1000 - 200: the 0.5 bonus is clawed back
        let end = run(&mut t, (17..60).map(|k| ground(k, 700.0)).collect());
        assert!((end + 0.5).abs() < 1e-9, "clawback {end}");

        // cap: 14 links of +60 uu/s from 600 -> 12 bonus links x 0.5 = 6; no clawback when the chain ends fast
        let mut t = ChainDashTracker::new(p.clone());
        t.reset(&st(0, car(17.0, 600.0, true, false, 1.0)));
        let mut sp = 600.0;
        cycle(&mut t, 1, sp, sp + 60.0);
        sp += 60.0;
        let mut total = 0.0;
        for n in 0..14u64 {
            total += cycle(&mut t, 5 + 4 * n, sp, sp + 60.0);
            sp += 60.0;
        }
        let want = net(sp - 600.0) + 6.0;
        assert!((total - want).abs() < 1e-6, "capped total {total} want {want}");
        let end = run(&mut t, (61..110).map(|k| ground(k, sp)).collect());
        assert_eq!(end, 0.0, "fast end: no clawback");

        // a link starting at 2200+ uu/s pays no bonus
        let mut t = ChainDashTracker::new(ChainDashParams { v2e_chain_start_max: 3000.0, ..p.clone() });
        t.reset(&st(0, car(17.0, 2150.0, true, false, 1.0)));
        cycle(&mut t, 1, 2150.0, 2200.0);
        cycle(&mut t, 5, 2200.0, 2260.0);
        let hi = cycle(&mut t, 9, 2260.0, 2320.0);
        assert!((hi - net(60.0)).abs() < 1e-9, "2nd link above 2200: no bonus ({hi})");
    }

    /// V2g2: a flip_time wrap after the dodge's landing (has_flipped already off, car on the floor) is a dodge for the
    /// V2e rule and a phantom link inside the window; with `v2g2_tick_flip_rise_only` it is nothing, real dodges still
    /// link.
    #[test]
    fn v2g2_flip_time_wrap_on_the_floor_is_no_link() {
        let ground = |k: u64, sp: f64, ft: f64| TickSample { on_ground: true, ..ts(k, false, false, ft, sp, true) };
        let dodge = |k: u64, sp: f64| TickSample { on_ground: true, floor_pose: true, ..ts(k, true, true, 0.0, sp, true) };
        let air = |k: u64, sp: f64| TickSample { has_flipped: true, flip_time: 0.02, ..ts(k, true, true, 0.02, sp, false) };
        let run = |on: bool| -> (f64, u32) {
            let mut t = ChainDashTracker::new(ChainDashParams { v2g2_tick_flip_rise_only: on, ..ChainDashParams::default() });
            t.reset(&st(0, car(17.0, 1000.0, true, false, 1.0)));
            let c = car(17.0, 0.0, true, false, 1.0);
            // entry dodge, landing (has_flipped off, flip_time still running 0.60), wrap to 0.01 on the floor, landing again
            let mut pay = t.step_v2e(&st(4, c.clone()), &[vec![ground(1, 1000.0, 0.5), dodge(2, 1000.0), air(3, 1000.0), ground(4, 1100.0, 0.60)]])[0].links;
            pay += t.step_v2e(&st(8, c), &[vec![ground(5, 1150.0, 0.61), ground(6, 1200.0, 0.01), ground(7, 1250.0, 0.02), ground(8, 1300.0, 0.03)]])[0].links;
            (pay, t.v2e_chain_links(0))
        };
        assert_eq!(run(true), (0.0, 0), "no phantom link with the fix");
        assert!(run(false).1 >= 1, "V2g counts the wrap as a link");
    }

    /// V2g2 (b): with `v2g2_bonus_max_z` 40, a 2nd+ link whose car is above z 40 at a decision end after the dodge gets
    /// no flat bonus (net pay stays); one that stays down gets it; cap and clawback as V2f.
    #[test]
    fn v2g2_bonus_held_until_down_without_pop() {
        let ground = |k: u64, sp: f64| TickSample { on_ground: true, ..ts(k, false, false, 1.0, sp, true) };
        let dodge = |k: u64, sp: f64| TickSample { on_ground: true, floor_pose: true, ..ts(k, true, true, 0.0, sp, true) };
        let air = |k: u64, sp: f64| TickSample { has_flipped: true, flip_time: 0.02, ..ts(k, true, true, 0.02, sp, false) };
        let p = ChainDashParams { v2f_link_bonus: 0.5, v2g2_bonus_max_z: 40.0, ..ChainDashParams::default() };
        let run = |t: &mut ChainDashTracker, ticks: Vec<TickSample>, z: f64| -> f64 {
            let last = ticks.last().unwrap().tick;
            t.step_v2e(&st(last, car(z, 0.0, true, false, 1.0)), &[ticks]).iter().map(|x| x.links).sum()
        };
        // one dash cycle from tick k: dodge decision ends at z `peak`, landing decision at 17
        let cycle = |t: &mut ChainDashTracker, k: u64, a: f64, b: f64, peak: f64| {
            run(t, vec![ground(k, a), dodge(k + 1, a), air(k + 2, a)], peak) + run(t, vec![ground(k + 3, b)], 17.0)
        };
        let net = |uu: f64| (uu / CAR_MAX_SPEED) * p.v2e_link_scale;
        let mut t = ChainDashTracker::new(p.clone());
        t.reset(&st(0, car(17.0, 1000.0, true, false, 1.0)));
        assert_eq!(cycle(&mut t, 1, 1000.0, 1100.0, 28.0), 0.0, "entry");
        let l1 = cycle(&mut t, 5, 1100.0, 1200.0, 28.0);
        assert!((l1 - net(200.0)).abs() < 1e-9, "1st link: no bonus ({l1})");
        let l2 = cycle(&mut t, 9, 1200.0, 1300.0, 28.0);
        assert!((l2 - (net(100.0) + 0.5)).abs() < 1e-9, "2nd link stays down: bonus ({l2})");
        let l3 = cycle(&mut t, 13, 1300.0, 1400.0, 75.0);
        assert!((l3 - net(100.0)).abs() < 1e-9, "3rd link popped to z 75: no bonus ({l3})");
        let l4 = cycle(&mut t, 17, 1400.0, 1500.0, 28.0);
        assert!((l4 - (net(100.0) + 0.5)).abs() < 1e-9, "4th link down again: bonus ({l4})");
        // chain ends at 700 < 1000 - 200: both bonuses (1.0) clawed back
        let end = run(&mut t, (21..70).map(|k| ground(k, 700.0)).collect(), 17.0);
        assert!((end + 1.0).abs() < 1e-9, "clawback {end}");
        // cap: 14 down links of +60 from 600 -> 12 x 0.5 = 6
        let mut t = ChainDashTracker::new(p.clone());
        t.reset(&st(0, car(17.0, 600.0, true, false, 1.0)));
        let mut sp = 600.0;
        cycle(&mut t, 1, sp, sp + 60.0, 28.0);
        sp += 60.0;
        let mut total = 0.0;
        for n in 0..14u64 {
            total += cycle(&mut t, 5 + 4 * n, sp, sp + 60.0, 28.0);
            sp += 60.0;
        }
        assert!((total - (net(sp - 600.0) + 6.0)).abs() < 1e-6, "capped total {total}");
    }

    /// V2h landing bonus: a settled link whose dodge started on exactly two floor wheels pays +0.3 (once per link, capped),
    /// only with the real-link guards (gain >= 50 uu/s, z held <= 40); a 4-wheel start, a popped link and a link too
    /// slow to gain pay nothing extra; off (0) pays nothing.
    #[test]
    fn v2h_landing_bonus_needs_two_wheels_and_a_real_link() {
        let ground = |k: u64, sp: f64| TickSample { on_ground: true, ..ts(k, false, false, 1.0, sp, true) };
        let dodge = |k: u64, sp: f64, w: u8| TickSample { on_ground: true, floor_pose: true, floor_wheels: w, ..ts(k, true, true, 0.0, sp, true) };
        let air = |k: u64, sp: f64| TickSample { has_flipped: true, flip_time: 0.02, ..ts(k, true, true, 0.02, sp, false) };
        let play = |bonus: f64, wheels: u8, peak: f64, land: f64| -> (f64, f64) {
            let p = ChainDashParams { v2h_landing_bonus: bonus, v2g2_bonus_max_z: 40.0, ..ChainDashParams::default() };
            let mut t = ChainDashTracker::new(p);
            t.reset(&st(0, car(17.0, 1000.0, true, false, 1.0)));
            let mut run = |ticks: Vec<TickSample>, z: f64| -> (f64, f64) {
                let last = ticks.last().unwrap().tick;
                let v = t.step_v2e(&st(last, car(z, 0.0, true, false, 1.0)), &[ticks]);
                (v.iter().map(|x| x.landing).sum(), v.iter().map(|x| x.links).sum())
            };
            run(vec![ground(1, 1000.0), dodge(2, 1000.0, 4), air(3, 1000.0), ground(4, 1100.0)], 17.0);
            let a = run(vec![ground(5, 1100.0), dodge(6, 1100.0, wheels), air(7, 1100.0)], peak);
            let b = run(vec![ground(8, land)], 17.0);
            (a.0 + b.0, a.1 + b.1)
        };
        let (on, links) = play(0.3, 2, 28.0, 1200.0);
        assert!((on - 0.3).abs() < 1e-12 && links > 0.0, "two-wheel real link: {on} {links}");
        assert_eq!(play(0.3, 4, 28.0, 1200.0).0, 0.0, "4-wheel start");
        assert_eq!(play(0.3, 2, 75.0, 1200.0).0, 0.0, "popped above z 40");
        assert_eq!(play(0.3, 2, 28.0, 1120.0).0, 0.0, "gain 20 uu/s < 50: not a real link");
        assert_eq!(play(0.0, 2, 28.0, 1200.0).0, 0.0, "off");
        // cap 1.5: 5 two-wheel links pay 1.5, the 6th nothing
        let p = ChainDashParams { v2h_landing_bonus: 0.3, v2g2_bonus_max_z: 40.0, ..ChainDashParams::default() };
        let mut t = ChainDashTracker::new(p);
        t.reset(&st(0, car(17.0, 600.0, true, false, 1.0)));
        let mut total = 0.0;
        let mut sp = 600.0;
        let mut k = 1u64;
        for n in 0..7u64 {
            let w = if n == 0 { 4 } else { 2 };
            let d = vec![ground(k, sp), dodge(k + 1, sp, w), air(k + 2, sp), ground(k + 3, sp + 60.0)];
            total += t.step_v2e(&st(k + 3, car(17.0, 0.0, true, false, 1.0)), &[d]).iter().map(|x| x.landing).sum::<f64>();
            sp += 60.0;
            k += 4;
        }
        assert!((total - 1.5).abs() < 1e-9, "capped landing total {total}");
    }

    /// V2j guards as launched (ts6): upright 0.7, z <= 40 from dodge to touchdown, +200 uu/s or >= 2000 uu/s, 0.08 s
    /// dodge-to-dodge, has_flipped-rise dodges.
    fn v2j_params() -> ChainDashParams {
        ChainDashParams {
            max_dodge_to_land_s: 0.25,
            v2g2_tick_flip_rise_only: true,
            v2j_min_up_z: 0.7,
            v2j_max_z: 40.0,
            v2j_min_gain: 200.0,
            v2j_escape_speed: 2000.0,
            v2j_min_link_gap_s: 0.08,
            ..ChainDashParams::default()
        }
    }

    fn pose(s: TickSample, z: f64, up: f64) -> TickSample {
        TickSample { pos_z: z, up_z: up, ..s }
    }

    /// One dash cycle of 12 ticks (0.10 s dodge-to-dodge) from tick k: ground at speed a, floor-pose dodge at k+1, 6 air
    /// ticks peaking at z peak with up.z up, floor landing at k+8 at speed b (z land, up.z up), 3 ground ticks.
    fn v2j_cycle(k: u64, a: f64, b: f64, peak: f64, land: f64, up: f64) -> Vec<TickSample> {
        let ground = |k: u64, sp: f64| TickSample { on_ground: true, ..ts(k, false, false, 1.0, sp, true) };
        let dodge = |k: u64, sp: f64| TickSample { on_ground: true, floor_pose: true, ..ts(k, true, true, 0.0, sp, true) };
        let air = |k: u64, sp: f64| TickSample { has_flipped: true, flip_time: 0.02, ..ts(k, true, true, 0.02, sp, false) };
        let mut v = vec![pose(ground(k, a), 17.0, 0.95), pose(dodge(k + 1, a), 26.0, 0.95)];
        v.extend((k + 2..k + 8).map(|t| pose(air(t, a + (b - a) * 0.5), peak, up)));
        v.push(pose(ground(k + 8, b), land, up));
        v.extend((k + 9..k + 12).map(|t| pose(ground(t, b), 17.0, 0.95)));
        v
    }

    /// Runs one trace through a fresh reward tracker (step_v2e) and a fresh metric tracker (step_ticks), one decision per
    /// 6 ticks. Returns (summed V2ePay, V2e links of the chain, metric landings, metric chain links).
    fn v2j_run(p: &ChainDashParams, ticks: &[TickSample], start: f64) -> (V2ePay, u32, usize, usize) {
        let mut rw = ChainDashTracker::new(p.clone());
        let mut mt = ChainDashTracker::new(ChainDashParams { max_dodge_to_land_s: WAVEDASH_MAX_DODGE_TO_LAND_S, ..p.clone() });
        rw.reset(&st(0, car(17.0, start, true, false, 1.0)));
        mt.reset(&st(0, car(17.0, start, true, false, 1.0)));
        let mut sum = V2ePay::default();
        let (mut lands, mut chains) = (0, 0);
        for d in ticks.chunks(6) {
            let state = st(d.last().unwrap().tick, car(17.0, 0.0, true, false, 1.0));
            for x in rw.step_v2e(&state, &[d.to_vec()]) {
                sum.wavedash += x.wavedash;
                sum.links += x.links;
            }
            for l in mt.step_ticks(&state, &[d.to_vec()]).iter().flatten() {
                lands += 1;
                chains += usize::from(l.chain > 0);
            }
        }
        (sum, rw.v2e_chain_links(0), lands, chains)
    }

    /// V2j (the TS4 scratch exploit): side-dodges that pop to z 73 and come down upside down (up.z -0.9) pay nothing and
    /// log no wavedash / link with the guards; the same trace without them pays (so the test bites).
    #[test]
    fn v2j_popped_upside_down_tumble_pays_and_logs_nothing() {
        let mut ticks = Vec::new();
        let mut sp = 800.0;
        for n in 0..4u64 {
            ticks.extend(v2j_cycle(1 + 12 * n, sp, sp + 250.0, 73.0, 37.0, -0.9));
            sp += 250.0;
        }
        let (pay, links, lands, chains) = v2j_run(&v2j_params(), &ticks, 800.0);
        assert_eq!((pay.wavedash, pay.links, links, lands, chains), (0.0, 0.0, 0, 0, 0), "guarded: {pay:?}");
        let (off, off_links, off_lands, _) = v2j_run(&ChainDashParams { max_dodge_to_land_s: 0.25, ..ChainDashParams::default() }, &ticks, 800.0);
        assert!(off.wavedash + off.links > 0.0 && off_links > 0 && off_lands == 4, "unguarded pays: {off:?} {off_links} {off_lands}");
        // each guard alone kills it: low but upside down, upright but popped
        let low_flipped: Vec<_> = (0..4u64).flat_map(|n| v2j_cycle(1 + 12 * n, 800.0 + 250.0 * n as f64, 1050.0 + 250.0 * n as f64, 30.0, 30.0, -0.9)).collect();
        let popped_up: Vec<_> = (0..4u64).flat_map(|n| v2j_cycle(1 + 12 * n, 800.0 + 250.0 * n as f64, 1050.0 + 250.0 * n as f64, 73.0, 30.0, 0.95)).collect();
        for t in [low_flipped, popped_up] {
            let (pay, links, lands, chains) = v2j_run(&v2j_params(), &t, 800.0);
            assert_eq!((pay.wavedash, pay.links, links, lands, chains), (0.0, 0.0, 0, 0, 0), "{pay:?}");
        }
    }

    /// V2j: a clean low chain (z <= 35, up.z 0.95, 0.10 s dodge-to-dodge, +250 uu/s per dash) pays the entry and the links
    /// and logs 3 wavedashes, 2 of them chain links.
    #[test]
    fn v2j_clean_upright_low_chain_pays_and_logs() {
        let mut ticks = Vec::new();
        let mut sp = 600.0;
        for n in 0..3u64 {
            ticks.extend(v2j_cycle(1 + 12 * n, sp, sp + 250.0, 35.0, 17.0, 0.95));
            sp += 250.0;
        }
        let (pay, links, lands, chains) = v2j_run(&v2j_params(), &ticks, 600.0);
        assert!(pay.wavedash > 0.0 && pay.links > 0.0, "{pay:?}");
        assert_eq!((links, lands, chains), (2, 3, 2));
        // identical to the unguarded pay: the guards only remove, never add
        let (off, off_links, ..) = v2j_run(&ChainDashParams { max_dodge_to_land_s: 0.25, v2g2_tick_flip_rise_only: true, ..ChainDashParams::default() }, &ticks, 600.0);
        assert!((off.wavedash - pay.wavedash).abs() < 1e-12 && (off.links - pay.links).abs() < 1e-12 && off_links == 2, "{off:?}");
    }

    /// V2j: a near-supersonic upkeep link (lands at 2050 uu/s, +30 uu/s) passes through the escape hatch; without it the
    /// +200 uu/s gain rule ends the chain with no link pay.
    #[test]
    fn v2j_supersonic_maintenance_link_passes_escape_hatch() {
        let mut ticks = v2j_cycle(1, 1550.0, 2020.0, 30.0, 17.0, 0.95);
        ticks.extend(v2j_cycle(13, 2020.0, 2050.0, 30.0, 17.0, 0.95));
        let (pay, links, lands, chains) = v2j_run(&v2j_params(), &ticks, 1550.0);
        assert!(pay.links > 0.0 && links == 1 && lands == 2 && chains == 1, "{pay:?} {links} {lands} {chains}");
        let (no_esc, _, no_lands, no_chains) = v2j_run(&ChainDashParams { v2j_escape_speed: 0.0, ..v2j_params() }, &ticks, 1550.0);
        assert_eq!((no_esc.links, no_lands, no_chains), (0.0, 1, 0), "{no_esc:?}");
    }

    /// V2j: a second dodge 6 ticks (0.05 s < 0.08 s) after the first is chatter, never a chain link (pay or metric); the
    /// same trace with the gap guard off links.
    #[test]
    fn v2j_multi_tick_chatter_is_not_a_link() {
        let ground = |k: u64, sp: f64| pose(TickSample { on_ground: true, ..ts(k, false, false, 1.0, sp, true) }, 17.0, 0.95);
        let dodge = |k: u64, sp: f64| pose(TickSample { on_ground: true, floor_pose: true, ..ts(k, true, true, 0.0, sp, true) }, 26.0, 0.95);
        let air = |k: u64, sp: f64| pose(TickSample { has_flipped: true, flip_time: 0.02, ..ts(k, true, true, 0.02, sp, false) }, 30.0, 0.95);
        // dodge 2, land 4 (+250), dodge 8 (6 ticks after the first), land 10 (+250), then ground
        let mut ticks = vec![ground(1, 600.0), dodge(2, 600.0), air(3, 700.0), ground(4, 850.0)];
        ticks.extend([ground(5, 850.0), ground(6, 850.0), ground(7, 850.0), dodge(8, 850.0), air(9, 950.0), ground(10, 1100.0)]);
        ticks.extend((11..19).map(|k| ground(k, 1100.0)));
        let (pay, links, lands, chains) = v2j_run(&v2j_params(), &ticks, 600.0);
        assert_eq!((pay.links, links, chains), (0.0, 0, 0), "chatter: {pay:?}");
        assert_eq!(lands, 2, "both are still wavedashes");
        let (off, off_links, _, off_chains) = v2j_run(&ChainDashParams { v2j_min_link_gap_s: 0.0, ..v2j_params() }, &ticks, 600.0);
        assert!(off.links > 0.0 && off_links == 1 && off_chains == 1, "gap guard off links: {off:?}");
    }

    /// V2j: the metric tracker takes the reward config's dodge rule and guards (env.rs rebuilds it per episode).
    #[test]
    fn v2j_tick_metric_params_copy_the_guards() {
        let m = tick_metric_params();
        assert_eq!(m.max_dodge_to_land_s, WAVEDASH_MAX_DODGE_TO_LAND_S);
        set_tick_metric_guards(&v2j_params());
        let m = tick_metric_params();
        assert_eq!(m.max_dodge_to_land_s, WAVEDASH_MAX_DODGE_TO_LAND_S);
        if m.v2j_max_z > 0.0 {
            // this process's first call won (another test may have set it first only with the same v2j params)
            assert!(m.v2g2_tick_flip_rise_only && m.v2j_min_up_z == 0.7 && m.v2j_min_gain == 200.0 && m.v2j_escape_speed == 2000.0 && m.v2j_min_link_gap_s == 0.08);
        }
        assert!(v2j_params().v2j_gap_ok(Some(0), 10) && !v2j_params().v2j_gap_ok(Some(0), 9), "0.08 s = 10 ticks");
    }

    /// V2k params as launched (v2k_ts4.toml): V2j guards plus hop links x0.25, tilt touchdown x0.4, alternating x0.3.
    fn v2k_params() -> ChainDashParams {
        ChainDashParams { v2k_hop_link_mult: 0.25, v2k_tilt_bonus: 0.4, v2k_alt_bonus: 0.3, ..v2j_params() }
    }

    /// One v2j dash cycle whose touchdown tick has roll "roll" deg (+ = right.z negative), roll rate "rate" rad/s, yaw
    /// slip "slip" deg and up.z cos(roll); "hop" puts a jump in progress on the cycle's first tick (before its dodge).
    fn v2k_cycle(k: u64, a: f64, b: f64, roll: f64, rate: f64, slip: f64, hop: bool) -> Vec<TickSample> {
        let mut v = v2j_cycle(k, a, b, 30.0, 17.0, 0.95);
        let r = roll.to_radians();
        v[8] = TickSample { right_z: -r.sin(), up_z: r.cos(), roll_rate: rate, yaw_slip_deg: slip, ..v[8] };
        v[0].is_jumping = hop;
        v
    }

    /// Chain of dash cycles (+250 uu/s each from 600): (roll, rate, slip, hop) per dash, as one tick trace.
    fn v2k_ticks(dashes: &[(f64, f64, f64, bool)]) -> Vec<TickSample> {
        let mut ticks = Vec::new();
        for (n, &(roll, rate, slip, hop)) in dashes.iter().enumerate() {
            let sp = 600.0 + 250.0 * n as f64;
            ticks.extend(v2k_cycle(1 + 12 * n as u64, sp, sp + 250.0, roll, rate, slip, hop));
        }
        ticks
    }

    /// Runs a trace through a fresh reward tracker, `per` ticks per decision. Returns each decision's pay.
    fn v2k_steps(p: &ChainDashParams, ticks: &[TickSample], per: usize) -> Vec<V2ePay> {
        let mut rw = ChainDashTracker::new(p.clone());
        rw.reset(&st(0, car(17.0, 600.0, true, false, 1.0)));
        ticks.chunks(per).flat_map(|d| rw.step_v2e(&st(d.last().unwrap().tick, car(17.0, 0.0, true, false, 1.0)), &[d.to_vec()])).collect()
    }

    fn v2k_sum(pays: &[V2ePay]) -> V2ePay {
        let mut sum = V2ePay::default();
        for x in pays {
            sum.wavedash += x.wavedash;
            sum.links += x.links;
            sum.tilt += x.tilt;
            sum.alt += x.alt;
            sum.entry_tilt += x.entry_tilt;
            sum.entry_landing_n += x.entry_landing_n;
            sum.entry_tilt_n += x.entry_tilt_n;
            sum.landing_n += x.landing_n;
            sum.tilt_n += x.tilt_n;
            sum.alt_elig += x.alt_elig;
            sum.alt_n += x.alt_n;
            sum.link_n += x.link_n;
            sum.hop_links += x.hop_links;
        }
        sum
    }

    /// Chain of dashes (+250 uu/s each from 600): (roll, rate, slip, hop) per dash. Returns the summed reward components.
    fn v2k_run(p: &ChainDashParams, dashes: &[(f64, f64, f64, bool)]) -> V2ePay {
        v2k_sum(&v2k_steps(p, &v2k_ticks(dashes), 6))
    }

    /// V2k tilt: a flat landing (2 deg), an over-rolled one (45 deg), too little roll rate, a yaw skid (slip 30 deg > 25) or
    /// the bonus off pay no tilt; an inverted touchdown (up.z < 0.7) fails the V2j guard so nothing is paid at all; Titan's
    /// 16 deg / 3.5 rad/s / 10 deg slip pays exactly 0.4 x the touchdown's own pay (entry wavedash + links). The handbrake is
    /// not modelled: never gated.
    #[test]
    fn v2k_tilt_touchdown_bonus_needs_titan_pose_and_a_real_gain() {
        let chain = |roll: f64, rate: f64, slip: f64| vec![(roll, rate, slip, false); 3];
        let base = v2k_run(&v2k_params(), &chain(2.0, 3.5, 0.0));
        assert!(base.wavedash > 0.0 && base.links > 0.0 && base.landing_n == 3, "{base:?}");
        for (what, roll, rate, slip) in [("flat 2 deg", 2.0, 3.5, 0.0), ("over-rolled 45 deg", 45.0, 3.5, 0.0), ("slow roll", 16.0, 1.0, 0.0), ("yaw skid 30 deg", 16.0, 3.5, 30.0)] {
            let r = v2k_run(&v2k_params(), &chain(roll, rate, slip));
            assert_eq!((r.tilt, r.tilt_n), (0.0, 0), "{what}");
            assert!((r.wavedash - base.wavedash).abs() < 1e-12 && (r.links - base.links).abs() < 1e-12, "{what}: base pay unchanged");
        }
        let titan = v2k_run(&v2k_params(), &chain(16.0, 3.5, 10.0));
        assert_eq!(titan.tilt_n, 3);
        assert!((titan.tilt + titan.entry_tilt - 0.4 * (titan.wavedash + titan.links)).abs() < 1e-12, "{titan:?}");
        assert!((titan.entry_tilt - 0.4 * titan.wavedash).abs() < 1e-12 && titan.entry_tilt_n == 1, "entry = the lone wavedash");
        // bounds: 10 .. 28 deg and slip <= 25 pass, just outside does not
        assert_eq!(v2k_run(&v2k_params(), &chain(27.9, 3.5, 24.9)).tilt_n, 3);
        assert_eq!(v2k_run(&v2k_params(), &chain(9.9, 3.5, 0.0)).tilt_n, 0);
        assert_eq!(v2k_run(&v2k_params(), &chain(28.1, 3.5, 0.0)).tilt_n, 0);
        assert_eq!(v2k_run(&v2k_params(), &chain(16.0, 3.5, 25.1)).tilt_n, 0);
        // inverted touchdown: up.z -0.9 fails the V2j guard, so there is nothing to bonus
        let mut inv = Vec::new();
        for n in 0..3u64 {
            let mut c = v2k_cycle(1 + 12 * n, 600.0 + 250.0 * n as f64, 850.0 + 250.0 * n as f64, 16.0, 3.5, 0.0, false);
            c[8].up_z = -0.9;
            inv.extend(c);
        }
        let mut rw = ChainDashTracker::new(v2k_params());
        rw.reset(&st(0, car(17.0, 600.0, true, false, 1.0)));
        let (mut tilt, mut paid) = (0.0, 0.0);
        for d in inv.chunks(6) {
            for x in rw.step_v2e(&st(d.last().unwrap().tick, car(17.0, 0.0, true, false, 1.0)), &[d.to_vec()]) {
                tilt += x.tilt + x.entry_tilt;
                paid += x.wavedash + x.links;
            }
        }
        assert_eq!((tilt, paid), (0.0, 0.0), "inverted touchdown pays nothing");
        // off by default: the V2j config pays the same base and no tilt / alt
        let off = v2k_run(&v2j_params(), &chain(16.0, 3.5, 10.0));
        assert_eq!((off.tilt, off.alt, off.tilt_n), (0.0, 0.0, 0));
        assert!((off.wavedash - titan.wavedash).abs() < 1e-12 && (off.links - titan.links).abs() < 1e-12);
    }

    /// V2k alternating tilt: +15 -> -16 deg on a dodge-only link pays 0.3 x that link; same side (+16 -> +15), a roll below 8
    /// deg, or a hop-interrupted link pays no alt.
    #[test]
    fn v2k_alternating_tilt_link_bonus() {
        let alt = |a: f64, b: f64, hop: bool| v2k_run(&v2k_params(), &[(a, 3.5, 0.0, false), (b, 3.5, 0.0, hop)]);
        let r = alt(15.0, -16.0, false);
        assert_eq!((r.alt_elig, r.alt_n), (1, 1), "{r:?}");
        assert!(r.links > 0.0 && (r.alt - 0.3 * r.links).abs() < 1e-12, "alt = 0.3 x link pay: {r:?}");
        let same = alt(16.0, 15.0, false);
        assert_eq!((same.alt, same.alt_n, same.alt_elig), (0.0, 0, 1), "same side");
        assert_eq!(alt(-16.0, 17.0, false).alt_n, 1, "- to + alternates too");
        let flat = alt(5.0, -6.0, false);
        assert_eq!((flat.alt, flat.alt_n), (0.0, 0), "|roll| < 8 does not qualify");
        assert_eq!(alt(7.9, -16.0, false).alt_n, 0, "previous roll below 8");
        assert_eq!(alt(8.0, -8.0, false).alt_n, 1, "8 deg qualifies");
        let hop = alt(15.0, -16.0, true);
        assert_eq!((hop.alt, hop.alt_elig, hop.hop_links), (0.0, 0, 1), "hop link: no alt");
        assert_eq!(v2k_run(&v2j_params(), &[(15.0, 3.5, 0.0, false), (-16.0, 3.5, 0.0, false)]).alt, 0.0, "off by default");
    }

    /// V2k hop link: a jump between touchdown and flip makes the link pay x0.25 (v2k_hop_link_mult); a dodge-only link x1
    /// (identical to the V2j pay); the flat 2nd+ link bonus scales too.
    #[test]
    fn v2k_hop_interrupted_link_pays_a_quarter() {
        let run = |p: &ChainDashParams, hop: bool| v2k_run(p, &[(2.0, 0.0, 0.0, false), (2.0, 0.0, 0.0, hop)]);
        let only = run(&v2k_params(), false);
        let hopped = run(&v2k_params(), true);
        assert_eq!((only.link_n, only.hop_links, hopped.link_n, hopped.hop_links), (1, 0, 1, 1));
        assert!(only.links > 0.0 && (hopped.links - 0.25 * only.links).abs() < 1e-12, "{only:?} {hopped:?}");
        assert!((hopped.wavedash - only.wavedash).abs() < 1e-12, "entry pay unchanged");
        // default mult 1.0 (V2j): a hop link pays the same as a dodge-only one
        let j = run(&v2j_params(), true);
        assert!((j.links - only.links).abs() < 1e-12 && j.hop_links == 1);
        // flat 2nd+ link bonus (v2f_link_bonus 1.0) is x0.25 on the hop link too
        let fb = |hop: bool| {
            let p = ChainDashParams { v2f_link_bonus: 1.0, v2g2_bonus_max_z: 40.0, ..v2k_params() };
            v2k_run(&p, &[(2.0, 0.0, 0.0, false), (2.0, 0.0, 0.0, false), (2.0, 0.0, 0.0, hop)]).links
        };
        assert!(fb(false) - fb(true) > 0.5, "hop link loses most of its flat bonus: {} vs {}", fb(false), fb(true));
        // a rock dodge (no jump flag) is never a hop
        assert_eq!(v2k_run(&v2k_params(), &[(2.0, 0.0, 0.0, false); 3]).hop_links, 0);
    }

    /// V2k: roll sign / yaw slip conventions of the helpers, and the defaults are V2j.
    #[test]
    fn v2k_roll_and_slip_conventions() {
        let s = TickSample { right_z: -0.2756, up_z: 0.9613, ..TickSample::default() };
        assert!((s.roll_deg() - 16.0).abs() < 0.01, "{}", s.roll_deg());
        assert!((TickSample { right_z: 0.2756, ..s }.roll_deg() + 16.0).abs() < 0.01);
        let mut c = car(17.0, 1000.0, true, false, 1.0);
        assert!(yaw_slip_deg(&c).abs() < 1e-9, "driving straight");
        c.forward = DVec3::new(0.5f64.sqrt(), 0.5f64.sqrt(), 0.0);
        assert!((yaw_slip_deg(&c) - 45.0).abs() < 1e-9);
        c.vel = DVec3::new(0.0, 50.0, 0.0);
        assert_eq!(yaw_slip_deg(&c), 0.0, "below 100 uu/s");
        let p = ChainDashParams::default();
        assert_eq!((p.v2k_hop_link_mult, p.v2k_tilt_bonus, p.v2k_alt_bonus), (1.0, 0.0, 0.0), "off = V2j");
    }

    /// V2k-b params as launched (v2kb_ts4.toml): V2k + link tilt x2.0, entry tilt x1.0, alternating x1.0, hop links x0.1,
    /// tilt pose read over touchdown +-2 ticks.
    fn v2kb_params() -> ChainDashParams {
        ChainDashParams {
            v2k_hop_link_mult: 0.1,
            v2k_tilt_bonus: 2.0,
            v2k_alt_bonus: 1.0,
            v2kb_entry_tilt_bonus: 1.0,
            v2kb_tilt_window_ticks: 2,
            ..v2k_params()
        }
    }

    /// Sets tick `i` of a trace to roll `roll` deg at roll rate `rate` (up.z cos(roll), like the touchdown in v2k_cycle).
    fn bank(t: &mut [TickSample], i: usize, roll: f64, rate: f64) {
        let r = roll.to_radians();
        t[i] = TickSample { right_z: -r.sin(), up_z: r.cos(), roll_rate: rate, ..t[i] };
    }

    /// V2k-b entry tilt: Titan's pose on a 3-dash chain pays 1.0 x the entry (lone wavedash) pay into entry_tilt and 2.0 x
    /// the links' pay into tilt; with the entry bonus 0 entries fall back to the link bonus (V2k semantics).
    #[test]
    fn v2kb_entry_tilt_pays_its_own_bonus() {
        let titan = v2k_run(&v2kb_params(), &[(16.0, 3.5, 10.0, false); 3]);
        assert!(titan.wavedash > 0.0 && titan.links > 0.0, "{titan:?}");
        assert_eq!((titan.entry_landing_n, titan.entry_tilt_n, titan.landing_n, titan.tilt_n), (1, 1, 3, 3), "{titan:?}");
        assert!((titan.entry_tilt - 1.0 * titan.wavedash).abs() < 1e-12, "{titan:?}");
        assert!((titan.tilt - 2.0 * titan.links).abs() < 1e-12, "{titan:?}");
        let flat = v2k_run(&v2kb_params(), &[(2.0, 3.5, 10.0, false); 3]);
        assert_eq!((flat.entry_tilt, flat.entry_tilt_n, flat.entry_landing_n), (0.0, 0, 1), "flat entry: no entry tilt");
        let fallback = v2k_run(&ChainDashParams { v2kb_entry_tilt_bonus: 0.0, ..v2kb_params() }, &[(16.0, 3.5, 10.0, false); 3]);
        assert!((fallback.entry_tilt - 2.0 * fallback.wavedash).abs() < 1e-12, "entry bonus 0 = the link bonus");
        let only_entry = ChainDashParams { v2k_tilt_bonus: 0.0, ..v2kb_params() };
        let e = v2k_run(&only_entry, &[(16.0, 3.5, 10.0, false); 3]);
        assert!(e.tilt == 0.0 && (e.entry_tilt - e.wavedash).abs() < 1e-12 && e.tilt_n == 1, "entry tilt alone: {e:?}");
    }

    /// V2k-b window: a touchdown tick that is still flat (3 deg, 0.5 rad/s) whose bank comes 2 ticks later (or 2 ticks
    /// before, on the last air ticks) pays with window 2 and not with window 0 (V2k); 3 ticks later is outside the window.
    /// The yaw slip is still read at the touchdown only.
    #[test]
    fn v2kb_window_picks_up_a_bank_the_touchdown_tick_misses() {
        let p0 = ChainDashParams { v2kb_tilt_window_ticks: 0, ..v2kb_params() };
        let run = |p: &ChainDashParams, at: usize, slip: f64| {
            let mut t = v2k_ticks(&[(3.0, 0.5, slip, false)]);
            bank(&mut t, at, 16.0, 3.5);
            v2k_sum(&v2k_steps(p, &t, 6))
        };
        for at in [6, 7, 9, 10] {
            let r = run(&v2kb_params(), at, 0.0);
            assert_eq!((r.entry_tilt_n, r.tilt_n), (1, 1), "bank at touchdown {:+}: {r:?}", at as i64 - 8);
            assert!(r.wavedash > 0.0 && (r.entry_tilt - r.wavedash).abs() < 1e-12);
            assert_eq!(run(&p0, at, 0.0).tilt_n, 0, "window 0 (V2k) misses it");
        }
        assert_eq!(run(&v2kb_params(), 11, 0.0).tilt_n, 0, "+3 ticks is outside +-2");
        assert_eq!(run(&v2kb_params(), 5, 0.0).tilt_n, 0, "-3 ticks is outside +-2");
        assert_eq!(run(&v2kb_params(), 10, 30.0).tilt_n, 0, "touchdown slip 30 deg still rejects");
        // roll rate is the window's max: a 16 deg touchdown at 1 rad/s whose rate peaks at 3.5 two ticks later pays
        let mut t = v2k_ticks(&[(16.0, 1.0, 0.0, false)]);
        t[10].roll_rate = 3.5;
        assert_eq!(v2k_sum(&v2k_steps(&v2kb_params(), &t, 6)).tilt_n, 1);
        assert_eq!(v2k_sum(&v2k_steps(&p0, &t, 6)).tilt_n, 0);
    }

    /// V2k-b: the 28 deg ceiling still rejects: a window whose only bank is 35 deg (flat touchdown) or a 30 deg touchdown
    /// pays nothing; the largest in-band |roll| (20 deg next to a 35 deg tick) is the one that counts.
    #[test]
    fn v2kb_ceiling_still_rejects_an_over_rolled_sample() {
        let run = |banks: &[(usize, f64)], td: f64| {
            let mut t = v2k_ticks(&[(td, 3.5, 0.0, false)]);
            for &(i, r) in banks {
                bank(&mut t, i, r, 3.5);
            }
            v2k_sum(&v2k_steps(&v2kb_params(), &t, 6))
        };
        assert_eq!(run(&[(9, 35.0)], 3.0).tilt_n, 0, "35 deg is over the ceiling, 3 deg under the floor");
        assert_eq!(run(&[], 30.0).tilt_n, 0, "30 deg touchdown, flat neighbours");
        assert_eq!(run(&[(7, 35.0), (9, 20.0)], 3.0).tilt_n, 1, "20 deg in band next to 35 deg");
        assert_eq!(run(&[(9, 28.1)], 9.9).tilt_n, 0, "28.1 over, 9.9 under");
        assert_eq!(run(&[(9, 27.9)], 9.9).tilt_n, 1, "27.9 is in band");
    }

    /// V2k-b hop links pay x0.1 and alternating dodge-only links pay +1.0 x the link.
    #[test]
    fn v2kb_hop_tenth_and_alternating_full_link() {
        let only = v2k_run(&v2kb_params(), &[(2.0, 0.0, 0.0, false), (2.0, 0.0, 0.0, false)]);
        let hopped = v2k_run(&v2kb_params(), &[(2.0, 0.0, 0.0, false), (2.0, 0.0, 0.0, true)]);
        assert_eq!((only.hop_links, hopped.hop_links), (0, 1));
        assert!(only.links > 0.0 && (hopped.links - 0.1 * only.links).abs() < 1e-12, "{only:?} {hopped:?}");
        let alt = v2k_run(&v2kb_params(), &[(15.0, 3.5, 0.0, false), (-16.0, 3.5, 0.0, false)]);
        assert_eq!((alt.alt_elig, alt.alt_n), (1, 1));
        assert!(alt.links > 0.0 && (alt.alt - 1.0 * alt.links).abs() < 1e-12, "{alt:?}");
        assert!((alt.tilt - 2.0 * alt.links).abs() < 1e-12, "that link's tilt x2.0 on top");
        let hop_alt = v2k_run(&v2kb_params(), &[(15.0, 3.5, 0.0, false), (-16.0, 3.5, 0.0, true)]);
        assert_eq!((hop_alt.alt, hop_alt.alt_elig), (0.0, 0), "hop link: no alt");
    }

    /// V2k-b defaults reproduce V2k: both new params are 0, and V2k's config pays every component in the same decision
    /// whatever the decision split; a window 2 run moves a decision-end touchdown's tilt to the next decision but pays the
    /// same total for a touchdown-only bank.
    #[test]
    fn v2kb_defaults_reproduce_v2k() {
        let d = ChainDashParams::default();
        assert_eq!((d.v2kb_entry_tilt_bonus, d.v2kb_tilt_window_ticks), (0.0, 0));
        let t = v2k_ticks(&[(16.0, 3.5, 10.0, false), (-16.0, 3.5, 10.0, false), (16.0, 3.5, 10.0, false)]);
        // 3 ticks per decision: the first touchdown (tick 9) is a decision's last tick
        let k0 = v2k_steps(&v2k_params(), &t, 3);
        let s = v2k_sum(&k0);
        assert_eq!((s.tilt_n, s.entry_tilt_n, s.alt_n), (3, 1, 2), "{s:?}");
        assert!((s.tilt + s.entry_tilt - 0.4 * (s.wavedash + s.links)).abs() < 1e-12 && (s.alt - 0.3 * s.links).abs() < 1e-12);
        let td = k0.iter().position(|x| x.wavedash > 0.0).unwrap();
        assert!(k0[td].entry_tilt > 0.0, "window 0: the entry tilt is paid in the touchdown's decision");
        let w2 = ChainDashParams { v2kb_tilt_window_ticks: 2, ..v2k_params() };
        let k2 = v2k_steps(&w2, &t, 3);
        assert_eq!(k2[td].entry_tilt, 0.0, "window 2: not yet");
        assert_eq!((k2[td].landing_n, k2[td + 1].landing_n, k2[td + 1].tilt_n, k2[td + 1].entry_landing_n), (0, 1, 1, 1), "scored and qualified in the same step");
        assert!((k2[td + 1].entry_tilt - k0[td].entry_tilt).abs() < 1e-12, "paid when the window closes");
        let s2 = v2k_sum(&k2);
        assert!((s2.tilt - s.tilt).abs() < 1e-12 && (s2.entry_tilt - s.entry_tilt).abs() < 1e-12 && s2.tilt_n == s.tilt_n);
    }
    /// V2k-c params (v2kc_ts4.toml): V2k-b + entry tilt x2.0, dodge-only link base x2, alternating x1.5, escape-clause hold.
    fn v2kc_params() -> ChainDashParams {
        ChainDashParams { v2kb_entry_tilt_bonus: 2.0, v2k_alt_bonus: 1.5, v2kc_dodge_link_mult: 2.0, v2kc_escape_hold: true, ..v2kb_params() }
    }

    /// V2k-c: a dodge-only link pays 2x V2k-b's link pay and its tilt (x2.0) / alternating (x1.5) scale off that doubled base;
    /// a hop link pays exactly V2k-b's (0.1 x the unscaled base); the entry wavedash pay is unchanged, its tilt x2.0.
    #[test]
    fn v2kc_dodge_links_double_hops_unchanged() {
        let chain = [(15.0, 3.5, 0.0, false), (-16.0, 3.5, 0.0, false)];
        let b = v2k_run(&v2kb_params(), &chain);
        let c = v2k_run(&v2kc_params(), &chain);
        assert!(b.links > 0.0 && (c.links - 2.0 * b.links).abs() < 1e-12, "{b:?} {c:?}");
        assert!((c.wavedash - b.wavedash).abs() < 1e-12, "entry pay unchanged");
        assert_eq!((c.alt_n, c.tilt_n, c.entry_tilt_n), (1, 2, 1), "{c:?}");
        assert!((c.alt - 1.5 * c.links).abs() < 1e-12 && (c.tilt - 2.0 * c.links).abs() < 1e-12, "{c:?}");
        assert!((c.entry_tilt - 2.0 * c.wavedash).abs() < 1e-12, "{c:?}");
        let hop = [(15.0, 3.5, 0.0, false), (-16.0, 3.5, 0.0, true)];
        let (bh, ch) = (v2k_run(&v2kb_params(), &hop), v2k_run(&v2kc_params(), &hop));
        assert!(bh.links > 0.0 && (ch.links - bh.links).abs() < 1e-12 && (ch.links - 0.1 * b.links).abs() < 1e-12, "{bh:?} {ch:?}");
        assert_eq!((ch.alt, ch.alt_elig), (0.0, 0), "hop link: no alt");
    }

    /// V2k-c hold guard: a supersonic link that bleeds speed (entry lands 2100, link lands 2050: escape clause only) pays in
    /// V2k-b and nothing with the hold on; a held escape link (2020 -> 2050) and a gain-clause link that lands below the
    /// previous touchdown (+210 since its dodge from 1850) still pay.
    #[test]
    fn v2kc_escape_hold_guard() {
        let hold = ChainDashParams { v2kc_escape_hold: true, ..v2kb_params() };
        let run = |p: &ChainDashParams, e: (f64, f64), l: (f64, f64)| {
            let mut t = v2j_cycle(1, e.0, e.1, 30.0, 17.0, 0.95);
            t.extend(v2j_cycle(13, l.0, l.1, 30.0, 17.0, 0.95));
            v2k_sum(&v2k_steps(p, &t, 6))
        };
        let bleed = ((1550.0, 2100.0), (2100.0, 2050.0));
        let off = run(&v2kb_params(), bleed.0, bleed.1);
        assert!(off.links > 0.0 && off.link_n == 1, "V2k-b pays the escape link: {off:?}");
        let on = run(&hold, bleed.0, bleed.1);
        assert_eq!((on.links, on.tilt, on.alt, on.link_n), (0.0, 0.0, 0.0, 1), "{on:?}");
        assert!((on.wavedash - off.wavedash).abs() < 1e-12, "the entry still pays");
        let held = run(&hold, (1550.0, 2020.0), (2020.0, 2050.0));
        assert!(held.links > 0.0 && (held.links - run(&v2kb_params(), (1550.0, 2020.0), (2020.0, 2050.0)).links).abs() < 1e-12, "{held:?}");
        let gain = run(&hold, (1550.0, 2100.0), (1850.0, 2060.0));
        assert!(gain.links > 0.0 && (gain.links - run(&v2kb_params(), (1550.0, 2100.0), (1850.0, 2060.0)).links).abs() < 1e-12, "{gain:?}");
        // the tolerance: 1 uu/s below the previous touchdown still holds, 2 does not
        assert!(hold.v2kc_hold_ok(0.0, 2099.0, Some(2100.0)) && !hold.v2kc_hold_ok(0.0, 2098.0, Some(2100.0)));
        assert!(hold.v2kc_hold_ok(0.0, 2000.0, None) && hold.v2kc_hold_ok(250.0, 1500.0, Some(2100.0)));
        assert!(v2kb_params().v2kc_hold_ok(0.0, 1.0, Some(2100.0)), "off by default");
    }

    /// V2k-c defaults are V2k-b: link mult 1, hold off.
    #[test]
    fn v2kc_defaults_reproduce_v2kb() {
        let d = ChainDashParams::default();
        assert_eq!((d.v2kc_dodge_link_mult, d.v2kc_escape_hold), (1.0, false));
        let t = v2k_ticks(&[(16.0, 3.5, 10.0, false), (-16.0, 3.5, 10.0, false), (16.0, 3.5, 10.0, true)]);
        assert_eq!(v2k_steps(&v2kb_params(), &t, 6), v2k_steps(&ChainDashParams { v2kc_dodge_link_mult: 1.0, v2kc_escape_hold: false, ..v2kb_params() }, &t, 6));
    }

    /// V2k-d params (v2kd_ts4.toml, fixed): V2k-c + dodge-only link base x12.0, chain-length ramp (reset by hop links), hop links pinned
    /// to V2k-c pay (v2kd_hop_of_dodge_base off).
    fn v2kd_params() -> ChainDashParams {
        ChainDashParams {
            v2kc_dodge_link_mult: 12.0,
            v2kd_link_ramp: true,
            v2kd_link_ramp_step: 0.5,
            v2kd_link_ramp_cap: 3.0,
            v2kd_hop_of_dodge_base: false,
            ..v2kc_params()
        }
    }

    /// V2k-d ramp: k = 1..6 -> 1, 1.5, 2, 2.5, 3, 3 (cap from the 5th link); off = 1.
    #[test]
    fn v2kd_ramp_schedule() {
        let p = v2kd_params();
        let got: Vec<f64> = (1..=6).map(|k| p.v2kd_ramp(k)).collect();
        assert_eq!(got, vec![1.0, 1.5, 2.0, 2.5, 3.0, 3.0]);
        assert_eq!(p.v2kd_ramp(0), 1.0);
        assert!((1..=8).all(|k| v2kc_params().v2kd_ramp(k) == 1.0), "off by default");
    }

    /// V2k-d: a chain entry + 6 dodge-only links. Per link (pay settled in order), link k pays 12/2 x (1 + 0.5 (k-1), cap 3) x its
    /// V2k-c pay; the link tilt / alternating scale off the ramped pay; the entry pay is unchanged. A hop link pays V2k-c's hop pay
    /// (0.1 x the unscaled base), whatever its index.
    #[test]
    fn v2kd_links_ramp_and_hops_tenth_of_dodge_base() {
        let six: Vec<(f64, f64, f64, bool)> = (0..7).map(|i| (if i % 2 == 0 { 15.0 } else { -16.0 }, 3.5, 0.0, false)).collect();
        let per_link = |p: &ChainDashParams| -> Vec<(f64, f64, f64)> {
            // link pay, tilt, alt of each decision that settled a link (one link per decision at 6 ticks / 12-tick cycle)
            v2k_steps(p, &v2k_ticks(&six), 6).iter().filter(|x| x.links != 0.0).map(|x| (x.links, x.tilt, x.alt)).collect()
        };
        let c = per_link(&v2kc_params());
        let d = per_link(&v2kd_params());
        assert_eq!((c.len(), d.len()), (6, 6), "{c:?} {d:?}");
        let ramp = [1.0, 1.5, 2.0, 2.5, 3.0, 3.0];
        for k in 0..6 {
            let f = 6.0 * ramp[k];
            assert!(c[k].0 > 0.0, "link {} pays in V2k-c: {c:?}", k + 1);
            for (what, a, b) in [("links", c[k].0, d[k].0), ("tilt", c[k].1, d[k].1), ("alt", c[k].2, d[k].2)] {
                assert!((b - f * a).abs() < 1e-9, "link {} {what}: {a} -> {b}, expected x{f}", k + 1);
            }
        }
        let (cw, dw) = (v2k_run(&v2kc_params(), &six), v2k_run(&v2kd_params(), &six));
        assert!((cw.wavedash - dw.wavedash).abs() < 1e-12 && (cw.entry_tilt - dw.entry_tilt).abs() < 1e-12, "entry unchanged");
        // hops (V2k-d fix): a hopped 2nd link and a hopped 5th link each pay exactly their V2k-c hop pay (0.1 x the unscaled base)
        for hi in [2usize, 5] {
            let mut h = six.clone();
            h[hi].3 = true;
            let pick = |p: &ChainDashParams| -> f64 {
                let v: Vec<f64> = v2k_steps(p, &v2k_ticks(&h), 6).iter().filter(|x| x.links != 0.0).map(|x| x.links).collect();
                assert_eq!(v.len(), 6, "{v:?}");
                v[hi - 1]
            };
            let (b, c, d) = (pick(&v2kb_params()), pick(&v2kc_params()), pick(&v2kd_params()));
            assert!(b > 0.0 && (c - b).abs() < 1e-12, "V2k-c hop = V2k-b hop");
            assert!((d - c).abs() < 1e-12, "hopped link {hi}: V2k-c {c} -> V2k-d {d}, expected the same hop pay");
            // the dodge-only link before it is ramped by its own index, unaffected by the hop
            let all = |p: &ChainDashParams| -> Vec<f64> { v2k_steps(p, &v2k_ticks(&h), 6).iter().filter(|x| x.links != 0.0).map(|x| x.links).collect() };
            let (cc, dd) = (all(&v2kc_params()), all(&v2kd_params()));
            assert!((dd[0] - 6.0 * cc[0]).abs() < 1e-9, "k=1 dodge-only link x6");
        }
    }

    /// V2k-d fix (Emmett): hop-link pay in the fixed V2k-d params == hop-link pay in V2k-c for the same event (links, tilt), at
    /// several hop positions; the launched V2k-d (v2kd_hop_of_dodge_base on) paid 12 x that. A dodge-only link is unchanged by the fix.
    #[test]
    fn v2kd_fix_hop_links_pay_v2kc_hop_pay() {
        let launched = ChainDashParams { v2kd_hop_of_dodge_base: true, ..v2kd_params() };
        let six: Vec<(f64, f64, f64, bool)> = (0..7).map(|i| (if i % 2 == 0 { 15.0 } else { -16.0 }, 3.5, 0.0, false)).collect();
        let per_link = |p: &ChainDashParams, h: &[(f64, f64, f64, bool)]| -> Vec<(f64, f64)> {
            v2k_steps(p, &v2k_ticks(h), 6).iter().filter(|x| x.links != 0.0).map(|x| (x.links, x.tilt)).collect()
        };
        for hi in [1usize, 2, 3, 5] {
            let mut h = six.clone();
            h[hi].3 = true;
            let (c, d, l) = (per_link(&v2kc_params(), &h), per_link(&v2kd_params(), &h), per_link(&launched, &h));
            assert_eq!((c.len(), d.len()), (6, 6), "{c:?} {d:?}");
            assert!(c[hi - 1].0 > 0.0 && (d[hi - 1].0 - c[hi - 1].0).abs() < 1e-12, "hop link {hi}: V2k-c {:?} vs V2k-d {:?}", c[hi - 1], d[hi - 1]);
            assert!((d[hi - 1].1 - c[hi - 1].1).abs() < 1e-12, "hop link {hi} tilt");
            assert!((l[hi - 1].0 - 12.0 * c[hi - 1].0).abs() < 1e-9, "launched V2k-d hop was x12: {:?}", l[hi - 1]);
        }
        let (c, d) = (per_link(&v2kc_params(), &six), per_link(&v2kd_params(), &six));
        assert!((d[0].0 - 6.0 * c[0].0).abs() < 1e-9, "dodge-only k=1 still x6 vs V2k-c");
    }

    /// V2k-d fix (Emmett): a hop link resets the ramp counter, so the dodge-only links after it restart at k = 1 (ramp 1, 1.5, ...).
    /// Before, k was the link index incl. hops, so three dodge links, a hop, two dodge links ramped the last two as k = 5, 6.
    #[test]
    fn v2kd_fix_hop_link_resets_the_ramp() {
        let hops = [false, false, false, true, false, false]; // dash 4 = link 4 is the hop
        let six: Vec<(f64, f64, f64, bool)> = (0..7).map(|i| (if i % 2 == 0 { 15.0 } else { -16.0 }, 3.5, 0.0, i > 0 && hops[i - 1])).collect();
        let links = |p: &ChainDashParams| -> Vec<f64> { v2k_steps(p, &v2k_ticks(&six), 6).iter().filter(|x| x.links != 0.0).map(|x| x.links).collect() };
        let (c, d) = (links(&v2kc_params()), links(&v2kd_params()));
        assert_eq!((c.len(), d.len()), (6, 6), "{c:?} {d:?}");
        // links 1..3: k = 1..3 (ramp 1, 1.5, 2); link 4: hop = V2k-c hop pay; links 5, 6: k = 1, 2 again
        for (i, f) in [(0usize, 6.0), (1, 6.0 * 1.5), (2, 6.0 * 2.0), (4, 6.0), (5, 6.0 * 1.5)] {
            assert!(c[i] > 0.0 && (d[i] - f * c[i]).abs() < 1e-9, "link {}: {} -> {}, expected x{f}", i + 1, c[i], d[i]);
        }
        assert!(c[3] > 0.0 && (d[3] - c[3]).abs() < 1e-12, "hop link pays V2k-c hop pay");
    }

    /// Runs a trace (6 ticks per decision) through a fresh tracker; returns the summed acceleration-logging counters and
    /// the summed link pay.
    fn accel_run(p: &ChainDashParams, ticks: &[TickSample]) -> (ChainLog, f64) {
        let mut rw = ChainDashTracker::new(p.clone());
        rw.reset(&st(0, car(17.0, 600.0, true, false, 1.0)));
        let (mut sum, mut pay) = (ChainLog::default(), 0.0);
        for d in ticks.chunks(6) {
            pay += rw.step_v2e(&st(d.last().unwrap().tick, car(17.0, 0.0, true, false, 1.0)), &[d.to_vec()]).iter().map(|x| x.links).sum::<f64>();
            let l = rw.log;
            sum.dv_dodge_sum += l.dv_dodge_sum;
            sum.dv_dodge_n += l.dv_dodge_n;
            sum.dv_hop_sum += l.dv_hop_sum;
            sum.dv_hop_n += l.dv_hop_n;
            sum.gain_n += l.gain_n;
            sum.fast_only_n += l.fast_only_n;
            sum.hold_n += l.hold_n;
            sum.chain_entry_sum += l.chain_entry_sum;
            sum.chain_exit_sum += l.chain_exit_sum;
            sum.chain_speed_n += l.chain_speed_n;
        }
        (sum, pay)
    }

    /// Acceleration logging (2026-12-14): entry + 2 dodge-only links (+250 uu/s each from 600), ended by a later dodge:
    /// dodge dv mean 250, no hops, gain frac 1, fast-only 0, chain entry 600 -> exit 1350 (last landing). The same chain with
    /// a hopped 2nd link splits the dv by hop. A supersonic chain whose links gain only +50 at >= 2000 uu/s (escape clause)
    /// logs dv 50, gain frac 0, fast-only frac 1. Logging only: pay is unchanged by reading it.
    #[test]
    fn accel_logging_link_dv_chain_speeds_and_fast_clause() {
        let later = |mut ticks: Vec<TickSample>, sp: f64| {
            let last = ticks.last().unwrap().tick;
            ticks.extend(v2k_cycle(last + 121, sp, sp + 250.0, 2.0, 0.0, 0.0, false));
            ticks
        };
        let p = v2kd_params();
        let t = later(v2k_ticks(&[(15.0, 3.5, 0.0, false), (-16.0, 3.5, 0.0, false), (15.0, 3.5, 0.0, false)]), 1350.0);
        let (l, _) = accel_run(&p, &t);
        assert_eq!((l.dv_dodge_n, l.dv_hop_n), (2, 0), "{l:?}");
        assert!((l.dv_dodge_sum / 2.0 - 250.0).abs() < 1e-9, "{l:?}");
        assert_eq!((l.gain_n, l.fast_only_n), (2, 0));
        assert_eq!(l.chain_speed_n, 1, "{l:?}");
        assert!((l.chain_entry_sum - 600.0).abs() < 1e-9 && (l.chain_exit_sum - 1350.0).abs() < 1e-9, "{l:?}");

        let th = later(v2k_ticks(&[(15.0, 3.5, 0.0, false), (-16.0, 3.5, 0.0, false), (15.0, 3.5, 0.0, true)]), 1350.0);
        let (l, _) = accel_run(&p, &th);
        assert_eq!((l.dv_dodge_n, l.dv_hop_n), (1, 1), "{l:?}");
        assert!((l.dv_hop_sum - 250.0).abs() < 1e-9, "{l:?}");

        // supersonic upkeep: entry 1500 -> 2100 (a chain must start below v2e_chain_start_max 1600), then two links +50
        // each (2100 -> 2150 -> 2200), all >= 2000
        let mut ts_fast = Vec::new();
        for (n, (a, b)) in [(1500.0, 2100.0), (2100.0, 2150.0), (2150.0, 2200.0)].iter().enumerate() {
            ts_fast.extend(v2k_cycle(1 + 12 * n as u64, *a, *b, 2.0, 0.0, 0.0, false));
        }
        let ts_fast = later(ts_fast, 2200.0);
        let (l, _) = accel_run(&p, &ts_fast);
        assert_eq!(l.dv_dodge_n + l.dv_hop_n, 2, "{l:?}");
        assert!(((l.dv_dodge_sum + l.dv_hop_sum) / 2.0 - 50.0).abs() < 1e-9, "{l:?}");
        assert_eq!((l.gain_n, l.fast_only_n), (0, 2), "{l:?}");
        assert_eq!(l.chain_speed_n, 1);
        assert!((l.chain_entry_sum - 1500.0).abs() < 1e-9 && (l.chain_exit_sum - 2200.0).abs() < 1e-9, "{l:?}");
    }

    /// V2k-d defaults are V2k-c: ramp off, hop links as V2k-c.
    #[test]
    fn v2kd_defaults_reproduce_v2kc() {
        let d = ChainDashParams::default();
        assert!(!d.v2kd_link_ramp && !d.v2kd_hop_of_dodge_base);
        let t = v2k_ticks(&[(16.0, 3.5, 10.0, false), (-16.0, 3.5, 10.0, false), (16.0, 3.5, 10.0, true), (-16.0, 3.5, 10.0, false)]);
        assert_eq!(v2k_steps(&v2kc_params(), &t, 6), v2k_steps(&ChainDashParams { v2kd_link_ramp: false, v2kd_hop_of_dodge_base: false, ..v2kc_params() }, &t, 6));
    }

    /// V2k-d logging: an entry + 2 dodge-only links, then a later dodge ends that chain (2 links) and starts a new one (0 links); the
    /// settled links are k = 1 and k = 2, and the mean ramp is (1 + 1.5) / 2 = 1.25. Logging only: the pay is the ramp's.
    #[test]
    fn v2kd_chain_logging_counts_links_per_chain_and_link_index() {
        let mut ticks = v2k_ticks(&[(15.0, 3.5, 0.0, false), (-16.0, 3.5, 0.0, false), (15.0, 3.5, 0.0, false)]);
        let last = ticks.last().unwrap().tick;
        // shortcut: floor ticks built by hand carry no floor-wheel count, so the last landing is not recorded and the 0.30 s timeout
        // cannot fire; a later dodge (1 s after, well past the 0.60 s re-press window) ends the chain instead.
        ticks.extend(v2k_cycle(last + 121, 1350.0, 1600.0, 2.0, 0.0, 0.0, false));
        for i in 1..=0u64 {
            ticks.push(TickSample { tick: last + i, on_ground: true, on_floor: true, floor_pose: true, hspeed: 1350.0, forward_speed: 1350.0, pos_z: 17.0, up_z: 1.0, has_flipped: true, flip_time: 1.0, ..TickSample::default() });
        }
        let mut rw = ChainDashTracker::new(v2kd_params());
        rw.reset(&st(0, car(17.0, 600.0, true, false, 1.0)));
        let (mut ended, mut links, mut hist, mut ramp, mut n) = (0u32, 0u32, [0u32; 5], 0.0, 0u32);
        for d in ticks.chunks(6) {
            rw.step_v2e(&st(d.last().unwrap().tick, car(17.0, 0.0, true, false, 1.0)), &[d.to_vec()]);
            ended += rw.log.chains_ended;
            links += rw.log.chain_links_ended;
            for i in 0..5 {
                hist[i] += rw.log.link_k[i];
            }
            ramp += rw.log.ramp_sum;
            n += rw.log.ramp_n;
        }
        assert_eq!((ended, links), (2, 2), "the 2-link chain and the later 0-link chain");
        assert_eq!(hist, [1, 1, 0, 0, 0]);
        assert_eq!(n, 2);
        assert!((ramp / f64::from(n) - 1.25).abs() < 1e-12);
    }
    /// V2k-e params (v2ke_ts4.toml): V2k-d fixed + dodge-only link base 2.5, ramp 1 + 0.25 (k-1) capped 2x, links paid only on dv_xy >= 200.
    fn v2ke_params() -> ChainDashParams {
        ChainDashParams {
            v2kc_dodge_link_mult: 2.5,
            v2kd_link_ramp_step: 0.25,
            v2kd_link_ramp_cap: 2.0,
            v2ke_link_gain_only: true,
            v2ke_share_cap: 0.02,
            ..v2kd_params()
        }
    }

    /// V2k-e rev 4 params as staged (v2ke_ts4.toml): rev 3 + deferred entry pay, flip-cancel guard, quick re-dodge x1.5 / 20 / 40 ticks.
    fn v2ke4_params() -> ChainDashParams {
        ChainDashParams {
            v2ke_defer_entry_pay: true,
            v2ke_cancel_guard: true,
            v2ke_quick_mult: 1.5,
            v2ke_quick_full_ticks: 20.0,
            v2ke_quick_zero_ticks: 40.0,
            ..v2ke_params()
        }
    }

    /// Runs a trace through a fresh tracker, 6 ticks per decision, the decision-end car's queued pitch = `pitch(decision)`. Returns the
    /// per-decision pay and the summed log counts (entry pays released, dropped; quick mult sum, count).
    fn v2ke4_steps(p: &ChainDashParams, ticks: &[TickSample], pitch: &dyn Fn(usize) -> f64) -> (Vec<V2ePay>, u32, u32, f64, u32) {
        let mut rw = ChainDashTracker::new(p.clone());
        rw.reset(&st(0, car(17.0, 600.0, true, false, 1.0)));
        let (mut pays, mut rel, mut drop, mut qs, mut qn) = (Vec::new(), 0, 0, 0.0, 0);
        for (k, d) in ticks.chunks(6).enumerate() {
            let c = CarView { pitch_choice: pitch(k), ..car(17.0, 0.0, true, false, 1.0) };
            pays.extend(rw.step_v2e(&st(d.last().unwrap().tick, c), &[d.to_vec()]));
            rel += rw.log.entry_released_n;
            drop += rw.log.entry_dropped_n;
            qs += rw.log.quick_sum;
            qn += rw.log.quick_n;
        }
        (pays, rel, drop, qs, qn)
    }

    /// Ground ticks (floor, 4 wheels) after `t`'s last tick at speed `sp` (lets the 0.3 s link window run out).
    fn v2ke4_idle(t: &mut Vec<TickSample>, n: u64, sp: f64) {
        let last = t.last().unwrap().tick;
        t.extend((last + 1..=last + n).map(|k| pose(TickSample { on_ground: true, ..ts(k, false, false, 1.0, sp, true) }, 17.0, 0.95)));
    }

    /// V2k-e rev 4 defaults are rev 3: no deferral, no cancel guard, quick x1; a reversed pitch every other decision then changes nothing.
    #[test]
    fn v2ke_rev4_defaults_off_identical() {
        let d = ChainDashParams::default();
        assert!(!d.v2ke_defer_entry_pay && !d.v2ke_cancel_guard && d.v2ke_quick_mult == 1.0);
        assert_eq!((d.v2ke_quick_full_ticks, d.v2ke_quick_zero_ticks, d.v2ke_quick(5), d.v2ke_ramp_quick(1.25, 1.0)), (20.0, 40.0, 1.0, 1.25));
        let t = v2k_ticks(&[(16.0, 3.5, 10.0, false), (-16.0, 3.5, 10.0, false), (16.0, 3.5, 10.0, true), (-16.0, 3.5, 10.0, false)]);
        let flip = |k: usize| if k % 2 == 0 { -1.0 } else { 1.0 };
        assert_eq!(v2ke4_steps(&v2ke_params(), &t, &flip).0, v2k_steps(&v2ke_params(), &t, 6));
    }

    /// V2k-e rev 4 deferral: a Titan-pose entry that never links pays 0 entry pay (wavedash 0, entry tilt 0; its tilt pose is still
    /// counted) and is logged as dropped when the link window runs out; rev 3 paid both at once.
    #[test]
    fn v2ke_defer_entry_without_link_pays_nothing() {
        let mut t = v2k_ticks(&[(16.0, 3.5, 10.0, false)]);
        v2ke4_idle(&mut t, 60, 850.0);
        let rev3 = v2k_sum(&v2k_steps(&v2ke_params(), &t, 6));
        assert!(rev3.wavedash > 0.0 && rev3.entry_tilt > 0.0, "{rev3:?}");
        let (p, rel, drop, ..) = v2ke4_steps(&v2ke4_params(), &t, &|_| 0.0);
        let s = v2k_sum(&p);
        assert_eq!((s.wavedash, s.entry_tilt, s.links), (0.0, 0.0, 0.0), "{s:?}");
        assert_eq!((s.entry_tilt_n, rel, drop), (1, 0, 1), "pose counted, pay dropped at the timeout");
    }

    /// V2k-e rev 4 deferral: entry + 2 paid links pays the full rev 3 entry pay (wavedash + entry tilt) exactly once, on the settle step of
    /// the first paid link (rev 3 paid it at the entry's touchdown); links unchanged (quick off here).
    #[test]
    fn v2ke_defer_entry_paid_once_on_first_paid_link() {
        let t = v2k_ticks(&[(16.0, 3.5, 10.0, false), (-16.0, 3.5, 10.0, false), (16.0, 3.5, 10.0, false)]);
        let defer = ChainDashParams { v2ke_defer_entry_pay: true, ..v2ke_params() };
        let rev3 = v2k_steps(&v2ke_params(), &t, 6);
        let (p, rel, drop, ..) = v2ke4_steps(&defer, &t, &|_| 0.0);
        let (a, b) = (v2k_sum(&rev3), v2k_sum(&p));
        assert!(a.wavedash > 0.0 && a.entry_tilt > 0.0 && a.links > 0.0, "{a:?}");
        for (what, x, y) in [("wavedash", a.wavedash, b.wavedash), ("entry tilt", a.entry_tilt, b.entry_tilt), ("links", a.links, b.links)] {
            assert!((x - y).abs() < 1e-12, "{what}: {x} vs {y}");
        }
        let k = p.iter().position(|x| x.links > 0.0).expect("a paid link");
        assert!((p[k].wavedash - a.wavedash).abs() < 1e-12 && (p[k].entry_tilt - a.entry_tilt).abs() < 1e-12, "{:?}", p[k]);
        assert_eq!(p.iter().filter(|x| x.wavedash != 0.0 || x.entry_tilt != 0.0).count(), 1, "paid once");
        assert!(rev3.iter().position(|x| x.wavedash > 0.0).unwrap() < k, "rev 3 paid it at the entry touchdown");
        assert_eq!((rel, drop), (1, 0));
    }

    /// V2k-e rev 4 deferral: an escape-clause link (+50 at >= 2000 uu/s, unpaid under the gain rule) does not release the held entry
    /// pay; the chain times out and drops it, and the later 2150 uu/s wavedash opens no chain (>= v2e_chain_start_max) so it is dropped
    /// at once. Rev 3 paid both wavedashes.
    #[test]
    fn v2ke_defer_unpaid_fast_clause_link_does_not_release() {
        let t = v2ke_trace(&[(1500.0, 2100.0, false), (2100.0, 2150.0, false)]);
        assert!(v2k_sum(&v2k_steps(&v2ke_params(), &t, 6)).wavedash > 0.0);
        let (p, rel, drop, ..) = v2ke4_steps(&v2ke4_params(), &t, &|_| 0.0);
        let s = v2k_sum(&p);
        assert_eq!((s.wavedash, s.entry_tilt, s.links, s.link_n), (0.0, 0.0, 0.0, 1), "{s:?}");
        assert_eq!((rel, drop), (0, 2));
    }

    /// V2k-e rev 5: like `v2ke4_steps` (pitch 0) but returns the per-decision pay, the summed |held| entry pay released / dropped and
    /// the chain starts.
    fn v2ke5_steps(p: &ChainDashParams, ticks: &[TickSample]) -> (Vec<V2ePay>, f64, f64, u32) {
        let mut rw = ChainDashTracker::new(p.clone());
        rw.reset(&st(0, car(17.0, 600.0, true, false, 1.0)));
        let (mut pays, mut rel, mut drop, mut starts) = (Vec::new(), 0.0, 0.0, 0);
        for d in ticks.chunks(6) {
            pays.extend(rw.step_v2e(&st(d.last().unwrap().tick, car(17.0, 0.0, true, false, 1.0)), &[d.to_vec()]));
            rel += rw.log.entry_held_released;
            drop += rw.log.entry_held_dropped;
            starts += rw.log.chain_start_n;
        }
        (pays, rel, drop, starts)
    }

    fn v2ke5_params(frac: f64) -> ChainDashParams {
        ChainDashParams { v2ke_entry_pay_now_frac: frac, ..v2ke4_params() }
    }

    fn close(x: f64, y: f64) -> bool {
        (x - y).abs() < 1e-12
    }

    /// V2k-e rev 5: a chain start pays 30% of its whole entry pay (wavedash + entry tilt) before its first paid link and the held 70% on
    /// that link's settle step, nothing after; the total is the rev 3 entry pay; the held 70% is logged as released, nothing dropped.
    #[test]
    fn v2ke5_entry_30_now_70_on_first_paid_link() {
        let t = v2k_ticks(&[(16.0, 3.5, 10.0, false), (-16.0, 3.5, 10.0, false), (16.0, 3.5, 10.0, false)]);
        let a = v2k_sum(&v2k_steps(&v2ke_params(), &t, 6));
        assert!(a.wavedash > 0.0 && a.entry_tilt > 0.0, "{a:?}");
        // quick re-dodge off (v2ke_params base) so the links match rev 3; the entry pay is unaffected by it
        let p5 = ChainDashParams { v2ke_defer_entry_pay: true, v2ke_entry_pay_now_frac: 0.3, ..v2ke_params() };
        let (p, rel, drop, starts) = v2ke5_steps(&p5, &t);
        let k = p.iter().position(|x| x.links > 0.0).expect("a paid link");
        let (before, after) = (v2k_sum(&p[..k]), v2k_sum(&p[k + 1..]));
        assert!(close(before.wavedash, 0.3 * a.wavedash) && close(before.entry_tilt, 0.3 * a.entry_tilt), "{before:?} vs {a:?}");
        assert!(close(p[k].wavedash, 0.7 * a.wavedash) && close(p[k].entry_tilt, 0.7 * a.entry_tilt), "{:?}", p[k]);
        assert_eq!((after.wavedash, after.entry_tilt), (0.0, 0.0));
        let s = v2k_sum(&p);
        assert!(close(s.wavedash, a.wavedash) && close(s.entry_tilt, a.entry_tilt) && close(s.links, a.links), "{s:?}");
        assert!(close(rel, 0.7 * (a.wavedash + a.entry_tilt)) && drop == 0.0 && starts == 1, "{rel} {drop} {starts}");
    }

    /// V2k-e rev 5: a start that never links pays exactly 30% of the rev 3 entry pay (wavedash and entry tilt), and only the held 70% is
    /// logged as dropped (deferred-dropped frac = 1).
    #[test]
    fn v2ke5_start_without_link_pays_exactly_30() {
        let mut t = v2k_ticks(&[(16.0, 3.5, 10.0, false)]);
        v2ke4_idle(&mut t, 60, 850.0);
        let a = v2k_sum(&v2k_steps(&v2ke_params(), &t, 6));
        assert!(a.wavedash > 0.0 && a.entry_tilt > 0.0, "{a:?}");
        let (p, rel, drop, starts) = v2ke5_steps(&v2ke5_params(0.3), &t);
        let s = v2k_sum(&p);
        assert!(close(s.wavedash, 0.3 * a.wavedash) && close(s.entry_tilt, 0.3 * a.entry_tilt) && s.links == 0.0, "{s:?} vs {a:?}");
        assert!(rel == 0.0 && close(drop, 0.7 * (a.wavedash + a.entry_tilt)) && starts == 1, "{rel} {drop} {starts}");
    }

    /// V2k-e rev 5: frac 0 (the default) is rev 4 bit for bit on the rev 4 traces (no link, paid links, unpaid fast-clause link; the rev 4
    /// tests above pin rev 4's pays and run at this default); with the deferral off the frac changes nothing (rev 3).
    #[test]
    fn v2ke5_frac0_is_rev4_and_ignored_without_defer() {
        assert_eq!((ChainDashParams::default().v2ke_entry_pay_now_frac, v2ke4_params().v2ke_entry_pay_now_frac), (0.0, 0.0));
        let mut no_link = v2k_ticks(&[(16.0, 3.5, 10.0, false)]);
        v2ke4_idle(&mut no_link, 60, 850.0);
        let linked = v2k_ticks(&[(16.0, 3.5, 10.0, false), (-16.0, 3.5, 10.0, false), (16.0, 3.5, 10.0, false)]);
        let fast = v2ke_trace(&[(1500.0, 2100.0, false), (2100.0, 2150.0, false)]);
        for t in [&no_link, &linked, &fast] {
            assert_eq!(v2ke5_steps(&v2ke5_params(0.0), t).0, v2ke4_steps(&v2ke4_params(), t, &|_| 0.0).0);
            let off = ChainDashParams { v2ke_entry_pay_now_frac: 0.3, ..v2ke_params() };
            assert_eq!(v2k_steps(&off, t, 6), v2k_steps(&v2ke_params(), t, 6));
        }
        // rev 4 held everything: the no-link start drops (and the linked one releases) its whole entry pay
        let a = v2k_sum(&v2k_steps(&v2ke_params(), &no_link, 6));
        let (_, rel, drop, _) = v2ke5_steps(&v2ke5_params(0.0), &no_link);
        assert!(rel == 0.0 && close(drop, a.wavedash + a.entry_tilt), "{drop}");
    }

    /// V2k-e rev 4 quick re-dodge: x1.5 up to 20 ticks after the touchdown, 1.25 at 30, x1 from 40; ramp x quick capped at 2. The v2k
    /// cycles dodge 5 ticks after each touchdown: every paid dodge-only link (and its tilt / alt) pays min(ramp x 1.5, 2) / ramp x its
    /// rev 3 pay; unpaid (escape-clause) links stay 0; the logged mean is 1.5.
    #[test]
    fn v2ke_quick_redodge_mult() {
        let q = ChainDashParams { v2ke_quick_mult: 1.5, ..v2ke_params() };
        for (g, m) in [(0, 1.5), (8, 1.5), (20, 1.5), (30, 1.25), (40, 1.0), (60, 1.0)] {
            assert!((q.v2ke_quick(g) - m).abs() < 1e-12, "gap {g}: {}", q.v2ke_quick(g));
        }
        assert_eq!((q.v2ke_ramp_quick(1.0, 1.5), q.v2ke_ramp_quick(1.25, 1.5), q.v2ke_ramp_quick(1.75, 1.5), q.v2ke_ramp_quick(2.0, 1.0)), (1.5, 1.875, 2.0, 2.0));
        let six: Vec<(f64, f64, f64, bool)> = (0..7).map(|i| (if i % 2 == 0 { 15.0 } else { -16.0 }, 3.5, 0.0, false)).collect();
        let per_link = |p: &ChainDashParams| -> Vec<(f64, f64, f64)> {
            v2k_steps(p, &v2k_ticks(&six), 6).iter().filter(|x| x.links != 0.0).map(|x| (x.links, x.tilt, x.alt)).collect()
        };
        let (e, f) = (per_link(&v2ke_params()), per_link(&q));
        assert_eq!((e.len(), f.len()), (6, 6));
        for (k, r) in [1.0f64, 1.25, 1.5, 1.75, 2.0, 2.0].iter().enumerate() {
            let m = (r * 1.5).min(2.0) / r;
            for (what, a, b) in [("links", e[k].0, f[k].0), ("tilt", e[k].1, f[k].1), ("alt", e[k].2, f[k].2)] {
                assert!((b - m * a).abs() < 1e-9, "link {} {what}: {a} -> {b}, expected x{m}", k + 1);
            }
        }
        let fast = v2ke_trace(&[(1500.0, 2100.0, false), (2100.0, 2150.0, false), (2150.0, 2200.0, false)]);
        assert_eq!(v2k_sum(&v2k_steps(&q, &fast, 6)).links, 0.0, "unpaid links stay 0");
        let (_, _, _, qs, qn) = v2ke4_steps(&q, &v2k_ticks(&six), &|_| 0.0);
        assert!(qn == 6 && (qs / f64::from(qn) - 1.5).abs() < 1e-12, "{qs} {qn}");
    }

    /// V2k-e rev 4 flip-cancel guard: dash 1 is pressed with pitch -1 (forward / diagonal) and the next decision, still before its
    /// touchdown, pulls pitch +1 (a flip cancel, the speedflip input): with the guard it is no entry (no wavedash, its chain ends), so
    /// dash 2 is a new entry and the 3-dash chain has 1 link instead of 2. Without the guard the cancelled dash counted (the V2k-d hole: the
    /// tracker only read wheels / z / up.z / speed). A held -1 or a pure side dodge (pitch 0 at the press) is never flagged.
    #[test]
    fn v2ke_flip_cancelled_dodge_is_never_an_entry() {
        let t = v2k_ticks(&[(2.0, 0.0, 0.0, false); 3]);
        let guard = ChainDashParams { v2ke_cancel_guard: true, ..v2ke_params() };
        let cancel = |k: usize| if k == 1 { 1.0 } else { -1.0 };
        let (held, _, _, _, _) = v2ke4_steps(&guard, &t, &|_| -1.0);
        let (canc, _, _, _, _) = v2ke4_steps(&guard, &t, &cancel);
        let (off, _, _, _, _) = v2ke4_steps(&v2ke_params(), &t, &cancel);
        let (side, _, _, _, _) = v2ke4_steps(&guard, &t, &|k| if k == 1 { 1.0 } else { 0.0 });
        let (h, c) = (v2k_sum(&held), v2k_sum(&canc));
        assert!(held[1].wavedash > 0.0 && h.link_n == 2, "{h:?}");
        assert_eq!(canc[1].wavedash, 0.0, "the cancelled dash pays no entry: {:?}", canc[1]);
        assert_eq!(c.link_n, 1, "dash 2 starts a new chain, only dash 3 links: {c:?}");
        assert_eq!(off, held, "guard off: the cancelled dash counts as before");
        assert_eq!(side, held, "a side dodge has no pitch torque to cancel");
        assert!(v2ke_cancelled(-1.0, 1.0) && v2ke_cancelled(0.7, -0.5) && !v2ke_cancelled(-1.0, -1.0) && !v2ke_cancelled(0.0, 1.0) && !v2ke_cancelled(-1.0, 0.4));
    }

    /// Barrel roll (a re-jump off the entry's touchdown, then a side dodge popping to z 60): the hop dodge registers as a hop link but its
    /// touchdown fails the V2j z <= 40 guard, so it pays nothing and ends the chain (with rev 4 the held entry pay is dropped too); alone it
    /// is no entry either. Existing guards cover it. The low version (peak z 35, upright) passes them as a hop link at the V2k-c hop pay
    /// (0.1 x the unscaled base): the trace has no dodge direction, so a low side hop-dash is not told apart from a forward one.
    #[test]
    fn v2ke_barrel_roll_after_rejump_pays_nothing() {
        let hop = |k: u64, a: f64, b: f64, peak: f64| {
            let mut v = v2j_cycle(k, a, b, peak, 17.0, 0.95);
            v[0].is_jumping = true;
            v
        };
        let mut t = v2j_cycle(1, 600.0, 850.0, 30.0, 17.0, 0.95);
        t.extend(hop(13, 850.0, 1100.0, 60.0));
        let (p, rel, drop, ..) = v2ke4_steps(&v2ke4_params(), &t, &|_| 0.0);
        let s = v2k_sum(&p);
        assert_eq!((s.links, s.wavedash, s.entry_tilt, s.link_n, s.hop_links, rel, drop), (0.0, 0.0, 0.0, 1, 1, 0, 1), "{s:?}");
        assert_eq!(v2k_sum(&v2k_steps(&v2ke_params(), &hop(1, 850.0, 1100.0, 60.0), 6)).wavedash, 0.0, "no entry alone");
        let mut low = v2j_cycle(1, 600.0, 850.0, 30.0, 17.0, 0.95);
        low.extend(hop(13, 850.0, 1100.0, 35.0));
        let mut flat = v2j_cycle(1, 600.0, 850.0, 30.0, 17.0, 0.95);
        flat.extend(v2j_cycle(13, 850.0, 1100.0, 35.0, 17.0, 0.95));
        let (l, f) = (v2k_sum(&v2k_steps(&v2ke_params(), &low, 6)), v2k_sum(&v2k_steps(&v2ke_params(), &flat, 6)));
        assert!(l.hop_links == 1 && l.links > 0.0 && l.links < f.links, "{l:?} {f:?}");
    }

    /// V2k-e rev 4 drill spawn: an armed seed (rocked onto 2 wheels at 1000 uu/s) settles onto 4 wheels without ending its chain, and
    /// its first dodge 3 ticks after the spawn is link 1: +250 pays (x1.5 quick), nothing held is released; +100 is not paid; without
    /// the arming the same dash is only an entry (no link).
    #[test]
    fn v2ke_drill_seed_next_dodge_is_a_paid_link() {
        let run = |arm: bool, gain: f64| -> (V2ePay, f64) {
            let p = v2ke4_params();
            let mut rw = ChainDashTracker::new(p);
            let s0 = st(0, car(17.0, 1000.0, true, false, 1.0));
            rw.reset(&s0);
            if arm {
                rw.arm_seed(0, &s0);
            }
            let rocked = TickSample { on_ground: false, on_floor: false, floor_wheels: 2, ..ts(1, false, false, 1.0, 1000.0, true) };
            let mut t = vec![pose(rocked, 28.0, 0.95)];
            t.extend(v2j_cycle(2, 1000.0, 1000.0 + gain, 30.0, 17.0, 0.95));
            v2ke4_idle(&mut t, 20, 1000.0 + gain);
            let mut sum = V2ePay::default();
            let mut quick = 0.0;
            for d in t.chunks(6) {
                for x in rw.step_v2e(&st(d.last().unwrap().tick, car(17.0, 0.0, true, false, 1.0)), &[d.to_vec()]) {
                    sum.links += x.links;
                    sum.wavedash += x.wavedash;
                    sum.link_n += x.link_n;
                }
                quick += rw.log.quick_sum;
            }
            (sum, quick)
        };
        let (paid, quick) = run(true, 250.0);
        assert!(paid.links > 0.0 && paid.link_n == 1 && paid.wavedash == 0.0 && quick == 1.5, "{paid:?} {quick}");
        let (small, _) = run(true, 100.0);
        assert!(small.links == 0.0 && small.link_n == 1, "{small:?}");
        let (unarmed, _) = run(false, 250.0);
        assert!(unarmed.links == 0.0 && unarmed.link_n == 0, "{unarmed:?}");
    }

    /// V2k-e rev 6: the armed drill seed's link 1 (+250, x1.5 quick) with `v2ke_drill_link_mult` 2.0 pays exactly 2x rev 5's link base,
    /// link tilt and alternating pay (entry pay unchanged); the same param leaves a normal-play chain (no arming) exactly as rev 5; the
    /// default is 1.0 and an explicit 1.0 is rev 5 bit for bit; a reset after the drill clears it.
    #[test]
    fn v2ke_drill_link_mult_only_in_drill() {
        let rev5 = v2ke4_params();
        let x2 = ChainDashParams { v2ke_drill_link_mult: 2.0, ..rev5.clone() };
        assert_eq!(ChainDashParams::default().v2ke_drill_link_mult, 1.0);
        let drill = |p: &ChainDashParams| -> Vec<V2ePay> {
            let mut rw = ChainDashTracker::new(p.clone());
            let s0 = st(0, car(17.0, 1000.0, true, false, 1.0));
            rw.reset(&s0);
            rw.arm_seed(0, &s0);
            let rocked = TickSample { on_ground: false, on_floor: false, floor_wheels: 2, ..ts(1, false, false, 1.0, 1000.0, true) };
            let mut t = vec![pose(rocked, 28.0, 0.95)];
            t.extend(v2j_cycle(2, 1000.0, 1250.0, 30.0, 17.0, 0.95));
            v2ke4_idle(&mut t, 20, 1250.0);
            t.chunks(6).flat_map(|d| rw.step_v2e(&st(d.last().unwrap().tick, car(17.0, 0.0, true, false, 1.0)), &[d.to_vec()])).collect()
        };
        let (a, b) = (v2k_sum(&drill(&rev5)), v2k_sum(&drill(&x2)));
        assert!(a.links > 0.0 && a.link_n == 1, "{a:?}");
        assert!((b.links - 2.0 * a.links).abs() < 1e-12 && (b.tilt - 2.0 * a.tilt).abs() < 1e-12 && (b.alt - 2.0 * a.alt).abs() < 1e-12, "{a:?} {b:?}");
        assert_eq!((b.wavedash, b.entry_tilt, b.link_n), (a.wavedash, a.entry_tilt, a.link_n));
        assert_eq!(drill(&ChainDashParams { v2ke_drill_link_mult: 1.0, ..rev5.clone() }), drill(&rev5));
        // normal play: entry + 3 links, no arming
        let t = v2k_ticks(&[(16.0, 3.5, 10.0, false), (-16.0, 3.5, 10.0, false), (16.0, 3.5, 10.0, false), (-16.0, 3.5, 10.0, false)]);
        let n5 = v2k_steps(&rev5, &t, 6);
        assert!(v2k_sum(&n5).links > 0.0);
        assert_eq!(v2k_steps(&x2, &t, 6), n5, "normal play unchanged");
        // a reset (next episode) clears the drill flag
        let mut rw = ChainDashTracker::new(x2.clone());
        let s0 = st(0, car(17.0, 600.0, true, false, 1.0));
        rw.reset(&s0);
        rw.arm_seed(0, &s0);
        assert!(rw.drill);
        rw.reset(&s0);
        assert!(!rw.drill);
    }

    /// V2k-e defaults are V2k-d: gain rule, hold tier and share limiter all off; the hold tier's gates default to 2000 uu/s / cos 60 deg.
    #[test]
    fn v2ke_defaults_are_off() {
        let d = ChainDashParams::default();
        assert!(!d.v2ke_link_gain_only && d.v2ke_hold_link_mult == 0.0 && d.v2ke_share_cap == 0.0);
        assert_eq!((d.v2ke_hold_min_speed, d.v2ke_hold_min_cos), (2000.0, 0.5));
        assert!((d.v2ke_hold_min_cos - 60f64.to_radians().cos()).abs() < 1e-12);
        let t = v2k_ticks(&[(16.0, 3.5, 10.0, false), (-16.0, 3.5, 10.0, false), (16.0, 3.5, 10.0, true), (-16.0, 3.5, 10.0, false)]);
        let off = ChainDashParams { v2ke_link_gain_only: false, v2ke_hold_link_mult: 0.0, v2ke_share_cap: 0.0, ..v2kd_params() };
        assert_eq!(v2k_steps(&v2kd_params(), &t, 6), v2k_steps(&off, &t, 6));
    }

    /// V2k-e: entry + 6 dodge-only links (+250 each, all real gains): link k pays 2.5/2 x (1 + 0.25 (k-1), cap 2) x its V2k-c pay (tilt / alt
    /// likewise); the entry is unchanged.
    #[test]
    fn v2ke_links_base_2p5_ramp_quarter_cap_2() {
        assert_eq!((1..=6).map(|k| v2ke_params().v2kd_ramp(k)).collect::<Vec<_>>(), vec![1.0, 1.25, 1.5, 1.75, 2.0, 2.0]);
        let six: Vec<(f64, f64, f64, bool)> = (0..7).map(|i| (if i % 2 == 0 { 15.0 } else { -16.0 }, 3.5, 0.0, false)).collect();
        let per_link = |p: &ChainDashParams| -> Vec<(f64, f64, f64)> {
            v2k_steps(p, &v2k_ticks(&six), 6).iter().filter(|x| x.links != 0.0).map(|x| (x.links, x.tilt, x.alt)).collect()
        };
        let (c, e) = (per_link(&v2kc_params()), per_link(&v2ke_params()));
        assert_eq!((c.len(), e.len()), (6, 6), "{c:?} {e:?}");
        for (k, r) in [1.0, 1.25, 1.5, 1.75, 2.0, 2.0].iter().enumerate() {
            let f = 1.25 * r; // base 2.5 / V2k-c 2.0, times the ramp
            for (what, a, b) in [("links", c[k].0, e[k].0), ("tilt", c[k].1, e[k].1), ("alt", c[k].2, e[k].2)] {
                assert!((b - f * a).abs() < 1e-9, "link {} {what}: {a} -> {b}, expected x{f}", k + 1);
            }
        }
        let (cw, ew) = (v2k_run(&v2kc_params(), &six), v2k_run(&v2ke_params(), &six));
        assert!((cw.wavedash - ew.wavedash).abs() < 1e-12 && (cw.entry_tilt - ew.entry_tilt).abs() < 1e-12, "entry unchanged");
    }

    /// Cycles (a -> b) from tick 1, 12 ticks each, then a later dodge that ends the chain.
    fn v2ke_trace(cycles: &[(f64, f64, bool)]) -> Vec<TickSample> {
        let mut t = Vec::new();
        for (n, &(a, b, hop)) in cycles.iter().enumerate() {
            t.extend(v2k_cycle(1 + 12 * n as u64, a, b, 2.0, 0.0, 0.0, hop));
        }
        let (last, sp) = (t.last().unwrap().tick, cycles.last().unwrap().1);
        t.extend(v2k_cycle(last + 121, sp, sp + 250.0, 2.0, 0.0, 0.0, false));
        t
    }

    /// v2k_steps with the decision-end car moving at vy (+ = toward the ball at +y, - = away).
    fn v2ke_steps(p: &ChainDashParams, ticks: &[TickSample], vy: f64) -> Vec<V2ePay> {
        v2ke_steps_team(p, ticks, vy, 0)
    }

    /// [`v2ke_steps`] for a car on `team` (0 blue defends y -5120, 1 orange defends +5120); the ball sits at y +3000.
    fn v2ke_steps_team(p: &ChainDashParams, ticks: &[TickSample], vy: f64, team: u8) -> Vec<V2ePay> {
        let mut rw = ChainDashTracker::new(p.clone());
        rw.reset(&st(0, CarView { team, ..car(17.0, 600.0, true, false, 1.0) }));
        ticks
            .chunks(6)
            .flat_map(|d| rw.step_v2e(&st(d.last().unwrap().tick, CarView { team, ..car(17.0, vy, true, false, 1.0) }), &[d.to_vec()]))
            .collect()
    }

    /// V2k-e: a supersonic-upkeep chain (links +50 at >= 2000 uu/s, escape clause only) pays links in V2k-d and nothing in V2k-e (no base,
    /// tilt or alt); the acceleration logging still sees both links as fast-clause-only.
    #[test]
    fn v2ke_fast_clause_links_pay_nothing_logging_kept() {
        let t = v2ke_trace(&[(1500.0, 2100.0, false), (2100.0, 2150.0, false), (2150.0, 2200.0, false)]);
        let d = v2k_sum(&v2k_steps(&v2kd_params(), &t, 6));
        let e = v2k_sum(&v2k_steps(&v2ke_params(), &t, 6));
        assert!(d.links > 0.0, "{d:?}");
        assert_eq!((e.links, e.tilt, e.alt), (0.0, 0.0, 0.0), "{e:?}");
        assert!((d.wavedash - e.wavedash).abs() < 1e-12, "entry unchanged");
        let (l, pay) = accel_run(&v2ke_params(), &t);
        assert_eq!((l.dv_dodge_n, l.gain_n, l.fast_only_n, l.hold_n), (2, 0, 2, 0), "{l:?}");
        assert_eq!(pay, 0.0);
    }

    /// V2k-e: entry 1500 -> 1750, link 1 +250 (paid, k 1), link 2 +50 at 2050 (escape clause: unpaid, no ramp step, no V2f flat bonus),
    /// link 3 +200 (paid as k 2 = x1.25, not k 3). Its credited +50 is never paid later: link 3 pays exactly its own +200 increment.
    #[test]
    fn v2ke_unpaid_link_no_ramp_step_no_flat_bonus() {
        let t = v2ke_trace(&[(1500.0, 1750.0, false), (1750.0, 2000.0, false), (2000.0, 2050.0, false), (2050.0, 2250.0, false)]);
        let links = |p: &ChainDashParams| -> Vec<f64> { v2k_steps(p, &t, 6).iter().map(|x| x.links).filter(|x| *x != 0.0).collect() };
        let (c, e) = (links(&v2kc_params()), links(&v2ke_params()));
        assert_eq!((c.len(), e.len()), (3, 2), "{c:?} {e:?}");
        assert!((e[0] - 1.25 * c[0]).abs() < 1e-9, "k 1: {c:?} {e:?}");
        assert!((e[1] - 1.25 * 1.25 * c[2]).abs() < 1e-9, "link 3 is k 2: {c:?} {e:?}");
        // V2f flat 2nd+ link bonus: paid on the +50 link 2 in V2k-c (gain >= v2f_link_min_gain 50), not in V2k-e
        let flat = |p: &ChainDashParams| ChainDashParams { v2f_link_bonus: 1.0, v2f_link_bonus_cap: 6.0, ..p.clone() };
        let (cf, ef) = (links(&flat(&v2kc_params())), links(&flat(&v2ke_params())));
        assert!((cf[1] - c[1] - 1.0).abs() < 1e-9, "V2k-c link 2 gets the flat bonus: {cf:?}");
        assert_eq!(ef.len(), 2, "V2k-e link 2 still pays nothing: {ef:?}");
        assert!((ef[1] - e[1] - 1.0).abs() < 1e-9, "the paid link 3 gets its flat bonus: {ef:?}");
    }

    /// V2k-e hold tier: the predicate needs the tier on, start >= 2000, no speed loss and heading cos >= 0.5 (60 deg, ball or own net).
    #[test]
    fn v2ke_hold_predicate() {
        let on = ChainDashParams { v2ke_hold_link_mult: 0.25, ..v2ke_params() };
        assert!(on.v2ke_hold_ok(2000.0, 0.0, 0.5) && on.v2ke_hold_ok(2100.0, 150.0, 1.0));
        assert!(!on.v2ke_hold_ok(1999.0, 50.0, 1.0), "start below 2000");
        assert!(!on.v2ke_hold_ok(2100.0, -1.0, 1.0), "speed loss");
        assert!(!on.v2ke_hold_ok(2100.0, 50.0, 0.4999), "heading wider than 60 deg");
        assert!(!on.v2ke_hold_ok(2100.0, 50.0, -1.0), "away from the ball and own net");
        assert!(!v2ke_params().v2ke_hold_ok(2100.0, 50.0, 1.0), "off by default");
    }

    /// Car at the origin with horizontal velocity at `deg` (from +x), ball at `ball` (x, y), on `team`.
    fn hold_cos_at(team: u8, deg: f64, ball: (f64, f64)) -> f64 {
        let (sn, cs) = deg.to_radians().sin_cos();
        let c = CarView { team, pos: DVec3::new(0.0, 0.0, 17.0), vel: DVec3::new(2100.0 * cs, 2100.0 * sn, 0.0), ..car(17.0, 0.0, true, false, 1.0) };
        let s = StateView { ball: BallView { pos: DVec3::new(ball.0, ball.1, 93.0), ..BallView::default() }, ..st(0, c.clone()) };
        v2ke_hold_cos(&c, &s)
    }

    /// V2k-e hold heading (ball OR own net within 60 deg): blue defends y -5120, orange y +5120.
    #[test]
    fn v2ke_hold_cos_ball_or_own_net() {
        let on = ChainDashParams { v2ke_hold_link_mult: 0.25, ..v2ke_params() };
        let pass = |cos: f64| on.v2ke_hold_ok(2100.0, 50.0, cos);
        // blue heading -y at its own net with the ball behind (+y)
        let c = hold_cos_at(0, -90.0, (0.0, 3000.0));
        assert!((c - 1.0).abs() < 1e-12 && pass(c), "own net, ball behind: {c}");
        // 55 deg off the ball (ball +y), net behind: passes on the ball
        let c = hold_cos_at(0, 90.0 - 55.0, (0.0, 3000.0));
        assert!((c - 55f64.to_radians().cos()).abs() < 1e-9 && pass(c), "55 deg off the ball: {c}");
        // ball at 40 deg, blue net at -90 deg, heading -25 deg: 65 deg off both
        let b = 40f64.to_radians();
        let c = hold_cos_at(0, -25.0, (3000.0 * b.cos(), 3000.0 * b.sin()));
        assert!((c - 65f64.to_radians().cos()).abs() < 1e-9 && !pass(c), "65 deg off both: {c}");
        // blue heading +y at the opponent goal, ball to the side (+x): 90 deg off the ball, 180 off its net
        let c = hold_cos_at(0, 90.0, (3000.0, 0.0));
        assert!(c.abs() < 1e-12 && !pass(c), "opponent goal, ball to the side: {c}");
        // own-net side per team, ball to the side (+x): +y is orange's own net, -y is blue's
        assert!(pass(hold_cos_at(1, 90.0, (3000.0, 0.0))), "orange own net is +y");
        assert!(pass(hold_cos_at(0, -90.0, (3000.0, 0.0))), "blue own net is -y");
        assert!(!pass(hold_cos_at(1, -90.0, (3000.0, 0.0))), "orange heading -y is the opponent goal");
        // a car off the goal axis: orange car at (2000, 1000) heading straight at (0, 5120), ball behind
        let to = glam::DVec2::new(-2000.0, 4120.0).normalize();
        let c2 = CarView { team: 1, pos: DVec3::new(2000.0, 1000.0, 17.0), vel: DVec3::new(to.x, to.y, 0.0) * 2100.0, ..car(17.0, 0.0, true, false, 1.0) };
        let s2 = StateView { ball: BallView { pos: DVec3::new(2000.0, -3000.0, 93.0), ..BallView::default() }, ..st(0, c2.clone()) };
        assert!((v2ke_hold_cos(&c2, &s2) - 1.0).abs() < 1e-12);
    }

    /// V2k-e hold tier on the tracker: a fast link (2100 -> 2150, +50) toward the ball pays 0.25 x its normal pay (the same params with the
    /// gain rule off) when enabled, 0 by default, the same toward the own net with the ball behind, 0 moving away from both, and 0 as a
    /// hop; hold-paid links are logged.
    #[test]
    fn v2ke_hold_tier_pays_quarter_toward_ball_or_own_net() {
        let t = v2ke_trace(&[(1500.0, 2100.0, false), (2100.0, 2150.0, false)]);
        let on = ChainDashParams { v2ke_hold_link_mult: 0.25, ..v2ke_params() };
        let normal = ChainDashParams { v2ke_link_gain_only: false, ..v2ke_params() };
        let n = v2k_sum(&v2ke_steps(&normal, &t, 2100.0));
        let h = v2k_sum(&v2ke_steps(&on, &t, 2100.0));
        assert!(n.links > 0.0, "{n:?}");
        assert!((h.links - 0.25 * n.links).abs() < 1e-12 && (h.tilt - 0.25 * n.tilt).abs() < 1e-12, "{n:?} {h:?}");
        assert_eq!(v2k_sum(&v2ke_steps(&v2ke_params(), &t, 2100.0)).links, 0.0, "off by default = strict");
        let net = v2k_sum(&v2ke_steps_team(&on, &t, -2100.0, 0));
        assert!((net.links - h.links).abs() < 1e-12, "blue heading at its own net (ball behind) pays the same: {net:?} {h:?}");
        assert_eq!(v2k_sum(&v2ke_steps_team(&on, &t, -2100.0, 1)).links, 0.0, "orange moving away from the ball and its own net");
        let th = v2ke_trace(&[(1500.0, 2100.0, false), (2100.0, 2150.0, true)]);
        assert!(v2k_sum(&v2ke_steps(&normal, &th, 2100.0)).links > 0.0);
        assert_eq!(v2k_sum(&v2ke_steps(&on, &th, 2100.0)).links, 0.0, "hops keep the strict rule");
        let mut rw = ChainDashTracker::new(on.clone());
        rw.reset(&st(0, car(17.0, 600.0, true, false, 1.0)));
        let mut held = 0;
        for d in t.chunks(6) {
            rw.step_v2e(&st(d.last().unwrap().tick, car(17.0, 2100.0, true, false, 1.0)), &[d.to_vec()]);
            held += rw.log.hold_n;
        }
        assert_eq!(held, 1);
    }

    /// V2k-e hold tier: a link that loses speed (2100 -> 2080, the air hwm 2200 still credits +100) pays with the gain rule off but not as a
    /// hold link (dv < 0). The escape-hold guard is off here so the touchdown itself stays valid.
    #[test]
    fn v2ke_hold_tier_zero_on_speed_loss() {
        let mut t = v2ke_trace(&[(1500.0, 2100.0, false), (2100.0, 2080.0, false)]);
        for s in t.iter_mut().filter(|s| (15..=19).contains(&s.tick)) {
            s.hspeed = 2200.0;
        }
        let base = ChainDashParams { v2kc_escape_hold: false, ..v2ke_params() };
        let on = ChainDashParams { v2ke_hold_link_mult: 0.25, ..base.clone() };
        let normal = ChainDashParams { v2ke_link_gain_only: false, ..base };
        assert!(v2k_sum(&v2ke_steps(&normal, &t, 2100.0)).links > 0.0, "the trace credits a gain");
        assert_eq!(v2k_sum(&v2ke_steps(&on, &t, 2100.0)).links, 0.0, "speed loss: no hold pay");
    }

    /// Feeds `steps` (chain, total) per bucket key 1..; returns the scale used in each bucket.
    fn limiter_run(cap: f64, buckets: &[Vec<(f64, f64)>]) -> Vec<f64> {
        let mut l = ShareLimiter::new(cap);
        buckets
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let key = 300_000 * (i as u64 + 1);
                let m = l.scale(key);
                for &(c, o) in b {
                    let (m2, _) = l.observe(key, c * m, c * m + o);
                    assert_eq!(m2, m, "constant within a bucket");
                }
                m
            })
            .collect()
    }

    /// V2k-e share limiter: exactly 1 at or below the cap; above it the closed form puts the share exactly at the cap.
    #[test]
    fn v2ke_share_limiter_scale_for() {
        assert_eq!(ShareLimiter::scale_for(0.025, 0.02), 1.0);
        assert_eq!(ShareLimiter::scale_for(0.025, 0.025), 1.0);
        assert_eq!(ShareLimiter::scale_for(0.0, 0.5), 1.0, "off");
        let (cap, share) = (0.025, 0.06);
        let m = ShareLimiter::scale_for(cap, share);
        let (c, o) = (share, 1.0 - share);
        assert!((m * c / (m * c + o) - cap).abs() < 1e-12, "{m}");
        assert_eq!(ShareLimiter::scale_for(0.025, 0.999), V2KE_MIN_SCALE);
    }

    /// V2k-e share limiter: a 2% raw share never scales (exactly 1 in every bucket); a 6% raw share is cut from the 2nd bucket on and the
    /// post-limiter share is the cap; one bucket forever (no step source) stays 1.
    #[test]
    fn v2ke_share_limiter_noop_below_cap_holds_above() {
        let steps = |c: f64| vec![(c, 1.0 - c); 50];
        let below = limiter_run(0.025, &vec![steps(0.02); 20]);
        assert!(below.iter().all(|&m| m == 1.0), "{below:?}");
        let above = limiter_run(0.025, &vec![steps(0.06); 20]);
        assert_eq!(above[0], 1.0, "first bucket has no history");
        for &m in &above[1..] {
            let post = m * 0.06 / (m * 0.06 + 0.94);
            assert!((post - 0.025).abs() < 1e-6, "{above:?} {post}");
        }
        let mut l = ShareLimiter::new(0.025);
        for _ in 0..100 {
            l.observe(0, 0.5, 1.0);
        }
        assert_eq!(l.scale(0), 1.0, "no step source");
        // a rise from 2% to 6% is followed by the EMA (0.2 per bucket) and the scale drops monotonically
        let mut b = vec![steps(0.02); 5];
        b.extend(vec![steps(0.06); 15]);
        let r = limiter_run(0.025, &b);
        assert!(r[..6].iter().all(|&m| m == 1.0) && r[6..].windows(2).all(|w| w[1] <= w[0]) && *r.last().unwrap() < 0.45, "{r:?}");
    }

    /// V2k-e share limiter: the same steps reported in a different order (another thread interleaving) give a bit-identical scale sequence.
    #[test]
    fn v2ke_share_limiter_is_order_independent() {
        let buckets: Vec<Vec<(f64, f64)>> =
            (0..12).map(|i| (0..40).map(|j| (0.001 * f64::from((i * 7 + j * 13) % 17), 0.1 + 0.01 * f64::from((i + j) % 9))).collect()).collect();
        let rev: Vec<Vec<(f64, f64)>> = buckets.iter().map(|b| b.iter().rev().copied().collect()).collect();
        let (a, b) = (limiter_run(0.025, &buckets), limiter_run(0.025, &rev));
        assert!(a.iter().any(|&m| m < 1.0), "the test bites: {a:?}");
        assert_eq!(a.iter().map(|m| m.to_bits()).collect::<Vec<_>>(), b.iter().map(|m| m.to_bits()).collect::<Vec<_>>());
    }

    /// V2k-e rev 7: drill steps never enter the share limiter. A limiter fed normal-game steps at a 1% chain share plus drill steps at
    /// 100% (huge chain pay) measures exactly what one fed only the normal steps does (EMA share 1%, next scale 1); counted, the same
    /// drill steps would have pushed the share to ~33% and the scale far below 1. Drill steps are also never scaled (both scales 1).
    #[test]
    fn v2ke7_limiter_ignores_drill_steps() {
        let (mut a, mut b, mut counted) = (ShareLimiter::new(0.02), ShareLimiter::new(0.02), ShareLimiter::new(0.02));
        for key in 1..=5u64 {
            for _ in 0..100 {
                assert!(a.observe_step(false, key, 0.01, 1.0).is_some());
                assert!(b.observe_step(false, key, 0.01, 1.0).is_some());
                assert!(b.observe_step(true, key, 50.0, 50.0).is_none(), "a drill step is not counted");
                counted.observe(key, 0.01, 1.0);
                counted.observe(key, 50.0, 50.0);
            }
        }
        let (sa, ea) = a.observe(6, 0.0, 0.0);
        let (sb, eb) = b.observe(6, 0.0, 0.0);
        assert_eq!((sa, ea), (sb, eb), "drill pay moved the measured share / scale");
        assert!((eb.unwrap() - 0.01).abs() < 1e-9 && sb == 1.0, "{eb:?} {sb}");
        let (sc, ec) = counted.observe(6, 0.0, 0.0);
        assert!(ec.unwrap() > 0.3 && sc < 0.1, "control: counted drill steps would scale normal play down ({ec:?}, {sc})");
        assert_eq!(drill_free_scales(true, 0.3, 0.5), (1.0, 1.0));
        // V2k-e rev 8: both demo drills are drill-slice setters (CombinedReward::reset sets drill_free on them); the flag follows
        // set_drill_free per episode, and the link drill's own tracker flag is unaffected
        for k in [crate::demo_drill::DEFENSE, crate::demo_drill::OFFENSE, crate::chain_seed::LINK_DRILL] {
            assert!(crate::demo_drill::is_drill_setter(k));
        }
        let mut cd = ChainDash::new(ChainDashParams::default());
        assert!(!cd.drill_free);
        StepReward::set_drill_free(&mut cd, true);
        assert!(cd.drill_free && !cd.tracker.drill);
        StepReward::set_drill_free(&mut cd, false);
        assert!(!cd.drill_free);
        assert_eq!(drill_free_scales(false, 0.3, 0.5), (0.3, 0.5));
    }

    /// V2k-e rev 7 (entry pay back to V2k-c): with the v2ke_ts4.toml params a chain entry pays exactly V2k-c's (v2kc_ts4.toml) wavedash +
    /// entry tilt, on the same steps, for a lone entry and for an entry that links (links themselves differ: 2.5 base, gain-only, ramp).
    #[test]
    fn v2ke7_entry_pay_equals_v2kc() {
        let load = |f: &str| {
            crate::rewards::RewardConfig::from_file(std::path::Path::new(&format!("{}/experiments/{f}", env!("CARGO_MANIFEST_DIR"))))
                .expect("reward toml")
                .chain_dash
        };
        let (e, c) = (load("v2ke_ts4.toml"), load("v2kc_ts4.toml"));
        assert!(!e.v2ke_defer_entry_pay, "rev 7 pays the entry at once");
        for t in [
            v2k_ticks(&[(16.0, 3.5, 10.0, false)]),
            v2k_ticks(&[(16.0, 3.5, 10.0, false), (-16.0, 3.5, 10.0, false), (16.0, 3.5, 10.0, false)]),
        ] {
            let (pe, pc) = (v2k_steps(&e, &t, 6), v2k_steps(&c, &t, 6));
            assert!(v2k_sum(&pc).wavedash > 0.0 && v2k_sum(&pc).entry_tilt > 0.0, "{:?}", v2k_sum(&pc));
            for (x, y) in pe.iter().zip(&pc) {
                assert_eq!((x.wavedash, x.entry_tilt), (y.wavedash, y.entry_tilt), "entry pay differs from V2k-c on a step");
            }
        }
    }
}
