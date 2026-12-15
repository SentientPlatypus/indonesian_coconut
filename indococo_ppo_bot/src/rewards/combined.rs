//! Weighted sum of reward terms, exposed to the environment as an RLGym
//! [`Reward`].

use rlgymppo_utils::AvgTracker;
use rlgymppo_utils::rlgym::{GameState, Reward};
use rlgymppo_utils::shared_info::SharedInfoReport;

use super::StepReward;
use crate::env::TickResets;
use crate::state::StateView;

/// A named, weighted reward.
pub struct Term {
    pub name: &'static str,
    pub weight: f64,
    pub reward: Box<dyn StepReward>,
}


/// TM8 AUDIT (scratch only, not training code): per (team size, role,
/// phase, term) sums of the weighted value before and after the team-spirit
/// blend, plus the |deviation from the car's team mean| after the blend
/// (the part of the term that differs between teammates).
pub mod audit {
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    pub static ON: AtomicBool = AtomicBool::new(false);
    /// key: (cars per team, role 0 first / 1 second / 2 last / 3 out-or-1v1,
    /// phase 0 live / 1 kickoff pending, term) -> [n, sum_pre, abs_pre,
    /// sum_post, abs_post, absdev_post]
    pub static AGG: Mutex<BTreeMap<(usize, usize, usize, String), [f64; 6]>> = Mutex::new(BTreeMap::new());
    pub static FLAGS: Mutex<BTreeMap<String, (bool, bool)>> = Mutex::new(BTreeMap::new());
    pub fn on() -> bool { ON.load(Ordering::Relaxed) }
}

/// TM1 team spirit: per term (unless `individual`), each car's weighted
/// value becomes `(1 - tau) r_i + tau * mean(r over its team)`, with `tau`
/// from the piecewise-linear `points` over the learner's cumulative steps
/// ([`crate::team::global_step`]). Skipped when no team has 2+ cars.
#[derive(Clone, Debug, Default)]
pub struct TeamSpirit {
    pub points: Vec<[f64; 2]>,
    /// Per term (term order): stays individual.
    pub individual: Vec<bool>,
    /// TM5, per term (term order): blended at tau 1.0 (shared outcomes such
    /// as goal / possession) instead of the schedule. Empty = none.
    pub full: Vec<bool>,
}

impl TeamSpirit {
    #[must_use]
    pub fn tau(&self) -> f64 {
        crate::team::piecewise(&self.points, crate::team::global_step() as f64).clamp(0.0, 1.0)
    }
}

/// Blends `r` toward each car's team mean (`team[i]` = car `i`'s team).
pub fn blend_team(r: &mut [f64], team: &[u8], tau: f64) {
    let mut sum = [0.0f64; 2];
    let mut n = [0usize; 2];
    for (x, &t) in r.iter().zip(team) {
        sum[usize::from(t.min(1))] += x;
        n[usize::from(t.min(1))] += 1;
    }
    for (x, &t) in r.iter_mut().zip(team) {
        let k = usize::from(t.min(1));
        if n[k] > 1 {
            let mean = sum[k] / n[k] as f64;
            *x = (1.0 - tau) * *x + tau * mean;
        }
    }
}

/// `CombinedReward`: `sum(weight * reward)` per car, in term order.
#[derive(Default)]
pub struct CombinedReward {
    pub terms: Vec<Term>,
    /// Weighted per-term contribution of the last step, for metrics.
    last: Vec<Vec<f64>>,
    /// Per setter kind, a weight multiplier per term (term order).
    setter_scales: Vec<(String, Vec<f64>)>,
    /// TM1 team spirit (None = off, the 1v1 behaviour).
    spirit: Option<TeamSpirit>,
    /// Last step's tau and mean |total change| per car from the blend.
    last_spirit: Option<(f64, f64)>,
    /// TM6 diagnostics: a role tracker and, per term, whether to report
    /// `RewardFirst/<term>` / `RewardOther/<term>` (mean weighted value per
    /// car-step of the first man / the other cars, teams of 2+ cars only).
    role_report: Option<(crate::team::RoleTracker, Vec<bool>)>,
    last_roles: Vec<crate::team::Role>,
    audit_roles: Option<crate::team::RoleTracker>,
    /// KWI-48 scratch: unweighted per-term values of the last step (only filled while dumping).
    /// KWI-48 dump: this reward's record key (kwi48_dump::next_id, 0 = not yet drawn).
    kwi48_key: u64,
    last_raw: Vec<Vec<f64>>,
}

impl CombinedReward {
    #[must_use]
    pub fn new(terms: Vec<Term>) -> Self {
        Self {
            terms,
            last: Vec::new(),
            setter_scales: Vec::new(),
            spirit: None,
            last_spirit: None,
            role_report: None,
            last_roles: Vec::new(),
            audit_roles: None,
            last_raw: Vec::new(),
            kwi48_key: 0,
        }
    }

    /// TM6: reports the listed terms split by role (see `role_report`).
    #[must_use]
    pub fn with_role_report(mut self, report: Option<(crate::team::RoleTracker, Vec<bool>)>) -> Self {
        self.role_report = report;
        self
    }

    /// Turns on team spirit (see [`TeamSpirit`]).
    #[must_use]
    pub fn with_team_spirit(mut self, spirit: Option<TeamSpirit>) -> Self {
        self.spirit = spirit;
        self
    }

    /// Adds per-setter term multipliers (see `RewardConfig::setter_scale`).
    #[must_use]
    pub fn with_setter_scales(mut self, scales: Vec<(String, Vec<f64>)>) -> Self {
        self.setter_scales = scales;
        self
    }

    pub fn reset_view(&mut self, initial: &StateView) {
        for t in &mut self.terms {
            t.reward.reset(initial);
        }
        if let Some((r, _)) = &mut self.role_report {
            r.reset();
        }
        if let Some(r) = &mut self.audit_roles {
            r.reset();
        }
    }

    /// TM6: per reported term, (sum, count) of the first man's and the other
    /// cars' weighted values in the last step (teams of 2+ cars only).
    #[must_use]
    pub fn last_role_split(&self) -> Vec<(&'static str, [f64; 2], [usize; 2])> {
        let Some((_, flags)) = &self.role_report else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for ((t, w), &on) in self.terms.iter().zip(&self.last).zip(flags) {
            if !on {
                continue;
            }
            let (mut sum, mut cnt) = ([0.0; 2], [0usize; 2]);
            for (i, x) in w.iter().enumerate() {
                match self.last_roles.get(i) {
                    Some(crate::team::Role::First) => {
                        sum[0] += x;
                        cnt[0] += 1;
                    }
                    Some(crate::team::Role::Second | crate::team::Role::Last) => {
                        sum[1] += x;
                        cnt[1] += 1;
                    }
                    // Demoed cars and 1-car teams (1v1) are not split.
                    Some(crate::team::Role::Out) | None => {}
                }
            }
            out.push((t.name, sum, cnt));
        }
        out
    }

    /// Total reward per car.
    pub fn step_view(&mut self, state: &StateView) -> Vec<f64> {
        self.step_view_for(state, "")
    }

    /// Total reward per car in an episode started by `setter`.
    pub fn step_view_for(&mut self, state: &StateView, setter: &str) -> Vec<f64> {
        let mut total = vec![0.0; state.cars.len()];
        self.last.clear();
        self.last_raw.clear();
        let scales = self
            .setter_scales
            .iter()
            .find(|(s, _)| s == setter)
            .map(|(_, v)| v.clone());
        let teams: Vec<u8> = state.cars.iter().map(|c| c.team).collect();
        let multi = crate::team::team_counts(state).iter().any(|&n| n > 1);
        let tau = match &self.spirit {
            Some(sp) if multi => Some(sp.tau()),
            _ => None,
        };
        self.last_roles.clear();
        if let Some((tracker, _)) = &mut self.role_report {
            let counts = crate::team::team_counts(state);
            let roles = tracker.update(state);
            // Only cars of 2+ car teams are split (1v1 has no roles to compare).
            if counts.iter().any(|&n| n > 1) {
                self.last_roles = roles.to_vec();
                for (r, c) in self.last_roles.iter_mut().zip(&state.cars) {
                    if counts[usize::from(c.team.min(1))] < 2 {
                        *r = crate::team::Role::Out;
                    }
                }
            }
        }
        let audit_on = audit::on();
        let (aud_roles, aud_n, aud_phase): (Vec<usize>, usize, usize) = if audit_on {
            let tr = self.audit_roles.get_or_insert_with(|| crate::team::RoleTracker::new(crate::team::RoleParams::default()));
            let counts = crate::team::team_counts(state);
            let roles = tr.update(state).to_vec();
            let rs = roles.iter().zip(&state.cars).map(|(r, c)| {
                if counts[usize::from(c.team.min(1))] < 2 { return 3; }
                match r { crate::team::Role::First => 0, crate::team::Role::Second => 1, crate::team::Role::Last => 2, crate::team::Role::Out => 3 }
            }).collect();
            (rs, counts[0].max(counts[1]), usize::from(crate::team::kickoff_pending(state)))
        } else { (Vec::new(), 0, 0) };
        let mut aud_rows: Vec<(String, Vec<f64>, Vec<f64>)> = Vec::new();
        let mut shift = 0.0;
        for (i, t) in self.terms.iter_mut().enumerate() {
            let r = t.reward.get_rewards(state);
            if rlgymppo_utils::kwi48_dump::on() {
                self.last_raw.push(r.clone());
            }
            let weight = t.weight * scales.as_ref().map_or(1.0, |v| v[i]);
            let mut weighted: Vec<f64> = r.iter().map(|x| x * weight).collect();
            if let (Some(tau), Some(sp)) = (tau, &self.spirit) {
                if tau > 0.0 && !sp.individual.get(i).copied().unwrap_or(false) {
                    let before = weighted.clone();
                    let t = if sp.full.get(i).copied().unwrap_or(false) { 1.0 } else { tau };
                    blend_team(&mut weighted, &teams, t);
                    shift += before.iter().zip(&weighted).map(|(a, b)| (a - b).abs()).sum::<f64>();
                }
            }
            if audit_on {
                let pre: Vec<f64> = r.iter().map(|x| x * weight).collect();
                aud_rows.push((t.name.to_string(), pre, weighted.clone()));
                if let Some(sp) = &self.spirit {
                    let ind = sp.individual.get(i).copied().unwrap_or(false);
                    let full = sp.full.get(i).copied().unwrap_or(false);
                    audit::FLAGS.lock().unwrap().entry(t.name.to_string()).or_insert((ind, full));
                }
            }
            for (acc, w) in total.iter_mut().zip(&weighted) {
                *acc += w;
            }
            self.last.push(weighted);
        }
        self.last_spirit = tau.map(|t| (t, shift / state.cars.len().max(1) as f64));
        if audit_on {
            let teams: Vec<u8> = state.cars.iter().map(|c| c.team.min(1)).collect();
            let mut agg = audit::AGG.lock().unwrap();
            let mut tot_rows: Vec<(String, Vec<f64>, Vec<f64>)> = Vec::new();
            let mut tpre = vec![0.0; total.len()];
            for (_, pre, _) in &aud_rows { for (a, x) in tpre.iter_mut().zip(pre) { *a += x; } }
            tot_rows.push(("__total__".to_string(), tpre, total.clone()));
            for (name, pre, post) in aud_rows.iter().chain(tot_rows.iter()) {
                let mut sum = [0.0f64; 2];
                let mut cnt = [0usize; 2];
                for (x, &t) in post.iter().zip(&teams) { sum[usize::from(t)] += x; cnt[usize::from(t)] += 1; }
                for c in 0..post.len() {
                    let t = usize::from(teams[c]);
                    let mean = sum[t] / cnt[t].max(1) as f64;
                    let e = agg.entry((aud_n, aud_roles[c], aud_phase, name.clone())).or_insert([0.0; 6]);
                    e[0] += 1.0;
                    e[1] += pre[c];
                    e[2] += pre[c].abs();
                    e[3] += post[c];
                    e[4] += post[c].abs();
                    e[5] += (post[c] - mean).abs();
                }
            }
        }
        total
    }

    /// Weighted contribution of each term in the last step.
    #[must_use]
    pub fn last_terms(&self) -> &[Vec<f64>] {
        &self.last
    }
}

/// Per term, `Reward/<term>` is the mean weighted value per car-step (signed,
/// so zero-sum terms average ~0), `RewardAbs/<term>` the mean of its absolute
/// value and `RewardNonzero/<term>` the share of car-steps where it is non-zero.
impl<SI: SharedInfoReport + TickResets> Reward<SI> for CombinedReward {
    fn reset(&mut self, initial_state: &GameState, shared_info: &mut SI) {
        self.reset_view(&StateView::from_game_state(initial_state));
        // V2k-e rev 8: drill-slice episodes (link + demo drills) stay out of the chain share limiter / V2e regulator
        let drill_free = crate::demo_drill::is_drill_setter(shared_info.setter_kind());
        for t in &mut self.terms {
            t.reward.set_drill_free(drill_free);
        }
        // V2k-e rev 4: a chain_link_drill episode starts its seeded cars (0, 1) as already-landed chain entries
        if shared_info.setter_kind() == crate::chain_seed::LINK_DRILL {
            let view = StateView::from_game_state(initial_state);
            let cars: Vec<usize> = (0..view.cars.len().min(2)).collect();
            for t in &mut self.terms {
                t.reward.arm_chain_seed(&cars, &view);
            }
        }
        if rlgymppo_utils::kwi48_dump::on() {
            self.kwi48_header();
            let mut p = crate::kwi48::pack(initial_state, &[]);
            kwi48_str(&mut p, shared_info.setter_kind());
            if self.kwi48_key == 0 {
                self.kwi48_key = rlgymppo_utils::kwi48_dump::next_id();
            }
            rlgymppo_utils::kwi48_dump::rec(2, self.kwi48_key, &p);
        }
    }

    fn get_rewards(&mut self, state: &GameState, shared_info: &mut SI) -> Vec<f32> {
        let view = StateView::from_game_state(state).with_tick_resets(shared_info.tick_resets());
        if crate::v2e::v2e_chain() {
            let v2e = shared_info.v2e();
            for t in &mut self.terms {
                t.reward.set_v2e(v2e);
            }
        }
        let mut total = self.step_view_for(&view, shared_info.setter_kind());
        let bonus = shared_info.drill_bonus().to_vec();
        if rlgymppo_utils::kwi48_dump::on() {
            let mut p = crate::kwi48::pack(state, shared_info.tick_resets());
            p.extend_from_slice(&crate::team::global_step().to_le_bytes());
            kwi48_str(&mut p, shared_info.setter_kind());
            for rows in [&self.last_raw, &self.last] {
                for row in rows.iter() {
                    for x in row {
                        p.extend_from_slice(&(*x as f32).to_le_bytes());
                    }
                }
            }
            for x in &total {
                p.extend_from_slice(&(*x as f32).to_le_bytes());
            }
            if self.kwi48_key == 0 {
                self.kwi48_key = rlgymppo_utils::kwi48_dump::next_id();
            }
            rlgymppo_utils::kwi48_dump::rec(4, self.kwi48_key, &p);
        }
        let setter = shared_info.setter_kind().to_string();
        let abs_total_pre: f64 = self.last.iter().map(|w| w.iter().map(|x| x.abs()).sum::<f64>()).sum();
        let report = shared_info.report();
        // V2h logging: the term's own extras (chain_dash pay split by source, re-press / press-roll rates). A "pay *"
        // value is a summed pay x the term weight as a share of the step's |reward|; the total also by setter
        // (chain_seed vs the rest); the other values are rates averaged over the steps that count.
        for t in &self.terms {
            let mut pay_total = 0.0;
            // V2k-d logging: total chain-dash share = entry + link + landing + link tilt + entry tilt + alt (every chain pay source)
            let mut chain_total = 0.0;
            for (key, v, counts) in t.reward.extra_metrics() {
                if let Some(src) = key.strip_prefix("pay ") {
                    if abs_total_pre > 0.0 {
                        let share = v * t.weight * t.reward.ramp_scale() / abs_total_pre;
                        pay_total += share;
                        if matches!(src, "entry" | "link" | "landing" | "tilt" | "entry tilt" | "alt") {
                            chain_total += share;
                        }
                        report[format!("V2h/chain pay share {src}").as_str()] += AvgTracker::from(share as f32);
                    }
                } else if counts {
                    report[format!("V2h/{key}").as_str()] += AvgTracker::from(v as f32);
                }
            }
            if abs_total_pre > 0.0 && t.name == "chain_dash" {
                report["V2h/chain pay share total"] += AvgTracker::from(chain_total as f32);
                let seed = match setter.as_str() {
                    "chain_seed" | crate::chain_seed::LINK_DRILL => setter.as_str(),
                    _ => "other",
                };
                report[format!("V2h/chain pay share @{seed}").as_str()] += AvgTracker::from(pay_total as f32);
            }
        }
        // V2 logging (t410u): effective weight (weight x term_ramp now), raw |value| (weighted / effective weight;
        // shortcut: after team-spirit mixing, and not reported while the weight is 0) and the term's share of the
        // step's summed |weighted| reward.
        let abs_total = abs_total_pre;
        for (t, w) in self.terms.iter().zip(&self.last) {
            let eff = t.weight * t.reward.ramp_scale();
            let abs_sum: f64 = w.iter().map(|x| x.abs()).sum();
            report[format!("RewardWeight/{}", t.name).as_str()] += AvgTracker::from(eff as f32);
            if eff != 0.0 {
                report[format!("RewardRawAbs/{}", t.name).as_str()] += AvgTracker::from((abs_sum / w.len().max(1) as f64 / eff.abs()) as f32);
            }
            if abs_total > 0.0 {
                report[format!("RewardShare/{}", t.name).as_str()] += AvgTracker::from((abs_sum / abs_total) as f32);
            }
        }
        if crate::v2e::v2e_chain() {
            // V2e: per-mode reward term shares, and the chain_dash weight regulator (target 1.5%, hard stop 3%).
            let mode = format!("@{0}v{0}", state.cars.len() / 2);
            let mut chain_share = None;
            let mut chain_abs = 0.0;
            for (t, w) in self.terms.iter().zip(&self.last) {
                let abs_sum: f64 = w.iter().map(|x| x.abs()).sum();
                if abs_total > 0.0 {
                    let share = abs_sum / abs_total;
                    report[format!("RewardShare/{} {mode}", t.name).as_str()] += AvgTracker::from(share as f32);
                    if t.name == "chain_dash" {
                        chain_share = Some(share);
                        chain_abs = abs_sum;
                    }
                }
            }
            // V2k-e rev 4: chain_link_drill steps pay chain_dash only (share ~1 by construction): kept out of the V2e regulator
            // and the share limiter so the drill cannot scale normal-play chain pay down (still in RewardShare/*)
            // shortcut: RewardShare/* still counts drill steps (only the regulator / limiter skip them); read V2h/chain pay share @other for normal play.
            // V2k-e rev 8: every drill-slice setter (link drill and both demo drills)
            let drill = crate::demo_drill::is_drill_setter(&setter);
            if let Some(share) = chain_share.filter(|_| !drill) {
                let cfg = crate::v2e::chain_reg_params();
                crate::rewards::chain_dash::v2e_regulate(share, cfg.0, cfg.1);
            }
            // V2k-e share limiter (ratio of sums per learner iteration; the scale applies from the next iteration). V2k-e rev 7: drill
            // steps are not counted at all (observe_step: neither numerator nor denominator) and chain_dash never scales their pay.
            if chain_share.is_some() && crate::rewards::chain_dash::share_limiter_cap() > 0.0 {
                if let Some((scale, ema)) =
                    crate::rewards::chain_dash::share_limiter_observe_step(drill, crate::team::global_step(), chain_abs, abs_total)
                {
                    report["V2h/chain share limiter scale"] += AvgTracker::from(scale as f32);
                    if let Some(e) = ema {
                        report["V2h/chain share limiter raw share"] += AvgTracker::from(e as f32);
                        // V2k-e rev 7: the same EMA, named for what it measures (normal-game steps only)
                        report["ChainLimiter/normal-game chain share"] += AvgTracker::from(e as f32);
                    }
                }
            }
            report["V2e/Chain regulator mult"] += AvgTracker::from(crate::rewards::chain_dash::v2e_reg_mult() as f32);
        }
        for (t, w) in self.terms.iter().zip(&self.last) {
            let n = w.len().max(1) as f64;
            let mean = w.iter().sum::<f64>() / n;
            let abs = w.iter().map(|x| x.abs()).sum::<f64>() / n;
            let nonzero = w.iter().filter(|x| **x != 0.0).count() as f64 / n;
            report[format!("Reward/{}", t.name).as_str()] += AvgTracker::from(mean as f32);
            report[format!("RewardAbs/{}", t.name).as_str()] += AvgTracker::from(abs as f32);
            report[format!("RewardNonzero/{}", t.name).as_str()] +=
                AvgTracker::from(nonzero as f32);
            // TM10: each playmaking event pays one car on one step, so the
            // nonzero share x steps/min is events per car-minute (like Events/Demos per min).
            let event = match t.name {
                "playmaking_demo" => Some("Events/Playmaking demos per min"),
                "playmaking_bump" => Some("Events/Playmaking bumps per min"),
                "carry_break" => Some("Events/Carry breaks per min"),
                _ => None,
            };
            if let Some(key) = event {
                report[key] += AvgTracker::from((nonzero * crate::consts::STEPS_PER_SECOND * 60.0) as f32);
            }
        }
        for (name, sum, cnt) in self.last_role_split() {
            if cnt[0] > 0 {
                report[format!("RewardFirst/{name}").as_str()] += AvgTracker::from((sum[0] / cnt[0] as f64) as f32);
            }
            if cnt[1] > 0 {
                report[format!("RewardOther/{name}").as_str()] += AvgTracker::from((sum[1] / cnt[1] as f64) as f32);
            }
        }
        if let Some((tau, shift)) = self.last_spirit {
            report["Team/tau"] += AvgTracker::from(tau as f32);
            report["RewardAbs/team_spirit_shift"] += AvgTracker::from(shift as f32);
        }
        // V2g: `galactus_drill` pay (touch before the attack hit, goal-side at the hit), individual, after the mix.
        if !bonus.is_empty() {
            for (t, b) in total.iter_mut().zip(&bonus) {
                *t += b;
            }
            report["Reward/galactus_drill"] += AvgTracker::from((bonus.iter().sum::<f64>() / bonus.len() as f64) as f32);
            if crate::demo_drill::is_demo_drill(&setter) {
                report["Reward/demo_drill"] += AvgTracker::from((bonus.iter().sum::<f64>() / bonus.len() as f64) as f32);
            }
        }
        total.into_iter().map(|x| x as f32).collect()
    }
}

fn kwi48_str(p: &mut Vec<u8>, s: &str) {
    p.extend_from_slice(&(s.len() as u32).to_le_bytes());
    p.extend_from_slice(s.as_bytes());
}

impl CombinedReward {
    /// KWI-48: term names and weights, once per process.
    fn kwi48_header(&self) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let mut p = Vec::new();
            p.extend_from_slice(&(self.terms.len() as u32).to_le_bytes());
            for t in &self.terms {
                kwi48_str(&mut p, t.name);
                p.extend_from_slice(&t.weight.to_le_bytes());
            }
            rlgymppo_utils::kwi48_dump::rec(0, 0, &p);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blend_keeps_team_sums_and_skips_solo_teams() {
        let mut r = vec![3.0, 10.0, 1.0, -4.0];
        let teams = [0, 1, 0, 1];
        blend_team(&mut r, &teams, 0.5);
        assert_eq!(r, vec![2.5, 6.5, 1.5, -0.5]);
        assert!(((r[0] + r[2]) - 4.0).abs() < 1e-12);
        // tau = 1: everyone gets the team mean.
        let mut r = vec![3.0, 10.0, 1.0, -4.0];
        blend_team(&mut r, &teams, 1.0);
        assert_eq!(r, vec![2.0, 3.0, 2.0, 3.0]);
        // 1v1 (one car per team): untouched, bit for bit.
        let mut r = vec![0.1, 0.7];
        blend_team(&mut r, &[0, 1], 0.9);
        assert_eq!(r, vec![0.1, 0.7]);
    }

    struct Fixed(Vec<f64>);
    impl StepReward for Fixed {
        fn reset(&mut self, _initial: &StateView) {}
        fn get_rewards(&mut self, _state: &StateView) -> Vec<f64> {
            self.0.clone()
        }
    }

    /// TM5 `spirit_full`: flagged terms blend at tau 1.0, the others at the
    /// schedule's tau, individual terms not at all.
    #[test]
    fn spirit_full_blends_flagged_terms_at_one() {
        let raw = vec![3.0, 10.0, 1.0, -4.0];
        let state = StateView {
            cars: [0u8, 1, 0, 1]
                .iter()
                .map(|&t| crate::state::CarView { team: t, ..Default::default() })
                .collect(),
            ..Default::default()
        };
        let term = |name: &'static str, weight: f64| Term { name, weight, reward: Box::new(Fixed(raw.clone())) };
        let spirit = TeamSpirit {
            // Flat 0.5 at any learner step.
            points: vec![[0.0, 0.5], [1e18, 0.5]],
            individual: vec![false, false, true],
            full: vec![false, true, false],
        };
        let mut c = CombinedReward::new(vec![term("a", 1.0), term("b", 2.0), term("c", 1.0)]).with_team_spirit(Some(spirit));
        let r = c.step_view(&state);
        // a at 0.5: [2.5, 6.5, 1.5, -0.5]; b (x2) at 1.0: [4, 6, 4, 6]; c as is.
        let want = [2.5 + 4.0 + 3.0, 6.5 + 6.0 + 10.0, 1.5 + 4.0 + 1.0, -0.5 + 6.0 - 4.0];
        for (x, y) in r.iter().zip(want) {
            assert!((x - y).abs() < 1e-9, "{r:?} vs {want:?}");
        }
        // Without full flags b blends at 0.5 too.
        let spirit = TeamSpirit { points: vec![[0.0, 0.5], [1e18, 0.5]], individual: vec![false, false, true], full: Vec::new() };
        let mut c = CombinedReward::new(vec![term("a", 1.0), term("b", 2.0), term("c", 1.0)]).with_team_spirit(Some(spirit));
        let r = c.step_view(&state);
        assert!((r[0] - (2.5 + 5.0 + 3.0)).abs() < 1e-9, "{r:?}");
    }

    /// V2k-e rev 4: a `chain_link_drill` episode pays only the terms its setter_scale keeps (here chain_dash x1, goal x0); any other
    /// setter (chain_seed, normal play) pays every term.
    #[test]
    fn link_drill_setter_scale_keeps_only_chain_dash() {
        let state = StateView {
            cars: [0u8, 1].iter().map(|&t| crate::state::CarView { team: t, ..Default::default() }).collect(),
            ..Default::default()
        };
        let term = |name: &'static str, r: Vec<f64>| Term { name, weight: 1.0, reward: Box::new(Fixed(r)) };
        let mut c = CombinedReward::new(vec![term("chain_dash", vec![1.0, 0.5]), term("goal", vec![2.0, -2.0])])
            .with_setter_scales(vec![(crate::chain_seed::LINK_DRILL.to_string(), vec![1.0, 0.0])]);
        assert_eq!(c.step_view_for(&state, crate::chain_seed::LINK_DRILL), vec![1.0, 0.5]);
        assert_eq!(c.step_view_for(&state, "chain_seed"), vec![3.0, -1.5]);
        assert_eq!(c.step_view_for(&state, ""), vec![3.0, -1.5]);
    }

    /// Blending after zero-sum = blending before: the opposing team's mean
    /// is unchanged by a blend within that team.
    #[test]
    fn blend_commutes_with_zero_sum() {
        let raw = [2.0, 5.0, -1.0, 3.0, 0.5, 7.0];
        let teams = [0u8, 1, 0, 1, 0, 1];
        let zs = |r: &[f64]| -> Vec<f64> {
            (0..r.len())
                .map(|i| {
                    let opp: Vec<f64> = (0..r.len()).filter(|&j| teams[j] != teams[i]).map(|j| r[j]).collect();
                    r[i] - opp.iter().sum::<f64>() / opp.len() as f64
                })
                .collect()
        };
        let mut a = zs(&raw);
        blend_team(&mut a, &teams, 0.6);
        let mut b = raw.to_vec();
        blend_team(&mut b, &teams, 0.6);
        let b = zs(&b);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-12);
        }
    }
}
