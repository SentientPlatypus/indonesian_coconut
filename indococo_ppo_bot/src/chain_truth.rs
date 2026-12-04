//! Ground truth for the wavedash / chain-dash detectors (KWI-56, Gene t460u: "is our chain detection correct?").
//! Runs the scripted dash controllers of `chain_feasibility` (jump / tilt / dodge cycles, boostless, V2 dash macro on
//! the sim) at tick skip 8, 4 and 1, records the car's state every tick, then scores three counters against the
//! tick-exact truth (dodge = `has_flipped` rising edge, landing = first later tick with >= 3 world-surface wheels,
//! wavedash = landing within 0.25 s of the dodge, chain link = wavedash landing within 0.5 s of the previous one):
//!  * trainer metric: `ChainDashTracker::default()` stepped once per decision (ts ticks), as in training;
//!  * trainer reward (V2d params): the same tracker with `chain_window_s` 0.6, `min_gain` 100, `monotone_tol` 50;
//!  * replay counter (`/workspace/replay_v2d/an3.py`): 30 Hz frames, no wheel contact, a dodge-active interval
//!    <= 0.25 s is a wavedash, link = next end within 0.5 s. Modeled from the sampled `has_flipped` flag (A) and from
//!    the exact event times rounded up to the next frame (B).
//! Run: `CHAIN_TRUTH=1 cargo test --release --features torch,ripple --lib chain_truth -- --nocapture`.
use crate::chain_feasibility::{run_with, Script};
use crate::rewards::chain_dash::{ChainDashParams, ChainDashTracker};
use crate::state::StateView;

/// (dodge tick index, landing tick index) of every dodge that lands, tick-exact.
fn dodges(v: &[StateView]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut pending: Option<usize> = None;
    for i in 1..v.len() {
        let (p, c) = (&v[i - 1].cars[0], &v[i].cars[0]);
        if c.has_flipped && !p.has_flipped {
            pending = Some(i);
        }
        if let Some(d) = pending {
            if i > d && c.on_world_surface() {
                out.push((d, i));
                pending = None;
            }
        }
    }
    out
}

/// A landing with its chain index.
type Land = (usize, u32);

/// Wavedash landings (index in `v`, chain index) from (dodge, land) pairs with `max_age` / `window` in ticks.
fn chain_of(pairs: &[(usize, usize)], max_age: usize, window: usize) -> Vec<Land> {
    let mut out: Vec<Land> = Vec::new();
    for &(d, l) in pairs {
        if l - d > max_age {
            continue;
        }
        let chain = match out.last() {
            Some(&(pl, pc)) if l - pl <= window => pc + 1,
            _ => 0,
        };
        out.push((l, chain));
    }
    out
}

fn trainer(v: &[StateView], ts: usize, params: ChainDashParams) -> Vec<Land> {
    let mut t = ChainDashTracker::new(params);
    let mut out = Vec::new();
    for (k, s) in v.iter().enumerate().filter(|(k, _)| k % ts == ts - 1) {
        if k == ts - 1 {
            t.reset(s);
            continue;
        }
        if let Some(Some(l)) = t.step(s).first() {
            out.push((k, l.chain));
        }
    }
    out
}

/// Replay counter A: dodge-active flag read at 30 Hz frames (every 4th tick, phase `o`).
fn replay_a(v: &[StateView], o: usize) -> Vec<Land> {
    let frames: Vec<usize> = (0..v.len()).filter(|i| (i + o) % 4 == 0).collect();
    let mut pairs = Vec::new();
    let mut start: Option<usize> = None;
    for w in frames.windows(2) {
        let (a, b) = (v[w[0]].cars[0].has_flipped, v[w[1]].cars[0].has_flipped);
        if b && !a {
            start = Some(w[1]);
        } else if !b && a {
            if let Some(s) = start.take() {
                pairs.push((s, w[1]));
            }
        }
    }
    chain_of(&pairs, 30, 60)
}

/// Replay counter B: exact dodge / landing events rounded up to the next 30 Hz frame.
fn replay_b(pairs: &[(usize, usize)], o: usize) -> Vec<Land> {
    let up = |i: usize| (i + o).div_ceil(4) * 4 - o;
    let q: Vec<(usize, usize)> = pairs.iter().map(|&(d, l)| (up(d), up(l))).collect();
    chain_of(&q, 30, 60)
}

#[derive(Default, Debug)]
struct Score {
    gt_wd: u32,
    gt_chain: u32,
    tp: u32,
    fn_: u32,
    fp: u32,
    /// Among matched landings: [truth chain>0][detector chain>0].
    chain_cm: [[u32; 2]; 2],
    det_wd: u32,
    det_chain: u32,
}

/// Matches detector landings to truth landings (detector index in [truth, truth + slack]).
fn score(s: &mut Score, truth: &[Land], det: &[Land], slack: usize) {
    s.gt_wd += truth.len() as u32;
    s.gt_chain += truth.iter().filter(|l| l.1 > 0).count() as u32;
    s.det_wd += det.len() as u32;
    s.det_chain += det.iter().filter(|l| l.1 > 0).count() as u32;
    let mut used = vec![false; det.len()];
    for t in truth {
        match det.iter().enumerate().find(|(j, d)| !used[*j] && d.0 + slack >= t.0 && d.0 <= t.0 + slack) {
            Some((j, d)) => {
                used[j] = true;
                s.tp += 1;
                s.chain_cm[usize::from(t.1 > 0)][usize::from(d.1 > 0)] += 1;
            }
            None => s.fn_ += 1,
        }
    }
    s.fp += used.iter().filter(|u| !**u).count() as u32;
}

fn show(name: &str, s: &Score, minutes: f64) {
    eprintln!(
        "  {name:<22} wavedash TP {:5} FN {:4} FP {:4} | detected wd {:5} chain-links {:4} (truth wd {:5} chain-links {:4}) | chain-flag on matched: truth0/det0 {} truth0/det1 {} truth1/det0 {} truth1/det1 {} | per min wd {:.1} chain {:.2} (truth {:.1} / {:.2})",
        s.tp, s.fn_, s.fp, s.det_wd, s.det_chain, s.gt_wd, s.gt_chain,
        s.chain_cm[0][0], s.chain_cm[0][1], s.chain_cm[1][0], s.chain_cm[1][1],
        f64::from(s.det_wd) / minutes, f64::from(s.det_chain) / minutes,
        f64::from(s.gt_wd) / minutes, f64::from(s.gt_chain) / minutes,
    );
}

fn grid(ts: u32) -> Vec<Script> {
    let mut out = Vec::new();
    // ts8 / ts4: units are decisions (as chain_feasibility); ts1: ticks.
    let (holds, waits, reacts, grounds): (&[u32], Vec<u32>, Vec<f32>, &[u32]) = if ts == 1 {
        (&[1, 2, 4, 8], vec![0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 48], vec![2.0, 4.0, 8.0, 12.0, 16.0, 24.0], &[0, 1, 3, 10, 60])
    } else {
        (&[1, 2], (0..=6).collect(), vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0], &[0, 1, 3, 8, 20])
    };
    for &hold in holds {
        for tilt in [0.0f32, 10.0, 20.0, 35.0] {
            for &ground in grounds {
                for &wait in &waits {
                    out.push(Script { hold, tilt, wait, react: None, ground });
                }
                for &r in &reacts {
                    out.push(Script { hold, tilt, wait: 0, react: Some(r), ground });
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_truth_confusion() {
        if std::env::var("CHAIN_TRUTH").is_err() {
            return;
        }
        let reward = ChainDashParams { chain_window_s: 0.6, chain_bonus: 1.0, chain_cap: 4.0, min_gain: 100.0, monotone_tol: 50.0, low_boost_below: 15.0, low_boost_mult: 1.5, max_dodge_to_land_s: 0.25, ..Default::default() };
        for ts in [8u32, 4, 1] {
            let mut sc: Vec<Score> = (0..7).map(|_| Score::default()).collect();
            let (mut dodges_all, mut slow_flips, mut runs) = (0u32, 0u32, 0u32);
            let mut seq_len = [0u32; 6];
            let mut wraps = [0u32; 4]; // flip_time drops > 0.3 s by (prev flipped, now flipped): FF FT TF TT
            for script in grid(ts) {
                let mut v = Vec::new();
                run_with(ts, Some(script), Some(&mut v));
                runs += 1;
                let pairs = dodges(&v);
                dodges_all += pairs.len() as u32;
                slow_flips += pairs.iter().filter(|(d, l)| l - d > 30).count() as u32;
                let truth = chain_of(&pairs, 30, 60);
                // chain run lengths of the truth
                let mut len = 0usize;
                for l in &truth {
                    if l.1 == 0 && len > 0 { seq_len[len.min(5)] += 1; len = 0; }
                    len += 1;
                }
                if len > 0 { seq_len[len.min(5)] += 1; }
                let slack = ts as usize;
                for w in v.windows(2) {
                    let (a, b) = (&w[0].cars[0], &w[1].cars[0]);
                    if b.flip_time + 0.3 < a.flip_time {
                        wraps[usize::from(a.has_flipped) * 2 + usize::from(b.has_flipped)] += 1;
                    }
                }
                if std::env::var("CHAIN_DEBUG").is_ok() && ts == 1 {
                    let det = trainer(&v, 1, ChainDashParams { max_dodge_to_land_s: 0.25, ..ChainDashParams::default() });
                    for d in det.iter().filter(|d| !truth.iter().any(|t| t.0 == d.0)).take(3) {
                        eprintln!("FP at {} (script {script:?}); truth pairs near: {:?}", d.0, pairs.iter().filter(|p| p.1 + 80 > d.0 && p.0 < d.0 + 5).collect::<Vec<_>>());
                        for k in d.0.saturating_sub(45)..(d.0 + 3).min(v.len()) {
                            let c = &v[k].cars[0];
                            eprintln!("    k {k} flipped {} flip_time {:.3} wheels {:?} ball {} z {:.1} hs {:.0}", c.has_flipped, c.flip_time, c.wheels_with_contact, c.wheels_on_ball, c.pos.z, c.vel.truncate().length());
                        }
                    }
                }
                score(&mut sc[0], &truth, &trainer(&v, ts as usize, ChainDashParams { max_dodge_to_land_s: 0.25, ..ChainDashParams::default() }), slack);
                score(&mut sc[1], &chain_of(&pairs, 30, 72), &trainer(&v, ts as usize, reward.clone()), slack);
                for o in 0..4 {
                    score(&mut sc[2 + usize::from(o > 0)], &truth, &replay_a(&v, o), 4);
                    score(&mut sc[4 + usize::from(o > 0)], &truth, &replay_b(&pairs, o), 4);
                }
            }
            eprintln!("  flip_time wrap counts (prev,now has_flipped) FF {} FT {} TF {} TT {}", wraps[0], wraps[1], wraps[2], wraps[3]);
            let minutes = f64::from(runs) * crate::chain_feasibility::SECONDS / 60.0;
            eprintln!("ts {ts}: {runs} scripts x {} s; dodges that landed {dodges_all} (dodge->land > 0.25 s: {slow_flips}); truth wavedash-run lengths 1..5+: {:?}", crate::chain_feasibility::SECONDS, &seq_len[1..]);
            show("trainer metric (0.25/0.5)", &sc[0], minutes);
            show("trainer reward V2d(0.6)", &sc[1], minutes);
            show("replay A phase0", &sc[2], minutes);
            show("replay A phase1-3 (x3)", &sc[3], minutes * 3.0);
            show("replay B phase0", &sc[4], minutes);
            show("replay B phase1-3 (x3)", &sc[5], minutes * 3.0);
        }
    }
}
