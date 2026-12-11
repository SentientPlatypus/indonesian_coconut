//! The pieces of the 1 s planner that need no net or arena (Emmett's spec, planner_1s_spec_emmett.md): the ball-physics
//! goal-within-horizon leaf term, candidate selection (PPO top-k + keep-current + Gumbel tail) and the override margin.
//! The rollouts, inference and eval loop live in the 'planner-bench' subcommand of the train bin.

const R: f32 = 91.25;
const GOAL_Y: f32 = 5120.0;
const GOAL_HALF_W: f32 = 893.0;
const GOAL_H: f32 = 642.0;
const CEIL: f32 = 2044.0;
const GRAVITY: f32 = -650.0;
const E: f32 = 0.6;

/// Ball-only physics (gravity, floor / wall / ceiling bounces with restitution 0.6; no cars, no drag, no wall curves):
/// +(1 - 0.5 t/H) if the ball enters the goal of the team that attacks toward +y * `sign` first within `horizon_s` seconds, the same
/// negated for the other goal, else +-0.5 * (final y along the attack axis / 5120). Matches tools/ball_mix.py ball_term
/// (dt = 1/60), which scored it against the critic on Chiefs' real shot states.
// shortcut: no car contact and straight walls (no corner curve), when the leaf is the ball only after a touch: roll the arena instead.
#[must_use]
pub fn ball_term(pos: [f32; 3], vel: [f32; 3], sign: f32, horizon_s: f32) -> f32 {
    let dt = 1.0 / 60.0;
    let ([mut x, mut y, mut z], [mut vx, mut vy, mut vz]) = (pos, vel);
    let steps = (horizon_s / dt) as usize;
    for k in 0..steps {
        vz += GRAVITY * dt;
        (x, y, z) = (x + vx * dt, y + vy * dt, z + vz * dt);
        let in_mouth = x.abs() < GOAL_HALF_W && z < GOAL_H;
        if in_mouth && y.abs() > GOAL_Y + R {
            let t = (k + 1) as f32 * dt;
            return y.signum() * sign * (1.0 - 0.5 * t / horizon_s);
        }
        if x > 4096.0 - R {
            (x, vx) = (2.0 * (4096.0 - R) - x, -E * vx);
        } else if x < -4096.0 + R {
            (x, vx) = (2.0 * (-4096.0 + R) - x, -E * vx);
        }
        if !in_mouth {
            if y > GOAL_Y - R {
                (y, vy) = (2.0 * (GOAL_Y - R) - y, -E * vy);
            } else if y < -GOAL_Y + R {
                (y, vy) = (2.0 * (-GOAL_Y + R) - y, -E * vy);
            }
        }
        if z < R {
            (z, vz) = (2.0 * R - z, -E * vz);
        } else if z > CEIL - R {
            (z, vz) = (2.0 * (CEIL - R) - z, -E * vz);
        }
    }
    0.5 * (sign * y / GOAL_Y).clamp(-1.0, 1.0)
}

/// Candidate root actions: the top `k` of `logits` (PPO order, index 0 = argmax), then `keep` (the current action) if not already
/// there, then `m` more from the rest by Gumbel top-k (`noise` = one Gumbel draw per action, so the tail is sampled without replacement
/// from softmax(logits)). Unique, argmax first.
#[must_use]
pub fn candidates(logits: &[f32], keep: usize, k: usize, m: usize, noise: &[f32]) -> Vec<usize> {
    assert_eq!(logits.len(), noise.len(), "one Gumbel draw per action");
    assert!(keep < logits.len(), "keep action out of range");
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let mut out: Vec<usize> = order.iter().copied().take(k.max(1)).collect();
    if !out.contains(&keep) {
        out.push(keep);
    }
    let mut rest: Vec<usize> = order.into_iter().filter(|a| !out.contains(a)).collect();
    rest.sort_by(|&a, &b| (logits[b] + noise[b]).total_cmp(&(logits[a] + noise[a])));
    out.extend(rest.into_iter().take(m));
    out
}

/// Override margin: index of the best score, unless it beats `scores[0]` (the PPO argmax candidate) by less than `margin`, then 0.
#[must_use]
pub fn choose(scores: &[f32], margin: f32) -> usize {
    let best = (0..scores.len()).max_by(|&i, &j| scores[i].total_cmp(&scores[j])).unwrap_or(0);
    if scores[best] - scores[0] >= margin { best } else { 0 }
}

/// Tick lengths of the rollout's policy decisions after the first step (`first` ticks): `stride` ticks each, the last one cut
/// at `horizon_ticks`. Stride 8 on a 120-tick horizon = 14 more decisions (15 forwards with the root); 16 = 7; 24 = 5.
#[must_use]
pub fn rollout_chunks(horizon_ticks: usize, first: usize, stride: usize) -> Vec<u8> {
    let stride = stride.clamp(1, 255);
    let mut out = Vec::new();
    let mut done = first;
    while done < horizon_ticks {
        let dt = stride.min(horizon_ticks - done);
        out.push(dt as u8);
        done += dt;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ball_term_matches_python() {
        // values from tools/ball_mix.py ball_term on the same inputs
        let cases: [([f32; 3], [f32; 3], f32, f32); 6] = [
            ([0.0, 0.0, 100.0], [0.0, 3000.0, 0.0], 1.0, 0.708_333),
            ([0.0, 0.0, 100.0], [0.0, 3000.0, 0.0], -1.0, -0.708_333),
            ([1500.0, 3000.0, 300.0], [-400.0, 1800.0, 200.0], 1.0, 0.293_115),
            ([-2500.0, -2000.0, 900.0], [300.0, -2600.0, 500.0], -1.0, 0.211_344),
            ([0.0, 2000.0, 100.0], [0.0, 0.0, 0.0], 1.0, 0.195_312),
            ([3000.0, 4500.0, 500.0], [1500.0, 1200.0, -300.0], 1.0, 0.310_693),
        ];
        for (p, v, s, want) in cases {
            let got = ball_term(p, v, s, 3.0);
            assert!((got - want).abs() < 0.02, "{p:?} {v:?}: {got} vs {want}");
        }
    }

    #[test]
    fn rollout_chunks_cover_the_horizon() {
        assert_eq!(rollout_chunks(120, 8, 8), vec![8u8; 14]);
        assert_eq!(rollout_chunks(120, 8, 16), vec![16u8; 7]);
        assert_eq!(rollout_chunks(120, 8, 24), vec![24, 24, 24, 24, 16]);
        assert!(rollout_chunks(8, 8, 16).is_empty()); // horizon = first step: no rollout decisions
        assert_eq!(rollout_chunks(120, 8, 0).iter().map(|&d| usize::from(d)).sum::<usize>(), 112); // stride 0 clamps to 1
    }

    #[test]
    fn candidates_and_margin() {
        let logits = [0.0, 3.0, 2.0, 1.0, -1.0, -2.0];
        let c = candidates(&logits, 5, 2, 1, &[0.0, 0.0, 0.0, 0.0, 9.0, 0.0]);
        assert_eq!(c, vec![1, 2, 5, 4]); // top-2, keep, then the Gumbel-favoured tail action
        assert_eq!(candidates(&logits, 2, 2, 0, &[0.0; 6]), vec![1, 2]); // keep already in the top-k
        assert_eq!(choose(&[1.0, 1.05, 0.2], 0.1), 0); // inside the margin: PPO
        assert_eq!(choose(&[1.0, 1.2, 0.2], 0.1), 1);
    }
}
