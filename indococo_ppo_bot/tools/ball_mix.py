#!/usr/bin/env python3
"""Planner leaf-score check (Emmett 2026-12-10): critic value alone vs a ball-physics goal-within-horizon term alone vs
their mix, on Chiefs' real shot / goal states (run/shots.csv from critic-gate drill-shots). Label: 'shooter team scores
within 3 s of the shot touch'. Prints markdown. Usage: ball_mix.py <shots.csv> <shot_goal_states.csv>"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, __import__('os').path.dirname(__file__))
from critic_gate import COLS, auc

R, GY, GX, GZ, CEIL, G, E = 91.25, 5120.0, 893.0, 642.0, 2044.0, -650.0, 0.6

def ball_term(bx, by, bz, vx, vy, vz, sign, horizon=3.0, dt=1 / 60):
    """+(1 - 0.5 t/H) if the ball (alone: gravity, floor / wall / ceiling bounces e=0.6, no cars, no drag) enters the goal
    of the team that attacks toward +y*sign first within H s, -(..) if it enters the other goal first, else 0.
    sign = +1 for team 0 (attacks +y). No goal: +-0.5 * (ball y at H along the attack axis / 5120). Vectorised over rows."""
    x, y, z, vx, vy, vz = (np.array(a, float) for a in (bx, by, bz, vx, vy, vz))
    n = len(x)
    out = np.zeros(n); done = np.zeros(n, bool)
    for k in range(int(horizon / dt)):
        vz = vz + G * dt
        x, y, z = x + vx * dt, y + vy * dt, z + vz * dt
        # goal: past the goal line inside the mouth
        inmouth = (np.abs(x) < GX) & (z < GZ)
        hit = (~done) & inmouth & (np.abs(y) > GY + R)
        t = (k + 1) * dt
        out = np.where(hit, np.sign(y) * sign * (1 - 0.5 * t / horizon), out)
        done |= hit
        # walls (side walls always; end walls except the goal mouth)
        m = x > 4096 - R; x = np.where(m, 2 * (4096 - R) - x, x); vx = np.where(m, -E * vx, vx)
        m = x < -4096 + R; x = np.where(m, 2 * (-4096 + R) - x, x); vx = np.where(m, -E * vx, vx)
        endw = ~inmouth
        m = endw & (y > GY - R); y = np.where(m, 2 * (GY - R) - y, y); vy = np.where(m, -E * vy, vy)
        m = endw & (y < -GY + R); y = np.where(m, 2 * (-GY + R) - y, y); vy = np.where(m, -E * vy, vy)
        m = z < R; z = np.where(m, 2 * R - z, z); vz = np.where(m, -E * vz, vz)
        m = z > CEIL - R; z = np.where(m, 2 * (CEIL - R) - z, z); vz = np.where(m, -E * vz, vz)
    # soft part: where the ball ends up (field position along the attack axis), only where no goal happened inside H
    soft = 0.5 * np.clip(sign * y / GY, -1, 1)
    return np.where(done, out, soft)

def selftest():
    # a ball rolling straight at the +y goal from midfield scores for team 0, against team 1
    t0 = ball_term([0], [0], [100], [0], [3000], [0], 1.0)[0]
    t1 = ball_term([0], [0], [100], [0], [3000], [0], -1.0)[0]
    assert t0 > 0.4 and t1 < -0.4, (t0, t1)
    assert ball_term([0], [0], [100], [0], [0], [0], 1.0)[0] == 0.0 and ball_term([0], [2000], [100], [0], [0], [0], 1.0)[0] > 0.1
    print("selftest ok")

if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        selftest(); sys.exit()
    df = pd.read_csv(sys.argv[1], header=None, names=COLS)
    st = pd.read_csv(sys.argv[2])[["event_id", "offset_s", "source", "mode", "label", "goal_dt_s"]]
    d = df[df["mode"] == "drill-shots"].copy()
    d["event_id"] = d.seed_key.str.split("@").str[0]; d["off"] = d.seed_key.str.split("@").str[1].astype(float)
    d["role"] = np.where(d.team == d.def_team, "def", "att")
    # attacker team index: the attacker's team (the row with role att)
    a = d[d.role == "att"].groupby(["event_id", "off"]).agg(v_att=("v_a", "mean"), vd_att=("v_b", "mean"), team=("team", "first"),
        bx=("bx", "first"), by=("by", "first"), bz=("bz", "first"), bvx=("bvx", "first"), bvy=("bvy", "first"), bvz=("bvz", "first"))
    f = d[d.role == "def"].groupby(["event_id", "off"]).agg(v_def=("v_a", "mean"), vd_def=("v_b", "mean"))
    g = a.join(f).reset_index().merge(st.rename(columns={"offset_s": "off"}), on=["event_id", "off"])
    g["goal"] = g.label == "goal_within_3s"
    sgn = np.where(g.team == 0, 1.0, -1.0)
    g["ball"] = ball_term(g.bx, g.by, g.bz, g.bvx, g.bvy, g.bvz, sgn)
    # the planner scores for the car it drives: att-view = V_att + w*ball, def-view = -(V_def) - w*(-ball)... both predict 'attacker scores'
    rng = np.random.default_rng(0)
    def cell(x, y):
        a_ = auc(x, y); vals = []
        for _ in range(200):
            i = rng.integers(0, len(x), len(x)); v = auc(x[i], y[i])
            if not np.isnan(v): vals.append(v)
        return f"{a_:.3f} [{np.percentile(vals, 2.5):.2f},{np.percentile(vals, 97.5):.2f}]"
    print("AUC for 'shooter team scores within 3 s of the touch' (95% event-bootstrap CI). critic = V2g2 value, z-scored over the table; ball = the goal-within-3 s ball-physics term (shooter team's sign); mix_w = z(critic) + w * ball * 2 (ball in [-1,1] scaled to ~z units). n = events.\n")
    print("| view | offset s | n (goal/no) | critic only | ball only | mix w=0.5 | mix w=1 | mix w=2 | straight-line ballistic baseline |")
    print("|---|---|---|---|---|---|---|---|---|")
    xa = g.bx + g.bvx * 1.25
    g["h"] = np.where(g.team == 0, 1, -1) * (g.by + g.bvy * 1.25) - np.maximum(0.0, np.abs(xa) - 893.0) * 2.0
    for off in (0.0, -0.5, -1.0, -1.5):
        for view, col, s in (("att", "v_att", 1.0), ("def", "v_def", -1.0)):
            q = g[g.off == off].dropna(subset=[col])
            if len(q) < 10: continue
            y = q.goal.to_numpy(); crit = s * q[col].to_numpy(); z = (crit - crit.mean()) / (crit.std() + 1e-9); b = 2.0 * q.ball.to_numpy()
            row = [cell(crit, y), cell(b, y)] + [cell(z + w * b, y) for w in (0.5, 1, 2)] + [cell(q.h.to_numpy(), y)]
            print(f"| {view} | {off} | {len(q)} ({int(y.sum())}/{int((~y).sum())}) | " + " | ".join(row) + " |")
