#!/usr/bin/env python3
"""Offline critic gate analysis (Emmett's 1 s planner spec, 2026-12-10). Reads the CSVs of
'indococo-train critic-gate' (header in COLS) and prints markdown tables: AUC of critic value vs a goal for / against
within W s (episode-bootstrap 95% CI), value separation, calibration deciles, the Galactus drill danger check, and the
real-replay seed outcomes. Usage: critic_gate.py <gate dir> <events dir parent> > tables.md"""
import sys, glob, os
import numpy as np, pandas as pd

COLS = "mode,ep,step,tick,car,team,v_a,v_b,bx,by,bz,bvx,bvy,bvz,cx,cy,cz,cvx,cvy,cvz,boost,ox,oy,oz,seed_key,spot,offset_s,t_hit,t_s,def_team,goal_dt_ticks,goal_team,end_tick,end_kind,conceded,touched_first,attack_hit_s".split(",")
HZ = 120.0
CRIT = {"v_a": "V2g2", "v_b": "V2d"}
GOAL_THRESH = 0.75  # go/no-go AUC bar (see the write-up)


def auc(score, pos):
    """Mann-Whitney AUC of score for the boolean pos (ties averaged); NaN if a class is empty."""
    pos = np.asarray(pos, bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(np.asarray(score, float)).rank(method="average").to_numpy()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_auc(df, col, label, sign=1.0, n=100, seed=0):
    """AUC (+95% episode-bootstrap CI) of sign*df[col] for df[label]."""
    a = auc(sign * df[col].to_numpy(), df[label].to_numpy())
    if np.isnan(a):
        return a, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    groups = {k: g[[col, label]].to_numpy() for k, g in df.groupby(["mode", "ep"])}
    keys = list(groups)
    if len(keys) < 5:
        return a, float("nan"), float("nan")
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        m = np.concatenate([groups[keys[i]] for i in pick])
        v = auc(sign * m[:, 0], m[:, 1] > 0.5)
        if not np.isnan(v):
            vals.append(v)
    return a, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def load(pattern):
    fs = sorted(glob.glob(pattern))
    return pd.concat([pd.read_csv(f, header=None, names=COLS) for f in fs], ignore_index=True) if fs else pd.DataFrame(columns=COLS)


def prep_selfplay(df):
    att = np.where(df.team == 0, 1.0, -1.0)
    df = df.copy()
    df["y"] = att * df.by
    df["vy"] = att * df.bvy
    df["spd"] = np.sqrt(df.bvx ** 2 + df.bvy ** 2 + df.bvz ** 2)
    # ballistic baseline: where the ball is in 1.25 s on a straight line (no walls / cars / gravity), as a goal-mouth score
    xa = df.bx + df.bvx * 1.25
    off = np.maximum(0.0, np.abs(xa) - 893.0) * 2.0
    df["h_for"] = df.y + df.vy * 1.25 - off
    df["h_against"] = -df.y - df.vy * 1.25 - off
    has = df.goal_dt_ticks >= 0
    for W in (1.0, 1.5):
        w = W * HZ
        inwin = has & (df.goal_dt_ticks <= w)
        valid = inwin | (df.goal_dt_ticks > w) | ((~has) & (df.end_tick - df.tick >= w))
        df[f"valid{W}"] = valid
        df[f"for{W}"] = inwin & (df.goal_team == df.team)
        df[f"against{W}"] = inwin & (df.goal_team != df.team)
    cats = {
        "all": np.ones(len(df), bool),
        "kickoff (first 4 s)": (df.tick < 4 * HZ).to_numpy(),
        "shot (ball in attacking third, heading to goal)": ((df.y > 1700) & (df.vy > 500)).to_numpy(),
        "boom (ball >= 2300 uu/s, >= 1200 toward goal)": ((df.spd >= 2300) & (df.vy >= 1200) & (df.y > -1500)).to_numpy(),
        "defense (ball in our half heading to our goal)": ((df.y < -1500) & (df.vy < -300)).to_numpy(),
        "open play (rest)": ~(((df.y > 1700) & (df.vy > 500)) | ((df.spd >= 2300) & (df.vy >= 1200) & (df.y > -1500)) | ((df.y < -1500) & (df.vy < -300)) | (df.tick < 4 * HZ)).to_numpy(),
    }
    return df, cats


def table_selfplay(df, cats, title):
    out = [f"### {title}", "", "AUC of critic value for a goal FOR the car's team / AGAINST it (AUC of -value) within the window; 95% CI by episode bootstrap. n = rows (pos for / pos against).", "",
           "| category | W | rows | pos for | pos against | " + " | ".join(f"{c} AUC for | {c} AUC against" for c in CRIT.values()) + " | ballistic baseline for | ballistic baseline against |", "|---|---|---|---|---|" + "---|---|" * len(CRIT) + "---|---|"]
    for cat, m in cats.items():
        for W in (1.0, 1.5):
            d = df[m & df[f"valid{W}"].to_numpy()]
            if len(d) == 0:
                continue
            cells = []
            for col in CRIT:
                af = boot_auc(d.assign(l=d[f"for{W}"].astype(float)), col, "l", 1.0)
                aa = boot_auc(d.assign(l=d[f"against{W}"].astype(float)), col, "l", -1.0)
                f = lambda t: "n/a" if np.isnan(t[0]) else f"{t[0]:.3f} [{t[1]:.2f},{t[2]:.2f}]"
                cells += [f(af), f(aa)]
            cells += [f(boot_auc(d.assign(l=d[f"for{W}"].astype(float)), "h_for", "l", 1.0, n=30)), f(boot_auc(d.assign(l=d[f"against{W}"].astype(float)), "h_against", "l", 1.0, n=30))]
            out.append(f"| {cat} | {W} | {len(d)} | {int(d[f'for{W}'].sum())} | {int(d[f'against{W}'].sum())} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def separation(df, cats, title):
    out = [f"### {title}: value separation (W = 1.5 s)", "", "| category | critic | mean V goal-for | mean V goal-against | mean V no goal | d (for vs none) | d (against vs none) | AUC for-vs-against |", "|---|---|---|---|---|---|---|---|"]
    for cat, m in cats.items():
        d = df[m & df["valid1.5"].to_numpy()]
        for col, nm in CRIT.items():
            f, a = d[d["for1.5"]][col], d[d["against1.5"]][col]
            nn = d[~d["for1.5"] & ~d["against1.5"]][col]
            if len(nn) < 5:
                continue
            sd = d[col].std() or 1.0
            both = d[d["for1.5"] | d["against1.5"]]
            ab = auc(both[col].to_numpy(), both["for1.5"].to_numpy()) if len(both) else float("nan")
            fm = lambda s: "n/a" if len(s) == 0 else f"{s.mean():.3f} (n={len(s)})"
            dd = lambda s: "n/a" if len(s) < 3 else f"{(s.mean() - nn.mean()) / sd:+.2f}"
            out.append(f"| {cat} | {nm} | {fm(f)} | {fm(a)} | {nn.mean():.3f} | {dd(f)} | {dd(a)} | {'n/a' if np.isnan(ab) else f'{ab:.3f}'} |")
    return "\n".join(out)


def calibration(df, cats, cat, col, W=1.5, k=5):
    d = df[cats[cat] & df[f"valid{W}"].to_numpy()].copy()
    d["b"] = pd.qcut(d[col], k, duplicates="drop")
    g = d.groupby("b", observed=True).agg(n=(col, "size"), v=(col, "mean"), p_for=(f"for{W}", "mean"), p_against=(f"against{W}", "mean"))
    return g


def table_calib(df, cats, title):
    out = [f"### {title}: calibration by value quintile (W = 1.5 s; P(goal for) / P(goal against) per bucket)", ""]
    for cat in ("shot (ball in attacking third, heading to goal)", "boom (ball >= 2300 uu/s, >= 1200 toward goal)", "defense (ball in our half heading to our goal)", "all"):
        for col, nm in CRIT.items():
            g = calibration(df, cats, cat, col)
            out.append(f"**{cat} / {nm}**  " + "; ".join(f"Q{i + 1}: V={r.v:.2f} n={int(r.n)} for={r.p_for:.3f} against={r.p_against:.3f}" for i, r in enumerate(g.itertuples())))
            out.append("")
    return "\n".join(out)


def prep_drill(df):
    df = df.copy()
    df["rem"] = df.t_hit - df.t_s  # seconds until the attacker's recorded hit
    c = (df.conceded == 1) & (df.end_kind == "goal")
    dt = np.where(c, df.goal_dt_ticks / HZ, np.inf)
    df["dt_conc"] = dt
    for W in (1.0, 1.5, 2.0, 3.0):
        df[f"conc{W}"] = c & (dt <= W)
        # a row is valid unless the episode ended (no goal) inside the window
        df[f"valid{W}"] = c | ((df.end_tick - df.tick) / HZ >= W) | (df.end_kind == "goal")
    return df


def table_drill(df, title):
    out = [f"### {title}", "", "AUC of -value (low value = danger) for 'we concede within W s of this row' on Galactus drill rollouts (V2g2 defends, Galactus port attacks). Rows = every step of every episode; by seconds before the attacker's recorded hit.", "",
           "| rows from | W | rows | episodes | conceded rows | V2g2 AUC | V2d AUC |", "|---|---|---|---|---|---|---|"]
    bands = [("all steps", df.rem > -99), ("0-1.5 s before the hit", (df.rem >= 0) & (df.rem <= 1.5)), ("1.0-1.5 s before the hit", (df.rem >= 1.0) & (df.rem <= 1.5)), ("t0 (drill start)", df.t_s == 0)]
    for nm, m in bands:
        for W in (1.0, 1.5, 3.0):
            d = df[m & df[f"valid{W}"]]
            if len(d) == 0 or d[f"conc{W}"].sum() == 0:
                continue
            cells = []
            for col in CRIT:
                a = boot_auc(d.assign(l=d[f"conc{W}"].astype(float)), col, "l", -1.0, n=60)
                cells.append("n/a" if np.isnan(a[0]) else f"{a[0]:.3f} [{a[1]:.2f},{a[2]:.2f}]")
            out.append(f"| {nm} | {W} | {len(d)} | {d.groupby(['mode', 'ep']).ngroups} | {int(d[f'conc{W}'].sum())} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def table_notouch(df, ref, title):
    """Do the critics flag danger when our car never touches the ball? Episode level, value at 1.0-1.5 s before the hit,
    as a percentile of the self-play distribution of the defender's value (ball heading to our goal rows)."""
    out = [f"### {title}", "", "Episode groups by outcome; V = mean value over rows 1.0-1.5 s before the attacker's hit, and its percentile in the self-play 'defense' reference (ball in own half heading to own goal). A critic that flags danger gives conceded/no-touch episodes a low percentile.", "",
           "| group | episodes | " + " | ".join(f"{c} mean V | {c} pct" for c in CRIT.values()) + " |", "|---|---|" + "---|---|" * len(CRIT)]
    band = df[(df.rem >= 1.0) & (df.rem <= 1.5)]
    ep = band.groupby(["mode", "ep"]).agg(v_a=("v_a", "mean"), v_b=("v_b", "mean"), end=("end_kind", "first"), conc=("conceded", "first"), touched=("touched_first", "first"))
    groups = {
        "conceded, our car never touched first": (ep.conc == 1) & (ep.touched == 0),
        "conceded, touched first": (ep.conc == 1) & (ep.touched == 1),
        "not conceded (save / clear / timeout)": ep.conc == 0,
    }
    for nm, m in groups.items():
        g = ep[m]
        if len(g) == 0:
            continue
        cells = []
        for col in CRIT:
            pct = np.mean([(ref[col] < v).mean() for v in g[col]])
            cells.append(f"{g[col].mean():.3f} | {100 * pct:.0f}%")
        out.append(f"| {nm} | {len(g)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def table_real(df, root, title):
    """t0 value on the replay 'actual' spot vs the real outcome (events.csv, 8 s outcome flags)."""
    out = [f"### {title}", "", "AUC of -value at t0 (the replay's own state, our car where it really was) for the REAL outcome 'Galactus scored within 8 s without our touch'; one point per seed (mean over repeat draws).", "",
           "| set | seeds | real goals | V2g2 AUC | V2d AUC | mean V2g2 goal / no goal | mean V2d goal / no goal |", "|---|---|---|---|---|---|---|"]
    for set_, ev, col in (("musty", "galactus_musty_seeds/events.csv", "gal_goal_within_8s_no_opp_touch"), ("double_tap", "galactus_doubletap_seeds/events.csv", "gal_goal_within_8s_no_our_touch")):
        e = pd.read_csv(os.path.join(root, ev)).set_index("event_id")[col]
        d = df[(df["mode"] == f"drill-{set_}") & (df.t_s == 0) & (df.spot == "actual")].copy()
        if d.empty:
            continue
        d["event_id"] = d.seed_key.str.split(":").str[1] if set_ == "musty" else d.seed_key.str.extract(r":([^:]+):")[0]
        d["real"] = d.event_id.map(e)
        d = d.dropna(subset=["real"])
        g = d.groupby("seed_key").agg(v_a=("v_a", "mean"), v_b=("v_b", "mean"), real=("real", "first"), off=("offset_s", "first"))
        if g.real.sum() == 0 or g.real.sum() == len(g):
            out.append(f"| {set_} | {len(g)} | {int(g.real.sum())} | n/a | n/a | | |")
            continue
        aa, ab = auc(-g.v_a, g.real > 0.5), auc(-g.v_b, g.real > 0.5)
        mm = lambda c: f"{g[g.real > 0.5][c].mean():.3f} / {g[g.real <= 0.5][c].mean():.3f}"
        out.append(f"| {set_} | {len(g)} | {int(g.real.sum())} | {aa:.3f} | {ab:.3f} | {mm('v_a')} | {mm('v_b')} |")
    return "\n".join(out)


def table_shots(df, root, title):
    """Chiefs' real shot / goal states (critic_check_shots): the critic's value at -0.5 / -1.0 / -1.5 s before the shot
    touch vs 'the shooter's team scores within 3 s of the touch'. One point per (event, offset) (mean over repeat draws).
    V_att = critic value of the shooter's car (attacker, always attacking +y), V_def = the defender car's; the other cars
    of 2v2 / 3v3 are absent (1v1 arena), boost pads default."""
    st = pd.read_csv(os.path.join(root, "critic_check_shots", "shot_goal_states.csv"))[["event_id", "offset_s", "source", "mode", "label", "goal_dt_s", "ball_pos_x", "ball_pos_y", "ball_vel_x", "ball_vel_y"]]
    d = df[df["mode"] == "drill-shots"].copy()
    d["event_id"] = d.seed_key.str.split("@").str[0]
    d["off"] = d.seed_key.str.split("@").str[1].astype(float)
    d["role"] = np.where(d.team == d.def_team, "def", "att")
    g = d.pivot_table(index=["event_id", "off"], columns="role", values=["v_a", "v_b"], aggfunc="mean")
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g = g.reset_index().merge(st.rename(columns={"offset_s": "off"}), on=["event_id", "off"])
    g["goal"] = g.label == "goal_within_3s"
    g["goal2"] = g.goal_dt_s.notna() & (g.goal_dt_s <= 1.0)  # goal within ~2 s of the row at -1.0 s
    xa = g.ball_pos_x + g.ball_vel_x * 1.25
    g["h"] = g.ball_pos_y + g.ball_vel_y * 1.25 - np.maximum(0.0, np.abs(xa) - 893.0) * 2.0
    out = [f"### {title}", "", "AUC (episode-free: one point per event; 95% CI by event bootstrap) of the critic value for the real label 'shooter team scores within 3 s of the shot touch'. att = V(shooter car) vs goal, def = -V(defender car) vs goal, ballistic = 1.25 s straight-line ball baseline. n = events (goals / no-goals).", "",
           "| group | offset s | n (goal/no) | V2g2 att | V2g2 def | V2d att | V2d def | ballistic baseline |", "|---|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    def cell(x, y, sign):
        a = auc(sign * x, y)
        if np.isnan(a):
            return "n/a"
        vals = []
        for _ in range(200):
            i = rng.integers(0, len(x), len(x))
            v = auc(sign * x[i], y[i])
            if not np.isnan(v):
                vals.append(v)
        return f"{a:.3f} [{np.percentile(vals, 2.5):.2f},{np.percentile(vals, 97.5):.2f}]"
    groups = [("all", g.source.notna())] + [(f"{s_} / {m}", (g.source == s_) & (g["mode"] == m)) for s_, m in sorted(set(zip(g.source, g["mode"])))] + [("titan_vs_disco (all modes)", g.source == "titan_vs_disco"), ("V2 (v2g2_realgame + v2f2)", g.source != "titan_vs_disco")]
    for nm, m in groups:
        for off in (0.0, -0.5, -1.0, -1.5):
            q = g[m & (g.off == off)].dropna(subset=["v_a_att", "v_a_def"])
            if len(q) < 10 or q.goal.sum() < 3 or (~q.goal).sum() < 3:
                if len(q):
                    out.append(f"| {nm} | {off} | {len(q)} ({int(q.goal.sum())}/{int((~q.goal).sum())}) | too few | | | | |")
                continue
            y = q.goal.to_numpy()
            out.append(f"| {nm} | {off} | {len(q)} ({int(q.goal.sum())}/{int((~q.goal).sum())}) | " + " | ".join([cell(q.v_a_att.to_numpy(), y, 1.0), cell(q.v_a_def.to_numpy(), y, -1.0), cell(q.v_b_att.to_numpy(), y, 1.0), cell(q.v_b_def.to_numpy(), y, -1.0), cell(q.h.to_numpy(), y, 1.0)]) + " |")
    q = g[g.off == -1.0].dropna(subset=["v_a_att"])
    out += ["", "Mean V2g2 value, goal vs no-goal events (att / def), offset -1.0: " + ", ".join(f"{nm}: goal {q[q.goal][c].mean():.2f} vs no {q[~q.goal][c].mean():.2f}" for nm, c in (("att", "v_a_att"), ("def", "v_a_def")))]
    return "\n".join(out)


def selftest():
    """auc on known data: perfect = 1, reversed = 0, ties = 0.5, one class empty = NaN."""
    assert auc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0 and auc([1, 2, 3, 4], [1, 1, 0, 0]) == 0.0
    assert auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5 and np.isnan(auc([1, 2], [0, 0]))
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        sys.exit(selftest())
    gd, root = sys.argv[1], sys.argv[2]
    parts = []
    refs = []
    for tag, pat in (("1v1 kickoff self-play", "sp_kick1"), ("1v1 default-mix self-play (random ball / car states)", "sp_def1"), ("2v2 kickoff self-play", "sp_kick2"), ("2v2 default-mix self-play", "sp_def2")):
        df = load(os.path.join(gd, pat + ".csv"))
        if df.empty:
            continue
        df, cats = prep_selfplay(df)
        parts += [table_selfplay(df, cats, tag), separation(df, cats, tag), table_calib(df, cats, tag)]
        refs.append(df[cats["defense (ball in our half heading to our goal)"]])
    ref = pd.concat(refs) if refs else pd.DataFrame(columns=["v_a", "v_b"])
    dr = load(os.path.join(gd, "dr_musty.csv")), load(os.path.join(gd, "dr_dt.csv"))
    for nm, d in zip(("musty", "double_tap"), dr):
        if d.empty:
            continue
        d = prep_drill(d)
        parts += [table_drill(d, f"Galactus {nm} drill (default spot mix, offsets -1.0/-1.5)"), table_notouch(d, ref, f"Galactus {nm} drill: danger flag on no-touch setups")]
    act = pd.concat([load(os.path.join(gd, "dr_musty_actual.csv")), load(os.path.join(gd, "dr_dt_actual.csv"))], ignore_index=True)
    if not act.empty:
        parts.append(table_real(act, root, "Real replay seeds (actual spot) vs real outcomes"))
    sh = load(os.path.join(gd, "shots.csv"))
    if not sh.empty:
        parts.append(table_shots(sh, root, "Real shot / goal states (Chiefs' critic_check_shots): critic value before the touch vs the real outcome"))
    print("\n\n".join(parts))
