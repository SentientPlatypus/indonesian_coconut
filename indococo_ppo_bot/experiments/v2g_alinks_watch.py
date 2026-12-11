#!/usr/bin/env python3
"""V2g A-link side watcher (Emmett, 2026-12-07). Runs in tmux `v2g_alinks` under `taskset -c 24-31 nice -n 19`.

For each new $X/logs/mid.jsonl row (only the newest if several are pending): h2h of that row's checkpoint vs TM13
with the analysis binary (A-link counter + hop pay), 1000 / 600 / 400 games (1v1 / 2v2 / 3v3), 8 threads, then one
row appended to $X/logs/alinks.jsonl. First row = the V2d 74841M baseline (copied from exp_V2g or from out5).
X (INDOCOCO_WATCH_X, default /home/ubuntu/ippo_runs/exp_V2g2) and the mid tag (INDOCOCO_WATCH_TAG, default V2g2_mid)
are env overrides so the same watcher can follow V2g2 after V2g stops.
A link: dodge in floor pose within 0.60 s of a floor landing, no jump since that landing (src/dodge_split.rs).
Gates on the pooled A-link rate (A links / car-minute over the three modes) vs V2d:
  +0.5B: >= 2x V2d;  +1B: >= 3x V2d and mean A-chain length >= 1.5.
The old tick-link counter (tick_links_per_car_min) is kept beside it.
Each mid also logs the policy's A-link press pose (dodge_split A_links_nojump): |roll| p50/p90, |roll rate|
p50, share of consecutive same-chain A links whose roll-rate sign flips, z and vz at the press, pop-off to landing.
"""
import json, os, subprocess, sys, time

X = os.environ.get("INDOCOCO_WATCH_X", "/home/ubuntu/ippo_runs/exp_V2g2")
MID_TAG = os.environ.get("INDOCOCO_WATCH_TAG", "V2g2_mid")
V = "/opt/dlami/nvme/v2/v2g_ana"
BE = os.environ.get("INDOCOCO_WATCH_BIN", "/opt/dlami/nvme/v2/v2g_analysis_bin/indococo-train-ana7")
TM13 = X + "/opponents/TM13"
MID, OUT = X + "/logs/mid.jsonl", X + "/logs/alinks.jsonl"
WD = os.path.join(V, "watch_" + os.path.basename(X.rstrip("/")))
START0 = 74_841_200_000
MODES = [(1, 1000), (2, 600), (3, 400)]
THREADS = 8
BASE_DIR, BASE_TAG = V + "/out5", "v2d"
ENV = dict(INDOCOCO_OBS_EXT="1", INDOCOCO_OBS_TEAM="1", INDOCOCO_OBS_PRED="1", INDOCOCO_OBS_WHEELS="1",
           RLGYMPPO_DASH_MACRO="1", INDOCOCO_V2E_OBS="0", INDOCOCO_V2E_LINK_TRIGGER="0", INDOCOCO_V2E_CHAIN="1",
           INDOCOCO_V2E_OBS_AUG="0", INDOCOCO_HOP_PAY="1", H2H_REWARD_CONFIG=X + "/v2_rewards.toml")


def rows(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a row being written
    return out



def press_pose(d):
    """A-link press-pose summary from dodge_split_a.A_links_nojump (side a = the checkpoint)."""
    a = (d.get("dodge_split_a") or {}).get("A_links_nojump") or {}
    def q(block, key):
        v = (a.get(block) or {}).get(key)
        return v
    n = a.get("n") or 0
    return {
        "n": n,
        "abs_roll_p50": q("press_abs_roll_deg", "p50"), "abs_roll_p90": q("press_abs_roll_deg", "p90"),
        "abs_roll_rate_p50": q("press_abs_roll_rate", "p50"),
        "roll_rate_sign_flip_share": a.get("roll_rate_sign_flip_share"),
        "roll_rate_sign_flip_n": a.get("roll_rate_sign_flip_n"),
        "z_p50": q("press_z", "p50"), "vz_p50": q("press_vz", "p50"),
        "pop_to_landing_rate": a.get("pop_to_landing_rate"),
    }


def pooled_press(modes):
    """n-weighted means of the per-mode press-pose quantiles / rates (not a true pooled quantile)."""
    items = [m.get("press_pose") or {} for m in modes.values()]
    n = sum(p.get("n") or 0 for p in items)
    def wavg(key):
        s = w = 0.0
        for p in items:
            v, k = p.get(key), p.get("n") or 0
            if v is not None and k:
                s += float(v) * k; w += k
        return (s / w) if w else None
    return {"n": n, "abs_roll_p50": wavg("abs_roll_p50"), "abs_roll_p90": wavg("abs_roll_p90"),
            "abs_roll_rate_p50": wavg("abs_roll_rate_p50"),
            "roll_rate_sign_flip_share": wavg("roll_rate_sign_flip_share"),
            "roll_rate_sign_flip_n": sum(p.get("roll_rate_sign_flip_n") or 0 for p in items),
            "z_p50": wavg("z_p50"), "vz_p50": wavg("vz_p50"), "pop_to_landing_rate": wavg("pop_to_landing_rate")}


def mode_summary(d):
    """One h2h output (side a = the checkpoint) -> the A-link numbers."""
    a = d.get("alinks_a", 0)
    rate = d.get("alinks_per_car_min_a", 0.0)
    hop = d.get("hop_pay_a", {})
    return {
        "games": d.get("games"), "win_rate": d.get("wins", 0) / max(1, d.get("games", 1)),
        "alinks": a, "alinks_per_car_min": rate, "car_min": (a / rate) if rate > 0 else None,
        "alink_chain_starts": d.get("alink_chain_starts_a"), "alink_mean_chain_len": d.get("alink_mean_chain_len_a"),
        "alink_chain_hist_1_to_8plus": d.get("alink_chain_hist_1_to_8plus_a"),
        "old_tick_links_per_car_min": d.get("tick_links_per_car_min_a"),
        "hop_links": hop.get("links"), "hop_links_jumped": hop.get("links_jumped"),
        "hop_links_jumped_paid": hop.get("links_jumped_paid"), "hop_pay_jumped": hop.get("pay_jumped"),
        "hop_pay_nojump": hop.get("pay_nojump"),
        "press_pose": press_pose(d),
    }


def pooled(modes):
    a = sum(m["alinks"] for m in modes.values())
    cm = sum(m["car_min"] or 0.0 for m in modes.values())
    s = sum(m["alink_chain_starts"] or 0 for m in modes.values())
    # mean chain length (S + L) / S pooled: L = A links counted in chains = sum(hist_k * (k-1))
    l = sum(sum(c * k for k, c in enumerate(m["alink_chain_hist_1_to_8plus"] or [])) for m in modes.values())
    out = {"alinks": a, "car_min": cm, "alinks_per_car_min": a / cm if cm else 0.0,
           "alink_chain_starts": s, "alink_mean_chain_len": (s + l) / s if s else 0.0}
    out["press_pose"] = pooled_press(modes)
    return out


def h2h(ck, tag):
    os.makedirs(WD, exist_ok=True)
    modes = {}
    env = dict(os.environ, **ENV)
    for n, games in MODES:
        out = f"{WD}/{tag}_{n}v{n}.json"
        if not os.path.exists(out) or os.path.getsize(out) == 0:
            with open(WD + "/err.log", "a") as err:
                r = subprocess.run([BE, "h2h", ck, TM13, str(games), str(THREADS)], env=dict(env, INDOCOCO_TEAM_SIZE=str(n)),
                                   cwd="/home/ubuntu/indonesian_coconut", stdout=subprocess.PIPE, stderr=err, text=True)
            lines = [x for x in r.stdout.splitlines() if x.strip().startswith("{")]
            if r.returncode != 0 or not lines:
                print(f"{time.ctime()} h2h {tag} {n}v{n} failed rc {r.returncode}", flush=True)
                return None
            open(out, "w").write(lines[-1] + "\n")
        modes[f"{n}v{n}"] = mode_summary(json.load(open(out)))
    return modes


def append(row):
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"{time.ctime()} wrote {row.get('tag')} steps {row.get('steps')} pooled {row['pooled']} gate {row.get('gate')}", flush=True)


def baseline():
    for r in rows(OUT):
        if r.get("tag") == "V2d_baseline":
            return r
    files = [f"{BASE_DIR}/{BASE_TAG}_{n}v{n}.json" for n, _ in MODES]
    if not all(os.path.exists(f) and os.path.getsize(f) > 0 for f in files):
        return None
    modes = {f"{n}v{n}": mode_summary(json.load(open(f))) for (n, _), f in zip(MODES, files)}
    row = {"tag": "V2d_baseline", "ckpt": "/opt/dlami/nvme/v2/v2g_target/v2d_74841M", "steps": START0,
           "rel_B": 0.0, "modes": modes, "pooled": pooled(modes), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    append(row)
    return row


def gate(rel, p, base):
    b = base["pooled"]["alinks_per_car_min"]
    ratio = p["alinks_per_car_min"] / b if b > 0 else None
    g = {"ratio_vs_v2d": ratio, "v2d_alinks_per_car_min": b}
    if rel >= 1.0:
        g["gate"] = "+1B"
        g["pass"] = bool(ratio is not None and ratio >= 3.0 and p["alink_mean_chain_len"] >= 1.5)
    elif rel >= 0.5:
        g["gate"] = "+0.5B"
        g["pass"] = bool(ratio is not None and ratio >= 2.0)
    return g


def main():
    print(f"{time.ctime()} watcher up pid {os.getpid()} X={X} tag={MID_TAG}", flush=True)
    while True:
        base = baseline()
        if base is None:
            time.sleep(60)
            continue
        last = max([r.get("steps", 0) for r in rows(OUT) if r.get("tag") == MID_TAG], default=0)
        todo = [r for r in rows(MID) if r.get("ckpt") and r.get("steps", 0) > last]
        if not todo:
            time.sleep(60)
            continue
        r = todo[-1]
        skipped = [t["steps"] for t in todo[:-1]]
        steps, ck = r["steps"], r["ckpt"]
        print(f"{time.ctime()} running {ck} steps {steps} (skipped {skipped})", flush=True)
        modes = h2h(ck, f"v2g_{steps}")
        if modes is None:
            time.sleep(300)
            continue
        rel = (steps - START0) / 1e9
        p = pooled(modes)
        append({"tag": MID_TAG, "ckpt": ck, "steps": steps, "rel_B": rel, "skipped_mid_rows": skipped,
                "modes": modes, "pooled": p, "gate": gate(rel, p, base), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        if any(rows(MID)[-1:]) and rows(MID)[-1]["steps"] != steps:
            print(f"{time.ctime()} note: a newer mid row landed while this one ran", flush=True)


if __name__ == "__main__":
    sys.exit(main())
