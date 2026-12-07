#!/usr/bin/env python3
"""Dodge split tables (A: link-like floor-pose dodges within 0.6 s of a landing; B: other dodges), from `h2h` JSON.

  dodge_split_table.py out/v2g_1v1.json out/v2g_2v2.json ... out/v2d_1v1.json ...   # markdown (label = file stem)
  dodge_split_table.py --row '<mid.jsonl row json>'                                # compact JSON for a mid-eval row

h2h prints `dodge_split_a` / `dodge_split_b` (indococo_bot::dodge_split::report; side a = the candidate)."""
import json, os, sys

DIRS = ["fwd", "fwd_diag", "side", "back"]
BUCKETS = [("A", "A_floor_pose_within_0p6s_of_landing"), ("A links", "A_counter_links"), ("B", "B_other"), ("B links", "B_counter_links"), ("B floor, old landing", "B_floor_pose_not_recent"), ("B air", "B_air")]


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def tables(files):
    out = []
    for f in files:
        r = json.load(open(f))
        label = os.path.splitext(os.path.basename(f))[0]
        d = r["dodge_split_a"]
        out.append((label, r["games"], d))
    lines = ["| run | games | bucket | dodges | counter links | landed (clean) | pop12 | pop48 | pop to landing | \\|roll\\| p50/p90 | z p50 | vz p50 | wheels 0/1/2/3/4 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, games, d in out:
        for name, key in BUCKETS + [("all", "all")]:
            b = d[key]
            lines.append(f"| {label} | {games} | {name} | {b['n']} | {b['links']} | {pct(b['landed_rate'])} | {pct(b['pop12_rate'])} | {pct(b['pop48_rate'])} | {pct(b['pop_to_landing_rate'])} | "
                         f"{b['press_abs_roll_deg']['p50']:.1f} / {b['press_abs_roll_deg']['p90']:.1f} | {b['press_z']['p50']:.1f} | {b['press_vz']['p50']:.0f} | {'/'.join(map(str, b['wheels_0_1_2_3_4']))} |")
        lines.append(f"| {label} | {games} | high dodges (z>=150) | {d['high_dodges_z150']} | | | | | | | | | |")
    lines += ["", "Direction mix (share of the bucket's dodges, landed rate in brackets, n in braces):", "",
              "| run | bucket | " + " | ".join(DIRS) + " |", "|---|---|" + "---|" * len(DIRS)]
    for label, games, d in out:
        for name, key in [BUCKETS[0], BUCKETS[2], BUCKETS[3]]:
            b = d[key]
            lines.append(f"| {label} | {name} | " + " | ".join(f"{pct(b['dirs'][k]['share'])} ({pct(b['dirs'][k]['landed_rate'])}) {{{b['dirs'][k]['n']}}}" for k in DIRS) + " |")
    return "\n".join(lines)


def compact(row):
    """Per mode: A / B n, links, landed, pop48, forward-diagonal share (for logs/mid.jsonl)."""
    res = {}
    for k, mode in (("vs_tm13_1v1", "1v1"), ("vs_tm13_2v2", "2v2"), ("vs_tm13_3v3", "3v3")):
        x = row.get(k)
        if not x or "dodge_split_a" not in x:
            continue
        d = x["dodge_split_a"]
        res[mode] = {n: {"n": d[key]["n"], "links": d[key]["links"], "landed_rate": d[key]["landed_rate"], "pop48_rate": d[key]["pop48_rate"],
                         "fwd_diag_share": d[key]["dirs"]["fwd_diag"]["share"], "abs_roll_p50": d[key]["press_abs_roll_deg"]["p50"]}
                     for n, key in (("A", "A_floor_pose_within_0p6s_of_landing"), ("B", "B_other"))}
    return res


if __name__ == "__main__":
    if sys.argv[1] == "--row":
        a = sys.argv[2]  # row json, or "@file" (a mid row can exceed the 128 KB argv limit)
        print(json.dumps({"dodge_split_vs_tm13": compact(json.load(open(a[1:])) if a[:1] == "@" else json.loads(a))}))
    else:
        print(tables(sys.argv[1:]))
