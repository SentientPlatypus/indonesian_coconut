"""Convert a TRAJ_DUMP jsonl (sim forward/up, appended from V2c) to indococo-episode/v1 JSON for RLViser.

Usage: traj_to_episode.py dump.jsonl out.json [--game G] [--hz 15]
Quaternions are built from the sim rotation matrix (no Unreal conversion).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_rotation import quat_from_rotmat, rotmat_from_fwd_up


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("out")
    ap.add_argument("--game", type=int, default=None, help="keep only this g id (default: first)")
    ap.add_argument("--hz", type=float, default=15.0)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.dump) if l.strip()]
    if not rows:
        sys.exit("empty dump")
    gid = args.game if args.game is not None else rows[0]["g"]
    rows = [r for r in rows if r["g"] == gid]
    cars_meta = [{"name": f"car{i}", "team": int(c[0])} for i, c in enumerate(rows[0]["c"])]
    t0 = rows[0]["t"]
    frames = []
    for r in rows:
        # policy steps are 8 ticks at 120 Hz = 15 Hz
        cars = []
        for c in r["c"]:
            if len(c) < 16:
                sys.exit("TRAJ_DUMP line has no forward/up (need a binary built after the V2c rotation dump)")
            f, u = c[10:13], c[13:16]
            fwd, right, up = rotmat_from_fwd_up(f, u)
            qx, qy, qz, qw = quat_from_rotmat(fwd, right, up)
            on_ground = 1 if c[3] < 40 else 0
            cars.append([
                round(c[1], 1), round(c[2], 1), round(c[3], 1),
                round(qx, 4), round(qy, 4), round(qz, 4), round(qw, 4),
                round(c[4], 1), round(c[5], 1), round(c[6], 1),
                c[7], on_ground, 0, 0,
            ])
        b = r["b"]
        frames.append({
            "t": round((r["t"] - t0) / 120.0, 3),
            "ball": [round(x, 1) for x in b],
            "cars": cars,
        })
    ep = {
        "format": "indococo-episode/v1",
        "meta": {
            "source": args.dump,
            "mode": f"{sum(1 for c in cars_meta if c['team']==0)}v{sum(1 for c in cars_meta if c['team']==1)}",
            "start_state": "traj_dump",
            "hz": args.hz,
            "tick_skip": 8,
            "rotation": "rocketsim",
            "cars": cars_meta,
            "car_fields": ["x", "y", "z", "qx", "qy", "qz", "qw", "vx", "vy", "vz", "boost", "on_ground", "dodge", "boosting"],
            "ball_fields": ["x", "y", "z", "vx", "vy", "vz"],
        },
        "frames": frames,
        "events": [],
    }
    json.dump(ep, open(args.out, "w"), separators=(",", ":"))
    print("wrote", args.out, "frames", len(frames))


if __name__ == "__main__":
    main()
