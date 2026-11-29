"""KWI-36 prototype: replicar parquet (--tick-step 8) -> ICSN v1 pre-goal banks
readable by setters::parse_snapshot_bytes (kind = "replay", paths = {...}).
Record = ball pos/vel/angvel (9) + per car [pos vel angvel rot_cols(fwd,right,up)
boost has_jumped has_double_jumped has_flipped air_time_since_jump flip_time team] (25).
Runtime Replay already mirrors 180deg + team swap; we add the x-mirror offline (2x data).
shortcut: Python+numpy; port to a Rust bin only if full-dataset time matters (it won't: conversion dominates).
"""
import sys, glob, json, struct, numpy as np, replicar
LAG_MIN, LAG_MAX, STRIDE = 1.0, 10.0, 4          # s before goal; every 4th 15 Hz row (~0.53 s)
XMAX, YMAX, ZMAX, GOAL_HW, GOAL_DEPTH = 4096, 5120, 2044, 893, 6000

def quat_cols(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                  2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                  2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1).reshape(q.shape[:-1]+(3, 3))
    return np.swapaxes(m, -1, -2).reshape(q.shape[:-1]+(9,))  # columns fwd,right,up (matches replicar.rocketsim)

def in_field(p):  # p (..., 3)
    inside = (np.abs(p[..., 0]) <= XMAX) & (np.abs(p[..., 1]) <= YMAX)
    in_goal = (np.abs(p[..., 0]) <= GOAL_HW) & (np.abs(p[..., 1]) <= GOAL_DEPTH) & (p[..., 2] <= 642)
    return (inside | in_goal) & (p[..., 2] > 0) & (p[..., 2] < ZMAX)

def extract(path, stats):
    f = replicar.read(path); a = f.arrays(); h = f.header
    teams = np.array([p["team"] for p in h["players"]])
    n = len(teams)
    if n not in (2, 4, 6) or (teams == 0).sum() != n // 2:
        stats["bad_roster"] += 1; return None, n
    end, t = a["future_segment_end"], a["future_seconds_until_segment_end"]
    rows = np.where(np.isin(end, ["blue_goal", "orange_goal"]) & (t >= LAG_MIN) & (t <= LAG_MAX))[0]
    stats["goal_rows"] += len(rows)
    rows = rows[::STRIDE]
    st = a["car_status"][rows]
    ok = (st == "active").all(1) & ~a["car_status_inferred"][rows].any(1) & ~a["car_is_demoed"][rows].any(1)
    stats["drop_demo"] += int((~ok).sum())
    cp, bp, bv = a["car_position"][rows], a["ball_position"][rows], a["ball_velocity"][rows]
    kick = (np.linalg.norm(bp[:, :2], axis=1) < 50) & (np.linalg.norm(bv, axis=1) < 1)
    stats["drop_kickoff"] += int((ok & kick).sum()); ok &= ~kick
    geo = in_field(cp).all(1) & in_field(bp) & (bp[:, 2] >= 90)
    fin = np.isfinite(cp).all((1, 2)) & np.isfinite(bp).all(1)
    stats["drop_geom"] += int((ok & ~(geo & fin)).sum()); ok &= geo & fin
    r = rows[ok]
    if len(r) == 0: return np.zeros((0, 9 + n * 25), np.float32), n
    B = np.concatenate([a["ball_position"][r], a["ball_velocity"][r], a["ball_angular_velocity"][r]], 1)
    C = np.concatenate([a["car_position"][r], a["car_velocity"][r], a["car_angular_velocity"][r],
                        quat_cols(a["car_rotation"][r]), a["car_boost"][r][..., None],
                        a["car_has_jumped"][r][..., None], a["car_has_double_jumped"][r][..., None],
                        a["car_has_flipped"][r][..., None], a["car_air_time_since_jump"][r][..., None],
                        a["car_flip_time"][r][..., None], np.broadcast_to(teams, r.shape + (n,))[..., None]], -1)
    rec = np.concatenate([B, C.reshape(len(r), -1)], 1).astype(np.float32)
    stats["hitbox"].update(p["hitbox"] for p in h["players"])
    return rec, n

def mirror_x(rec, n):
    """Reflect x -> -x: vectors (-x,y,z); angvel pseudovector (x,-y,-z); rot cols fwd/up reflected, right = -reflected (keeps det +1)."""
    m = rec.copy(); m[:, [0, 3]] *= -1; m[:, [7, 8]] *= -1
    for i in range(n):
        o = 9 + i * 25
        m[:, [o, o+3]] *= -1; m[:, [o+7, o+8]] *= -1
        m[:, o+9] *= -1                      # fwd.x
        m[:, [o+13, o+14]] *= -1             # right: (rx,-ry,-rz)
        m[:, o+15] *= -1                     # up.x
    return m

def check(rec, n):
    for i in range(n):
        o = 9 + i * 25; R = rec[:, o+9:o+18].reshape(-1, 3, 3)  # rows = columns of rot mat
        assert np.allclose(np.einsum('kij,klj->kil', R, R), np.eye(3), atol=1e-3), "rot not orthonormal"
        assert np.allclose(np.linalg.det(R), 1, atol=1e-3), "rot det != 1"
        assert ((rec[:, o+18] >= 0) & (rec[:, o+18] <= 100.01)).all(), "boost range"

def write_icsn(path, rec, cars):
    with open(path, "wb") as fh:
        fh.write(b"ICSN" + struct.pack("<HHI", 1, cars, 0)); fh.write(rec.astype("<f4").tobytes())

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    from collections import Counter
    stats = dict(files=0, bad_roster=0, goal_rows=0, drop_demo=0, drop_kickoff=0, drop_geom=0, hitbox=Counter())
    banks = {}
    for p in sorted(glob.glob(f"{src}/*.parquet")):
        if p.endswith("index.parquet"): continue
        stats["files"] += 1
        rec, n = extract(p, stats)
        if rec is None or not len(rec): continue
        rec = np.concatenate([rec, mirror_x(rec, n)]); check(rec, n)
        banks.setdefault(n, []).append(rec)
    for n, rs in banks.items():
        rec = np.concatenate(rs); write_icsn(f"{out}_{n//2}v{n//2}.f32", rec, n)
        stats[f"snaps_{n//2}v{n//2}"] = len(rec); stats[f"bytes_per_snap_{n//2}v{n//2}"] = rec.shape[1] * 4
    stats["hitbox"] = dict(stats["hitbox"]); print(json.dumps(stats))
