"""RL replay quaternion -> RocketSim / RLViser rotation.

Rocket League replays store Unreal (left-handed, Z-up) rigid-body quaternions
(xyzw). RocketSim and RLViser use a right-handed frame with the same axes
(Z-up, Y along the field, blue at -Y) except world X is flipped.

Positions and velocities therefore map as p' = S p with S = diag(-1, 1, 1).
The usual quaternion map (x, y, z, w) -> (x, -y, -z, w) is the similarity
S R S, whose forward column is -S f: 180° from the flipped velocity, so cars
face backward. Compose 180° about the car's up axis (q * (0, 0, 1, 0)) so
forward is S f and (forward, right, up) stays a proper rotation (det +1).

Identity RocketSim forward is +X; a kickoff blue car (y < 0) must face +Y
(yaw +90°, quat (0, 0, 0.7071, 0.7071)).
"""
from __future__ import annotations


def unreal_quat_to_rocketsim(qx: float, qy: float, qz: float, qw: float):
    # (x, -y, -z, w) then q * (0, 0, 1, 0) -> (-y, -x, w, z) in the original Unreal components
    qx, qy, qz, qw = qx, -qy, -qz, qw
    return (qy, -qx, qw, -qz)


def rotmat_from_quat(qx: float, qy: float, qz: float, qw: float):
    """Columns of the right-handed rotation matrix: forward, right, up (RocketSim RotMat)."""
    f = (1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qz * qw), 2 * (qx * qz - qy * qw))
    r = (2 * (qx * qy - qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz + qx * qw))
    u = (2 * (qx * qz + qy * qw), 2 * (qy * qz - qx * qw), 1 - 2 * (qx * qx + qy * qy))
    return f, r, u


def quat_from_rotmat(f, r, u):
    """Quaternion (xyzw) from RocketSim-style columns forward, right, up."""
    m00, m01, m02 = f[0], r[0], u[0]
    m10, m11, m12 = f[1], r[1], u[1]
    m20, m21, m22 = f[2], r[2], u[2]
    t = m00 + m11 + m22
    if t > 0:
        s = 2.0 * (t + 1.0) ** 0.5
        qw, qx, qy, qz = 0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = 2.0 * (1.0 + m00 - m11 - m22) ** 0.5
        qw, qx, qy, qz = (m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s
    elif m11 > m22:
        s = 2.0 * (1.0 + m11 - m00 - m22) ** 0.5
        qw, qx, qy, qz = (m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s
    else:
        s = 2.0 * (1.0 + m22 - m00 - m11) ** 0.5
        qw, qx, qy, qz = (m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s
    # canonical w >= 0
    if qw < 0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    return (qx, qy, qz, qw)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def rotmat_from_fwd_up(f, u):
    """Orthonormal right-handed basis from sim forward and up (right = up × forward)."""
    def nrm(v):
        l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) ** 0.5 or 1.0
        return (v[0] / l, v[1] / l, v[2] / l)
    f, u = nrm(f), nrm(u)
    r = nrm(_cross(u, f))
    u = nrm(_cross(f, r))
    return f, r, u


def angle_deg(a, b):
    na = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) ** 0.5 or 1.0
    nb = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]) ** 0.5 or 1.0
    d = max(-1.0, min(1.0, (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb)))
    from math import acos, degrees
    return degrees(acos(d))


def heading_check(samples, min_speed=500.0):
    """samples: iterable of (forward, velocity, on_ground). Returns a stats dict.

    On-ground cars at speed > min_speed should have forward ≈ velocity when
    driving straight; sharp powerslides and landings are a long tail, so we
    report percentiles and require a tight median / p90, not a hard max.
    """
    angs = []
    for f, vel, on_ground in samples:
        if not on_ground:
            continue
        spd = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]) ** 0.5
        if spd < min_speed:
            continue
        angs.append(angle_deg(f, vel))
    angs.sort()
    n = len(angs)
    if not n:
        return {"n": 0}
    def pct(p):
        return angs[min(n - 1, int(round((p / 100) * (n - 1))))]
    stats = {
        "n": n,
        "mean": sum(angs) / n,
        "p50": pct(50),
        "p90": pct(90),
        "p99": pct(99),
        "max": angs[-1],
        "frac_lt_15": sum(a < 15 for a in angs) / n,
        "frac_lt_30": sum(a < 30 for a in angs) / n,
    }
    return stats


def assert_heading(stats, p50_max=10.0, p90_max=20.0, min_n=20):
    if stats.get("n", 0) < min_n:
        raise AssertionError(f"heading check: too few samples {stats}")
    if stats["p50"] > p50_max or stats["p90"] > p90_max:
        raise AssertionError(
            f"heading check failed: p50={stats['p50']:.1f}° (max {p50_max}), "
            f"p90={stats['p90']:.1f}° (max {p90_max}), n={stats['n']}, mean={stats['mean']:.1f}°"
        )
    return stats


def _self_test():
    # Kickoff blue at y=-3840 must face +Y after conversion.
    # Identity +90° yaw in Unreal, after X-flip, is tested via the known
    # previously-exported (wrong) quat (0,0,-0.7071,0.7071) which was (x,-y,-z,w)
    # only — applying the up-180 gives (0,0,0.7071,0.7071).
    # Raw Unreal for that post-flip quat: invert (x,-y,-z,w) of the wrong quat
    # and then we apply the full conversion.
    import math
    # If Unreal quat already converted with only (x,-y,-z,w) was (0,0,-0.7071,0.7071),
    # the Unreal source was (0,0,0.7071,0.7071) (qy,qz signs flipped back).
    raw = (0.0, 0.0, 0.7071, 0.7071)
    q = unreal_quat_to_rocketsim(*raw)
    f, r, u = rotmat_from_quat(*q)
    assert abs(f[0]) < 1e-3 and abs(f[1] - 1) < 1e-3 and abs(f[2]) < 1e-3, f
    assert abs(u[2] - 1) < 1e-3, u
    # round-trip rotmat <-> quat
    q2 = quat_from_rotmat(f, r, u)
    f2, _, _ = rotmat_from_quat(*q2)
    assert angle_deg(f, f2) < 0.1
    # driving +X, a 180°-off quat would fail the heading check
    good = [((1, 0, 0), (1400, 50, 0), True)] * 30
    assert_heading(heading_check(good))
    bad = [((-1, 0, 0), (1400, 50, 0), True)] * 30
    try:
        assert_heading(heading_check(bad))
    except AssertionError:
        pass
    else:
        raise AssertionError("expected heading check to fail on a 180° error")
    print("replay_rotation self-test ok")


if __name__ == "__main__":
    _self_test()
