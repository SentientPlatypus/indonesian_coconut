"""Render an indococo-episode/v1 JSON through RLViser (rlviser-py) in real time, for headless MP4 capture.

States are set, not simulated: RLViser only draws what it is sent. Touches /tmp/rlv_go when playback starts.
Quaternions must be in the RocketSim / RLBot frame (meta.rotation = "rocketsim"); convert Unreal replay
quats with replay_rotation.unreal_quat_to_rocketsim first. Prefer a rot mat / forward+up when present
(sim dumps). After loading, checks that on-ground cars at speed > 500 have forward ≈ velocity.
"""
import json, math, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_rotation import (
    assert_heading, heading_check, rotmat_from_fwd_up, rotmat_from_quat,
)

import rlviser_py as vis
import RocketSim as rs

ep = json.load(open(sys.argv[1]))
rs.init(os.environ.get("MESHES", "/opt/dlami/nvme/kwi45/src/ic/collision_meshes"))
gm = rs.GameMode.SOCCAR
arena = rs.Arena(gm)
vis.set_boost_pad_locations([p.get_pos().as_tuple() for p in arena.get_boost_pads()])
pads = [True] * len(arena.get_boost_pads())
cars = [arena.add_car(rs.Team.BLUE if c["team"] == 0 else rs.Team.ORANGE) for c in ep["meta"]["cars"]]
hz = ep["meta"]["hz"]
# refuse the old (x,-y,-z,w)-only conversion unless the caller opts in
if ep["meta"].get("rotation") not in (None, "rocketsim") and os.environ.get("RLV_ALLOW_ROT") != "1":
    sys.exit(f"unknown meta.rotation={ep['meta'].get('rotation')!r} (want 'rocketsim')")


def car_rot(c):
    """Return a RocketSim RotMat from a car row: rot_mat / fwd+up if present, else quat."""
    if isinstance(c, dict):
        if "fwd" in c and "up" in c:
            f, r, u = rotmat_from_fwd_up(c["fwd"], c["up"])
            return rs.RotMat(rs.Vec(*f), rs.Vec(*r), rs.Vec(*u))
        c = c.get("pose") or c.get("car") or c
    # list: [x,y,z, qx,qy,qz,qw, vx,vy,vz, ...] or longer with fwd/up at the end
    if len(c) >= 17 and c[10] is not None and abs(c[10]) <= 1.01 and abs(c[11] or 0) <= 1.01:
        # ambiguous with boost; prefer quat at [3:7] for the v1 episode layout
        pass
    f, r, u = rotmat_from_quat(*c[3:7])
    return rs.RotMat(rs.Vec(*f), rs.Vec(*r), rs.Vec(*u))


def frame(i, fr):
    # shortcut: state-set the arena and step one tick, then send the arena's own states (RLViser ignored hand-built
    # state objects in a test; the arena path is what rlviser-py's own example uses)
    b = fr["ball"]
    arena.ball.set_state(rs.BallState(pos=rs.Vec(*b[:3]), vel=rs.Vec(*b[3:6])))
    for car, c in zip(cars, fr["cars"]):
        car.set_state(rs.CarState(pos=rs.Vec(*c[:3]), rot_mat=car_rot(c), vel=rs.Vec(*c[7:10]), boost=c[10]))
    arena.step(1)
    data = [(car.id, car.team, car.get_config(), car.get_state()) for car in cars]
    vis.render(i, 120.0, gm, pads, arena.ball.get_state(), data)


def keys(seq):
    try:
        from Xlib import X, XK, display
        from Xlib.ext import xtest
        d = display.Display()
        xtest.fake_input(d, X.MotionNotify, x=600, y=150); d.sync(); time.sleep(0.2)  # focus follows the pointer
        w = d.screen().root.query_tree().children
        if w:  # no window manager under Xvfb: give the RLViser window the input focus explicitly
            w[-1].set_input_focus(X.RevertToParent, X.CurrentTime); d.sync()
        xtest.fake_input(d, X.ButtonPress, 1); d.sync(); time.sleep(0.1)
        xtest.fake_input(d, X.ButtonRelease, 1); d.sync(); time.sleep(0.3)
        for k in seq:
            code = d.keysym_to_keycode(XK.string_to_keysym(k))
            xtest.fake_input(d, X.KeyPress, code); d.sync(); time.sleep(0.15)
            xtest.fake_input(d, X.KeyRelease, code); d.sync(); time.sleep(0.4)
    except Exception as e:  # camera/menu keys are cosmetic
        print("keys failed:", e)


frames = ep["frames"]
# replay gaps (None) hold the last value
last = {}
for fr in frames:
    for key, rows in (("ball", [fr["ball"]]), ("cars", fr["cars"])):
        for j, row in enumerate(rows):
            for m, v in enumerate(row):
                if v is None:
                    row[m] = last.get((key, j, m), 0.0)
                else:
                    last[(key, j, m)] = v

# heading check on the quaternions we will send (before the 1-tick step)
samples = []
for fr in frames:
    for c in fr["cars"]:
        f, _, _ = rotmat_from_quat(*c[3:7])
        on_ground = bool(c[11]) if len(c) > 11 else c[2] < 40
        samples.append((f, c[7:10], on_ground))
stats = heading_check(samples)
print("heading_check", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in stats.items()})
open("/tmp/rlv_heading.json", "w").write(json.dumps(stats))
assert_heading(stats)

t0 = time.time()
while time.time() - t0 < float(os.environ.get("WARM", "8")):  # RLViser start-up (shaders on lavapipe)
    frame(0, frames[0]); time.sleep(1 / hz)
keys(os.environ.get("RLV_KEYS", "Escape 9").split())
open("/tmp/rlv_go", "w").close()
start = time.time()
for i, fr in enumerate(frames):
    frame(i * 8 + 8, fr)
    time.sleep(max(0, start + (i + 1) / hz - time.time()))
vis.quit()
print("played", len(frames), "frames in", round(time.time() - start, 2), "s")
