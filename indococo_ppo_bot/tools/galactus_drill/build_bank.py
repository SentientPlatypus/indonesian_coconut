#!/usr/bin/env python3
"""V2g Galactus defense drills: turn Chiefs' seed sets into the compact banks the Rust drill setter embeds
(`assets/galactus_drill/<set>_seeds.csv` + `<set>_paths.csv`). Box-only (needs /workspace/replay-tools and the replays).

Per seed set (see SETS): the selected seed rows of `seed_states.csv` (start states: ball, Galactus, our car; uu, uu/s,
rad/s, quat x y z w, boost 0-100) and, per seed, Galactus's car + ball path at 30 Hz from the seed frame to the attack
hit + 0.3 s (the scripted playback). Units are checked: positions in uu (|x| <= 4096, |y| <= 5120+), angvel already
/100 (|w| <= 6 rad/s for cars).

Adding a set (Chiefs' next drill): one SETS entry (dir, which rows, row weights, hit-time column), rerun, add a
`[[state_setters]] kind = "galactus_drill"` entry with `set = "<name>"`. Usage: python3 build_bank.py [set ...]
"""
import csv, math, os, sys
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'assets', 'galactus_drill')
RA = '/workspace/replay-analysis'


def musty_rows(rows):
    # Emmett (final): -1.0 / -1.5 s starts only; drop the goal-mouth musty V2e#5 (179.05 s, not a reset chain).
    keep = [r for r in rows if r['offset_s'] in ('-1.0', '-1.5') and r['event_id'] != 'V2e_79470M#5']
    return [(r, 1.0) for r in keep]


def dt_rows(rows):
    # Chiefs / Emmett: true double taps = offsets 0 / -0.5 from the first touch + the backboard-hit row; backboard reads
    # = every row. True double taps first: half of the draws (row weight 0.5 / n_dt), reads the other half.
    dt = [r for r in rows if r['event_type'] == 'double_tap' and (r['anchor'] == 'wall_hit' or r['offset_s'] in ('0.0', '-0.5'))]
    # Reads off a wall in Galactus's own half (V2d DT4 / V2b DT1 own back wall, V2d DT5 side wall at y -3762) are not
    # a defence of our backboard: dropped (wall_y from events.csv; Galactus attacks +y in Chiefs' frame).
    ev = {e['event_id']: e for e in csv.DictReader(open(f'{RA}/galactus_doubletap_seeds/events.csv'))}
    rd = [r for r in rows if r['event_type'] == 'backboard_read' and float(ev[r['event_id']]['wall_y']) > 0]
    return [(r, 0.5 / len(dt)) for r in dt] + [(r, 0.5 / len(rd)) for r in rd]


SETS = {
    'musty': dict(dir=f'{RA}/galactus_musty_seeds', pick=musty_rows, hit='time_to_musty_hit_s', wall=None),
    'double_tap': dict(dir=f'{RA}/galactus_doubletap_seeds', pick=dt_rows, hit='time_to_second_touch_s', wall='time_to_wall_s'),
}
SEED_COLS = ['key', 'event_id', 'event_type', 'anchor', 'offset_s', 'weight', 't_hit_s', 't_wall_s', 'rebound_x', 'rebound_y']
OBJ = {'ball': ['pos_x', 'pos_y', 'pos_z', 'vel_x', 'vel_y', 'vel_z', 'angvel_x', 'angvel_y', 'angvel_z']}
CAR = OBJ['ball'] + ['quat_x', 'quat_y', 'quat_z', 'quat_w', 'boost', 'on_ground', 'has_dodge_est']
PATH_COLS = ['key', 'dt'] + [f'ball_{c}' for c in OBJ['ball']] + [f'gal_{c}' for c in OBJ['ball'] + ['quat_x', 'quat_y', 'quat_z', 'quat_w']]


def check_units(r):
    for p in ('ball', 'gal', 'our'):
        x, y = float(r[f'{p}_pos_x']), float(r[f'{p}_pos_y'])
        assert abs(x) <= 4200 and abs(y) <= 6100, (r['event_id'], p, x, y)   # uu, not uu/100
    for p in ('gal', 'our'):
        w = math.sqrt(sum(float(r[f'{p}_angvel_{a}']) ** 2 for a in 'xyz'))
        assert w <= 6.5, (r['event_id'], p, w)                               # rad/s (replay /100 already applied)


def series_path(R, t0, t1):
    """Galactus + ball rows (30 Hz) in [t0, t1]."""
    S, B = R['ser'][R['gal']], R['ball']
    out = []
    for row in S.between(t0 - 0.02, t1 + 0.02):
        b = B.idx_near(row[1], 0.02)
        if b is None:
            continue
        br = B.rows[b]
        out.append([row[1] - t0] + list(br[2]) + list(br[3]) + [c / 100.0 for c in br[4]]
                   + list(row[2]) + list(row[3]) + [c / 100.0 for c in row[4]] + list(row[5]))
    return out


def build(name):
    cfg = SETS[name]
    sys.path.insert(0, f'{RA}/galactus_musty_seeds')
    import common
    reps = {r['name']: r for r in common.REPLAYS}
    rows = list(csv.DictReader(open(f"{cfg['dir']}/seed_states.csv")))
    picked = cfg['pick'](rows)
    loaded = {}
    seeds, paths = [], []
    for i, (r, w) in enumerate(picked):
        check_units(r)
        key = f"{name}:{r['event_id']}:{r.get('anchor', 'event')}:{r['offset_s']}"
        rep = r['replay']
        if rep not in loaded:
            loaded[rep] = common.load(reps[rep])
            loaded[rep]['touch'] = {}
        R = loaded[rep]
        t0, th = float(r['t_replay_s']), float(r[cfg['hit']])
        p = series_path(R, t0, t0 + th + 0.3)
        assert len(p) >= 10 and abs(p[0][0]) < 0.04, (key, len(p))
        for row in p:
            paths.append([key] + [round(v, 4) for v in row])
        seeds.append(dict(key=key, event_id=r['event_id'], event_type=r['event_type'], anchor=r.get('anchor', 'event'),
                          offset_s=r['offset_s'], weight=round(w, 6), t_hit_s=th,
                          t_wall_s=r.get(cfg['wall'] or '', '') if cfg['wall'] else '',
                          rebound_x=r.get('spawn_rebound_x', ''), rebound_y=r.get('spawn_rebound_y', ''),
                          **{f'{o}_{c}': r[f'{o}_{c}'] for o in ('ball',) for c in OBJ['ball']},
                          **{f'{o}_{c}': r[f'{o}_{c}'] for o in ('gal', 'our') for c in CAR}))
    cols = SEED_COLS + [f'ball_{c}' for c in OBJ['ball']] + [f'{o}_{c}' for o in ('gal', 'our') for c in CAR]
    os.makedirs(OUT, exist_ok=True)
    with open(f'{OUT}/{name}_seeds.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, cols); wr.writeheader(); wr.writerows(seeds)
    with open(f'{OUT}/{name}_paths.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(PATH_COLS); wr.writerows(paths)
    print(name, len(seeds), 'seeds', len(paths), 'path rows')


if __name__ == '__main__':
    for n in (sys.argv[1:] or list(SETS)):
        build(n)
