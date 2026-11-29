"""KWI-36 streaming pipeline: Kaggle bundle (anonymous range reads) -> replicar -> ICSN shards.
No intermediate accumulation: each worker reuses one slot .replay/.parquet (overwritten), so
nothing needs deleting. Usage: pipeline.py MODE N_REPLAYS OUT_DIR [--workers 8] [--seed 36]
shortcut: random pick; switch to top-N by metadata.json 'score' for the real run.
"""
import sys, os, random, subprocess, time, json, argparse, numpy as np
from concurrent.futures import ThreadPoolExecutor
from httpzip import open_zip
import extract_pregoal as X
from collections import Counter
ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("n", type=int); ap.add_argument("out")
ap.add_argument("--workers", type=int, default=8); ap.add_argument("--seed", type=int, default=36)
ap.add_argument("--replicar", default="replicar/target/release/replicar")
ap.add_argument("--meshes", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../collision_meshes"))
ap.add_argument("--skip", default="sample")  # don't reuse the sample replays
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
names = [i.filename for i in open_zip().infolist() if i.filename.startswith(f"high_level/{A.mode}/") and i.filename.endswith(".replay")]
skip = set(os.listdir(f"{A.skip}/{A.mode}")) if os.path.isdir(f"{A.skip}/{A.mode}") else set()
random.seed(A.seed); names = random.sample([n for n in names if os.path.basename(n) not in skip], A.n)
chunks = [names[k::A.workers] for k in range(A.workers)]
def work(k):
    z = open_zip(); st = dict(files=0, failed=0, bad_roster=0, goal_rows=0, drop_demo=0, drop_kickoff=0, drop_geom=0, hitbox=Counter())
    recs, t_dl, t_cv, t_ex = [], 0., 0., 0.; slot = f"{A.out}/slot{k}"
    for nm in chunks[k]:
        t = time.time(); open(slot + ".replay", "wb").write(z.read(nm)); t_dl += time.time() - t
        t = time.time(); r = subprocess.run(["nice", "-n", "19", A.replicar, "convert", slot + ".replay", "-o", slot + ".parquet",
                            "--tick-step", "8", "--meshes", A.meshes], capture_output=True); t_cv += time.time() - t
        st["files"] += 1
        if r.returncode: st["failed"] += 1; continue
        t = time.time(); rec, n = X.extract(slot + ".parquet", st)
        if rec is not None and len(rec): recs.append(np.concatenate([rec, X.mirror_x(rec, n)]))
        t_ex += time.time() - t
    rec = np.concatenate(recs) if recs else None
    if rec is not None: X.check(rec, (rec.shape[1] - 9) // 25); np.save(f"{A.out}/shard{k}.npy", rec)
    st.update(t_dl=t_dl, t_cv=t_cv, t_ex=t_ex, recs=0 if rec is None else len(rec)); return st
t0 = time.time()
with ThreadPoolExecutor(A.workers) as ex: res = list(ex.map(work, range(A.workers)))
tot = {k: sum(r[k] for r in res) for k in res[0] if k != "hitbox"}
tot["hitbox"] = dict(sum((r["hitbox"] for r in res), Counter())); tot["wall_s"] = round(time.time() - t0, 1)
tot["replays_per_hour"] = round(tot["files"] / tot["wall_s"] * 3600)
print(json.dumps(tot))
