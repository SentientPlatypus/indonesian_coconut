"""KWI-36 streaming pipeline: Kaggle bundle (anonymous range reads) -> replicar -> ICSN shards.

No intermediate accumulation: each worker reuses one slot .replay/.parquet
(overwritten), so nothing needs deleting. Usage:

  pipeline.py MODE N_REPLAYS OUT_DIR [--workers 8] [--select top|random] [--resume]

`--select top` (default) takes the top-N by metadata.json `score`.
"""
import os, sys, random, subprocess, time, json, argparse, numpy as np
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from httpzip import open_zip
from select_replays import ThrottleError, select_from_zip
import extract_pregoal as X

ap = argparse.ArgumentParser()
ap.add_argument("mode")
ap.add_argument("n", type=int)
ap.add_argument("out")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--seed", type=int, default=36)
ap.add_argument("--replicar", default="replicar/target/release/replicar")
ap.add_argument("--meshes", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../collision_meshes"))
ap.add_argument("--skip", default="")
ap.add_argument("--select", choices=("top", "random"), default="top")
ap.add_argument("--resume", action="store_true")
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)

done_path = os.path.join(A.out, "done.txt")
sel_path = os.path.join(A.out, "selected.json")
done = set()
if A.resume and os.path.isfile(done_path):
    done = {line.strip() for line in open(done_path) if line.strip()}

try:
    if A.resume and os.path.isfile(sel_path):
        picked = json.load(open(sel_path))
        names = [p["path"] for p in picked]
        scores = [p.get("score") for p in picked]
    else:
        z = open_zip()
        if A.select == "top":
            picked = select_from_zip(z, A.mode, A.n)
            names = [p for p, _ in picked]
            scores = [s for _, s in picked]
        else:
            names = [
                i.filename
                for i in z.infolist()
                if i.filename.startswith(f"high_level/{A.mode}/") and i.filename.endswith(".replay")
            ]
            skip = set(os.listdir(f"{A.skip}/{A.mode}")) if A.skip and os.path.isdir(f"{A.skip}/{A.mode}") else set()
            names = [n for n in names if os.path.basename(n) not in skip]
            random.seed(A.seed)
            names = random.sample(names, min(A.n, len(names)))
            scores = [None] * len(names)
        with open(sel_path, "w") as fh:
            json.dump(
                [{"id": os.path.basename(n).removesuffix(".replay"), "score": s, "path": n} for n, s in zip(names, scores)],
                fh,
            )
except ThrottleError as e:
    print(json.dumps({"error": "throttled", "detail": str(e)}), flush=True)
    sys.exit(2)

# shortcut: resume keeps the original top-N list in selected.json, then drops already-done ids
todo = [i for i, n in enumerate(names) if os.path.basename(n) not in done]
names = [names[i] for i in todo]
scores = [scores[i] for i in todo]
if scores and scores[0] is not None:
    print(json.dumps({"selected": len(names), "score_min": min(scores), "score_max": max(scores), "score_median": sorted(scores)[len(scores)//2]}), flush=True)
else:
    print(json.dumps({"selected": len(names), "select": "random"}), flush=True)

chunks = [names[k :: A.workers] for k in range(A.workers)]
FLUSH_EVERY = 50


def work(k):
    z = open_zip()
    st = dict(files=0, failed=0, bad_roster=0, goal_rows=0, drop_demo=0, drop_kickoff=0, drop_geom=0, hitbox=Counter())
    recs, t_dl, t_cv, t_ex = [], 0.0, 0.0, 0.0
    slot = f"{A.out}/slot{k}"
    shard = f"{A.out}/shard{k}.npy"
    if A.resume and os.path.isfile(shard):
        recs.append(np.load(shard))
    done_fh = open(done_path, "a")
    for i, nm in enumerate(chunks[k], 1):
        t = time.time()
        open(slot + ".replay", "wb").write(z.read(nm))
        t_dl += time.time() - t
        t = time.time()
        r = subprocess.run(
            ["nice", "-n", "19", A.replicar, "convert", slot + ".replay", "-o", slot + ".parquet",
             "--tick-step", "8", "--meshes", A.meshes],
            capture_output=True,
        )
        t_cv += time.time() - t
        st["files"] += 1
        if r.returncode:
            st["failed"] += 1
        else:
            t = time.time()
            rec, n = X.extract(slot + ".parquet", st)
            if rec is not None and len(rec):
                recs.append(np.concatenate([rec, X.mirror_x(rec, n)]))
            t_ex += time.time() - t
        done_fh.write(os.path.basename(nm) + "\n")
        done_fh.flush()
        if i % FLUSH_EVERY == 0 and recs:
            rec = np.concatenate(recs)
            np.save(shard, rec)
            recs = [rec]
            print(f"worker {k}: {i}/{len(chunks[k])} files, {0 if rec is None else len(rec)} recs", flush=True)
    rec = np.concatenate(recs) if recs else None
    if rec is not None:
        X.check(rec, (rec.shape[1] - 9) // 25)
        np.save(shard, rec)
    st.update(t_dl=t_dl, t_cv=t_cv, t_ex=t_ex, recs=0 if rec is None else len(rec))
    done_fh.close()
    return st


t0 = time.time()
try:
    with ThreadPoolExecutor(A.workers) as ex:
        res = list(ex.map(work, range(A.workers)))
except ThrottleError as e:
    print(json.dumps({"error": "throttled", "detail": str(e), "wall_s": round(time.time() - t0, 1)}), flush=True)
    sys.exit(2)

tot = {k: sum(r[k] for r in res) for k in res[0] if k != "hitbox"}
tot["hitbox"] = dict(sum((r["hitbox"] for r in res), Counter()))
tot["wall_s"] = round(time.time() - t0, 1)
tot["replays_per_hour"] = round(tot["files"] / tot["wall_s"] * 3600) if tot["wall_s"] else 0
print(json.dumps(tot), flush=True)
