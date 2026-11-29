"""Merge pipeline shards into one ICSN bank, capped at --cap records (uniform subsample).
Usage: merge_banks.py OUT_DIR MODE_PER_TEAM OUT.f32 [--cap 1500000]"""
import sys, glob, argparse, numpy as np
import extract_pregoal as X
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("per_team", type=int); ap.add_argument("out")
ap.add_argument("--cap", type=int, default=1_500_000); A = ap.parse_args()
rec = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{A.dir}/shard*.npy"))])
cars = A.per_team * 2; assert rec.shape[1] == 9 + 25 * cars, rec.shape
if len(rec) > A.cap: rec = rec[np.sort(np.random.default_rng(36).choice(len(rec), A.cap, replace=False))]
X.check(rec, cars); X.write_icsn(A.out, rec, cars); print(f"{A.out}: {len(rec)} records, {rec.nbytes/1e6:.0f} MB")
