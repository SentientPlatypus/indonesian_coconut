# Human pre-goal banks (KWI-36)

Builds `kind = "replay"` banks (ICSN v1, `setters::parse_snapshot_bytes`) from
Rolv's Kaggle "High-Level Rocket League Replay Dataset" via
[replicar](https://github.com/Rolv-Arild/replicar): states 1-10 s before
every goal, every 4th 15 Hz row (~0.5 s), all cars active (no demos, no
inferred status), kickoff rows dropped, cars/ball inside the arena, plus an
offline x-mirror (2x). The runtime `Replay` setter adds the 180 deg mirror +
team swap.

- `httpzip.py`: anonymous HTTP range reads of the 147 GB Kaggle bundle (no
  token; one replay = one ranged GET). Lists `high_level/{1v1,2v2,3v3}/*.replay`
  and `metadata.json` (per-match quality `score`).
- `pipeline.py MODE N OUT_DIR --workers 8 --select top`: fetch the top-N
  matches by `metadata.json` `score` (or `--select random`) -> `replicar convert
  --tick-step 8` -> extract -> `OUT_DIR/shard<k>.npy`. `--resume` keeps the
  original selected list and skips ids already in `done.txt`. Each worker
  overwrites one slot file, so disk use is just the shards.
- `merge_banks.py OUT_DIR 2 human_pregoal_2v2.f32 --cap 1500000`.
- Check: `KWI36_BANK_DIR=<dir> cargo test --release --test human_replay_bank -- --nocapture`
  (loads through `Replay`, steps RocketSim, flags cars shoved out of geometry).

Needs `replicar` 2.3 built from source (`cargo build --release -p replicar-cli`,
Rust >= 1.97) and `pip install pyarrow numpy requests <replicar>/python/v2`.
replicar links its own RocketSim (0.3.7); the trainer only reads the plain
float bank, so our vendored rocketsim 0.3.3 is unaffected.
