"""Pick the top-N replays in a Kaggle mode by metadata.json `score`.

metadata.json is JSONL (one object per line: id, score, ...). Stream it; do
not write the decompressed file (2v2 is 764 MB, 3v3 is 869 MB).
"""
from __future__ import annotations

import io, json, sys


class ThrottleError(RuntimeError):
    """Anonymous Kaggle/GCS download was rate-limited (HTTP 429/503)."""


def iter_scores(fh):
    """Yield (id, score) from a JSONL or concatenated-JSON metadata stream."""
    if isinstance(fh, str):
        fh = io.StringIO(fh)
    dec = json.JSONDecoder()
    buf = ""
    while True:
        chunk = fh.read(1 << 20)
        if not chunk:
            break
        if isinstance(chunk, (bytes, bytearray)):
            chunk = chunk.decode()
        buf += chunk
        while True:
            s = buf.lstrip()
            if not s:
                buf = ""
                break
            try:
                obj, i = dec.raw_decode(s)
            except json.JSONDecodeError:
                buf = s
                break
            rec_id, score = obj.get("id"), obj.get("score")
            if rec_id is not None and score is not None:
                yield str(rec_id), float(score)
            buf = s[i:]
    if buf.strip():
        raise ValueError("metadata.json: trailing unparsed text")


def top_n(records, n, skip=()):
    """Stable top-N by score desc, then id. `skip` is a set of ids or filenames."""
    skip_ids = {s.removesuffix(".replay") for s in skip}
    ranked = sorted(
        ((score, rec_id) for rec_id, score in records if rec_id not in skip_ids),
        key=lambda x: (-x[0], x[1]),
    )
    return ranked[:n]


def select_from_zip(z, mode, n, skip=()):
    """Return [(zip_path, score), ...] for the top-N existing replays in `mode`."""
    prefix = f"high_level/{mode}/"
    present = {
        info.filename[len(prefix) : -len(".replay")]: info.filename
        for info in z.infolist()
        if info.filename.startswith(prefix) and info.filename.endswith(".replay")
    }
    with z.open(prefix + "metadata.json") as fh:
        ranked = top_n(iter_scores(fh), n + len(skip), skip)
    out = []
    for score, rec_id in ranked:
        path = present.get(rec_id)
        if path is None:
            continue
        out.append((path, score))
        if len(out) >= n:
            break
    return out


if __name__ == "__main__":
    # tiny unit test, no network
    text = (
        '{"id": "a", "score": 0.1}\n'
        '{"id": "b", "score": 0.9}\n'
        '{"id": "c", "score": 0.9}\n'
        '{"id": "d", "score": 0.5}\n'
    )
    got = top_n(iter_scores(text), 2, skip={"b"})
    assert got == [(0.9, "c"), (0.5, "d")], got
    got = top_n(iter_scores(text), 10)
    assert [i for _, i in got] == ["b", "c", "d", "a"], got
    print("select_replays.py ok")
