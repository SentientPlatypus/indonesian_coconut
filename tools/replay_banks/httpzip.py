# Range-backed seekable file over the anonymous Kaggle bundle (no token needed).
import io, time, requests, zipfile, sys
from select_replays import ThrottleError

URL = "https://www.kaggle.com/api/v1/datasets/download/rolvarild/high-level-rocket-league-replay-dataset"
HEADERS = {"User-Agent": "Mozilla"}


class HttpFile(io.RawIOBase):
    def __init__(s):
        s.url = None
        s.size = None
        s.pos = 0
        s.nreq = 0
        s._refresh()

    def _refresh(s):
        r = requests.get(URL, allow_redirects=False, headers=HEADERS, timeout=60)
        if r.status_code in (429, 503):
            raise ThrottleError(f"Kaggle throttle HTTP {r.status_code}")
        if r.status_code not in (302, 303, 307, 308):
            raise RuntimeError(f"Kaggle download unexpected HTTP {r.status_code}")
        s.url = r.headers["location"]
        r = requests.get(s.url, headers={**HEADERS, "Range": "bytes=0-0"}, timeout=60)
        if r.status_code in (429, 503):
            raise ThrottleError(f"GCS throttle HTTP {r.status_code}")
        if r.status_code not in (200, 206):
            raise RuntimeError(f"GCS size probe HTTP {r.status_code}")
        cr = r.headers.get("content-range")
        s.size = int(cr.split("/")[1]) if cr and "/" in cr else int(r.headers.get("content-length", 0))

    def seekable(s):
        return True

    def readable(s):
        return True

    def tell(s):
        return s.pos

    def seek(s, o, w=0):
        s.pos = o if w == 0 else s.pos + o if w == 1 else s.size + o
        return s.pos

    def readinto(s, b):
        n = min(len(b), s.size - s.pos)
        if n <= 0:
            return 0
        last_err = None
        for attempt in range(4):
            r = requests.get(
                s.url,
                headers={**HEADERS, "Range": f"bytes={s.pos}-{s.pos + n - 1}"},
                timeout=120,
            )
            s.nreq += 1
            if r.status_code in (429, 503):
                raise ThrottleError(f"GCS throttle HTTP {r.status_code}")
            if r.status_code in (401, 403):
                # shortcut: treat as an expired signed URL once, then give up (do not loop)
                if attempt == 0:
                    s._refresh()
                    continue
                raise RuntimeError(f"GCS HTTP {r.status_code} after signed-URL refresh")
            if r.status_code in (200, 206):
                d = r.content
                b[: len(d)] = d
                s.pos += len(d)
                return len(d)
            last_err = r.status_code
            time.sleep(2 ** attempt)
        raise RuntimeError(f"range GET HTTP {last_err}")


def open_zip():
    f = io.BufferedReader(HttpFile(), buffer_size=8 << 20)
    return zipfile.ZipFile(f)


if __name__ == "__main__":
    z = open_zip()
    il = z.infolist()
    print(len(il), "entries")
    import collections

    c = collections.Counter()
    sz = collections.Counter()
    for i in il:
        k = "/".join(i.filename.split("/")[:2]) if i.filename.count("/") >= 2 else i.filename.rsplit(".", 1)[-1]
        c[k] += 1
        sz[k] += i.file_size
    for k, v in c.most_common(40):
        print(k, v, round(sz[k] / 1e9, 2), "GB")
