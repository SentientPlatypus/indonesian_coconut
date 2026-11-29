# Range-backed seekable file over the anonymous Kaggle bundle (no token needed).
import io, requests, zipfile, sys
URL="https://www.kaggle.com/api/v1/datasets/download/rolvarild/high-level-rocket-league-replay-dataset"
class HttpFile(io.RawIOBase):
    def __init__(s):
        r=requests.get(URL,allow_redirects=False,headers={"User-Agent":"Mozilla"}); s.url=r.headers["location"]
        r=requests.get(s.url,headers={"Range":"bytes=0-0"}); s.size=int(r.headers["content-range"].split("/")[1]); s.pos=0; s.nreq=0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s,o,w=0):
        s.pos = o if w==0 else s.pos+o if w==1 else s.size+o; return s.pos
    def readinto(s,b):
        n=min(len(b),s.size-s.pos)
        if n<=0: return 0
        r=requests.get(s.url,headers={"Range":f"bytes={s.pos}-{s.pos+n-1}"}); s.nreq+=1
        d=r.content; b[:len(d)]=d; s.pos+=len(d); return len(d)
def open_zip():
    f=io.BufferedReader(HttpFile(),buffer_size=1<<20); return zipfile.ZipFile(f)
if __name__=="__main__":
    z=open_zip(); il=z.infolist(); print(len(il),"entries")
    import collections; c=collections.Counter(); sz=collections.Counter()
    for i in il:
        k="/".join(i.filename.split("/")[:2]) if i.filename.count("/")>=2 else i.filename.rsplit(".",1)[-1]
        c[k]+=1; sz[k]+=i.file_size
    for k,v in c.most_common(40): print(k,v,round(sz[k]/1e9,2),"GB")
    for i in il[:15]+il[-10:]: print(i.filename,i.file_size,i.compress_size,i.compress_type)
