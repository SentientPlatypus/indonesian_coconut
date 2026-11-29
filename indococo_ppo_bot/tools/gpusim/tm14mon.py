import json,sys,os,time,statistics as st
p=os.path.expanduser("~/ippo_runs/exp_TM14/logs/metrics.jsonl")
n=int(sys.argv[1]) if len(sys.argv)>1 else 10
with open(p,"rb") as f:
    f.seek(0,2); sz=f.tell(); f.seek(max(0,sz-60000*(n+2))); lines=f.read().decode(errors="ignore").splitlines()[1:]
rows=[]
for l in lines:
    try: rows.append(json.loads(l))
    except: pass
rows=rows[-n:]
g=lambda k:[r[k] for r in rows if k in r]
print(time.strftime("%H:%M:%S"), "n",len(rows), "overall med %.0f"%st.median(g("Throughput/overall")), "collect_t med %.2f"%st.median(g("Timing/collection")), "consume_t med %.3f"%st.median(g("Timing/consumption")), "ts", g("Cumulative/Timesteps")[-1:] , "mtime_age %.0fs"%(time.time()-os.path.getmtime(p)))
