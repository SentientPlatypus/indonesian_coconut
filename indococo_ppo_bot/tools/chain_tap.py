"""Score per-tick taps (train.rs TICK_TAP): tick-exact truth vs trainer tracker (old flip_time-wrap rule / fixed) vs replay-style 30 Hz counter.
usage: tap.py file... ; only the candidate's cars (team == a_team) are scored."""
import sys, collections
def load(paths):
    games = collections.defaultdict(list)
    for p in paths:
        for l in open(p):
            h, _, rest = l.partition(' ')
            f = l.split()
            gid, t, a = int(f[0]), int(f[1]), int(f[2]); tick = int(f[3])
            cars = [tuple(float(x) for x in c.split(',')) for c in f[4:]]
            games[(p, gid)].append((t, a, tick, cars))
    return games
# car tuple: team,flipped,flip_ms,wheels,wob,hs,z,boost,demoed
def gt(rows, ci):
    pairs=[]; pend=None; pf=0
    for i,(t,a,tick,cars) in enumerate(rows):
        c=cars[ci]
        if c[1] and not pf and not c[8]: pend=i
        if pend is not None and i>pend and c[3]-c[4]>=3: pairs.append((pend,i)); pend=None
        if c[8]: pend=None
        pf=c[1]
    return pairs
def chain_of(pairs, max_age=30, window=60):
    out=[]
    for d,l in pairs:
        if l-d>max_age: continue
        ch = out[-1][1]+1 if out and l-out[-1][0]<=window else 0
        out.append((l,ch))
    return out
def tracker(rows, ci, fixed, max_age=30, window=60):
    out=[]; st=None
    for i,(t,a,tick,cars) in enumerate(rows):
        if t!=0: continue
        c=cars[ci]; hs=c[5]; ft=c[2]/1000.0; fl=bool(c[1]); og=c[3]>=3; ows=c[3]-c[4]>=3
        if st is None:
            st=dict(phs=hs,pog=og,pfl=fl,pft=ft,dodge=None,last=None,chain=0); continue
        if c[8]: st.update(dodge=None,last=None,chain=0)
        else:
            if fixed: dodged = (not st['pfl']) and (fl or ft+1e-6<st['pft'])
            else: dodged = (fl and not st['pfl']) or ft+1e-6<st['pft']
            if dodged: st['dodge']=(tick,st['phs'])
            if st['dodge'] is not None:
                t0,_=st['dodge']
                if tick-t0>max_age: st['dodge']=None
                elif (not st['pog']) and ows:
                    linked = st['last'] is not None and tick-st['last']<=window
                    st['chain']= st['chain']+1 if linked else 0
                    st['last']=tick; st['dodge']=None
                    out.append((i,st['chain']))
        st.update(phs=hs,pog=og,pfl=fl,pft=ft)
    return out
def replay(rows, ci, o):
    fr=[i for i in range(len(rows)) if (i+o)%4==0]; pairs=[]; start=None
    for a,b in zip(fr,fr[1:]):
        fa,fb=rows[a][3][ci][1],rows[b][3][ci][1]
        if fb and not fa: start=b
        elif fa and not fb and start is not None: pairs.append((start,b)); start=None
    return chain_of(pairs)
def main(paths):
    G=load(paths)
    tot=collections.Counter(); 
    for (p,gid),rows in G.items():
        a=rows[0][1]
        for ci,c in enumerate(rows[0][3]):
            if int(c[0])!=a: continue
            tot['carmin']+=len(rows)/7200.0
            g=chain_of(gt(rows,ci)); tot['gt_wd']+=len(g); tot['gt_ch']+=sum(1 for x in g if x[1]>0)
            for name,fx in (('old',False),('fix',True)):
                r=tracker(rows,ci,fx); tot[name+'_wd']+=len(r); tot[name+'_ch']+=sum(1 for x in r if x[1]>0)
                tot[name+'_len_sum']+=sum(x[1]+1 for x in r)
            for o in range(4):
                r=replay(rows,ci,o); tot['rp_wd']+=len(r)/4; tot['rp_ch']+=sum(1 for x in r if x[1]>0)/4
    m=tot['carmin']
    print('games',len(G),'candidate car-min %.1f'%m)
    for k in ('gt','old','fix','rp'):
        print('%-4s wavedash/min %.2f  chain-links/min %.3f  (counts %.1f / %.1f)'%(k,tot[k+'_wd']/m,tot[k+'_ch']/m,tot[k+'_wd'],tot[k+'_ch']))
    for k in ('old','fix'):
        print(k,'mean chain length',tot[k+'_len_sum']/max(tot[k+'_wd'],1))
main(sys.argv[1:])
