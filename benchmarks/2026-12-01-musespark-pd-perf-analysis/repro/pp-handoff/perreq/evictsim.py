"""evictsim.py <capacities in M tokens,..> <name> ...: replays a run's requests through one store of the given size, a
conversation at a time (whole-conversation entries, in-flight ones pinned), and counts tokens of earlier turns that must be
computed again. lru; lru-sub (a finished sub-agent conversation, one that is a sub-agent and idle over 60 s, goes first);
gdsf (cost aware: evict the least size-normalised recency: big entries later); small (smallest first among idle over 60 s);
opt (next use farthest away first, needs the future)."""
import sys,heapq,collections,bisect
sys.path.insert(0,'perreq'); from reusepat import load
caps=[float(x)*1e6 for x in sys.argv[1].split(',')]
def sim(R,cap,pol):
    uses=collections.defaultdict(list)
    for r in R: uses[r['c']].append(r['t'])
    store={}; meta={}; tot=0; lost=0; dead=[]; 
    for r in R:
        t=r['t']; c=r['c']; had=store.pop(c,0); tot-=had
        want=min(meta.get(c,(0,0,0,0))[0],r['L']) if c in meta else 0
        if r['ph']=='profiling': lost+=max(0,want-min(had,want))
        size=max(r['L'],meta[c][0] if c in meta and had else 0); need=tot+size-cap
        if need>0:
            idle=[k for k in store if meta[k][1]<=t]
            def nxt(k):
                u=uses[k]; i=bisect.bisect_right(u,t); return u[i] if i<len(u) else 1e18
            if pol=='lru': key=lambda k:meta[k][1]
            elif pol=='lru-sub': key=lambda k:(0 if meta[k][2]>0 and t-meta[k][1]>60 else 1,meta[k][1])
            elif pol=='gdsf': key=lambda k:-(t-meta[k][1])/store[k]
            elif pol=='small': key=lambda k:(0 if t-meta[k][1]>60 else 1,store[k])
            else: key=lambda k:-nxt(k)
            idle.sort(key=key)
            for k in idle:
                if need<=0: break
                need-=store[k]; tot-=store.pop(k)
        store[c]=size; tot+=size; meta[c]=(max(r['L'],meta[c][0] if c in meta else 0),r['e'],r['dep'],0)
        if r['ph']=='profiling' and len(dead)<100000: dead.append(sum(v for k,v in store.items() if uses[k][-1]<=t and meta[k][1]<=t)/max(tot,1)) if len(dead)*20<len(R) and hash(t)%20==0 else None
    return lost,sum(dead)/max(1,len(dead))
for n in sys.argv[2:]:
    R=load(n); print(f'== {n}: M tokens computed again in the timed phase'); print('| Capacity | '+' | '.join(['lru','lru-sub','gdsf','small','opt'])+' | dead share under lru |')
    for cap in caps:
        o=[sim(R,cap,p) for p in ('lru','lru-sub','gdsf','small','opt')]; print(f'| {cap/1e6:.0f}M | '+' | '.join(f'{x[0]/1e6:.2f}' for x in o)+f' | {100*o[0][1]:.0f}% |')
