"""winfork.py <name> ...: timed-phase requests whose full KV was cached past the usable point (window missing), matched to the
client's records by prompt length: first turn of a conversation (forks from another one) or a later turn; and what a window
checkpoint every 16K / 32K tokens would leave to compute."""
import gzip,re,sys,collections
sys.path.insert(0,'perreq'); from reusepat import load
from losscause import rx,cost
for n in sys.argv[1:]:
    w=re.findall(r'(\d\d):(\d\d):(\d\d)',open(f'stall/{n}.collect.txt').read().split('timed window')[1])[:2]; A,B=[int(h)*3600+int(m)*60+int(s) for h,m,s in w]
    best={}; by=collections.defaultdict(list); T=0
    for r in load(n):
        r['first']=r['c'] not in best; r['p']=best.get(r['c'],0); best[r['c']]=max(r['p'],r['L']); by[r['L']].append(r)
        if r['ph']=='profiling': T+=cost(r['h'],r['L'])
    seen=set(); O=[]
    for l in gzip.open(f'stall/{n}.prefill.gz','rt',errors='replace'):
        m=rx.match(l) if 'Recompute diag' in l else None
        if not m or m[4] in seen: continue
        seen.add(m[4]); t=int(m[1])*3600+int(m[2])*60+int(m[3]); f,p=int(m[6]),int(m[10])
        if A<=t<=B and f-p>1024: O.append((f-p,int(m[5]),f,p,(by.get(int(m[5])) or [None])[0]))
    O.sort(key=lambda o:-o[0]); X=lambda q:sum(o[0] for o in O if q(o))/1e6; isf=lambda o:o[4] is not None and o[4]['first']
    C=sum(cost(o[3],o[2]) for o in O); s=lambda S:sum(cost(max(o[3],o[2]//S*S),o[2]) for o in O)
    print(f"{n}: {X(lambda o:True):.2f}M in {len(O)} | first turns {X(isf):.2f}M ({sum(map(isf,O))}), of them sub-agents {X(lambda o:isf(o) and o[4]['dep']>0):.2f}M | {100*C/T:.1f}% of prefill compute; left with a checkpoint every 32K {100*s(32768)/T:.1f}%, 16K {100*s(16384)/T:.1f}%")
    if n==sys.argv[1]: [print('   window missing',o[0],'prompt',o[1],'full KV to',o[2],'usable',o[3],'first' if isf(o) else 'later','depth',o[4]['dep'] if o[4] else '?') for o in O[:8]]
