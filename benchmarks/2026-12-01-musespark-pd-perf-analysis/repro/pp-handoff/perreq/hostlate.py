"""hostlate.py <log> <start> <end>: how late each stage's host launches after the stage could have started, for batches with and without a host prefix load (needs PPFORM lines)."""
import re,io,contextlib,collections,gzip,sys
src=open('smallsteps.py').read()
with contextlib.redirect_stdout(io.StringIO()): exec(src)
G=collections.defaultdict(lambda:[0]+[0.0]*8+[0.0]*8)
for i,k in enumerate(R):
    if not 0<=i+o<len(pf): continue
    kv=pf[i+o][1]; h=int(kv['host']); g='host load' if h>0 else 'no host load'
    ev=float(kv['evict']); g+=', evict>=20ms' if ev>=20 else ', evict<20ms'
    r=G[g]; r[0]+=1
    for j,d in enumerate(ORDER):
        L,c,z=al[d][k]; I=al[ORDER[j-1]][k][1] if j else 0; P=prev[d][k]
        r[1+j]+=max(0,L-max(I,P)) if j else max(0,L-P)
        r[9+j]+=(c-min(max(P,I,L),c))
print('| batches | n | launch later than input and device ready, ms, stages 0..7 | share of all lateness, stages 1..7 |'); tot=sum(sum(r[2:9]) for r in G.values())
for g,r in sorted(G.items()): print(f"| {g} | {r[0]} | "+' '.join('%.0f'%(1000*x/r[0]) for x in r[1:9])+f" | {100*sum(r[2:9])/tot:.0f}% |")
print('lateness of stages 1..7 summed: %.0f s of 7 x %.0f s'%(tot,W))
