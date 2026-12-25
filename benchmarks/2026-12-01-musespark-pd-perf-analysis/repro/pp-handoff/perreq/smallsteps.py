"""smallsteps.py <log> <start> <end>: steps by new tokens, prefix depth, batch size and queue, with the measured stage-0 service time (needs PPFORM lines)."""
import re,io,contextlib,collections,gzip,sys
src=open('stagewait.py').read()
with contextlib.redirect_stdout(io.StringIO()): exec(src)
PF=[]
for l in gzip.open(f,'rt',errors='ignore'):
    if l[:2]=='[2' and 'PPFORM launch' in l[:70]: PF.append((sec(l[12:20]),dict(re.findall(r'(\w+)=(\S+)',l))))
pf=[p for p in PF if A-1<=p[0]<=B+1]; d0=ORDER[0]; 
# PPFORM new-token bucket must equal the program size; choose the offset with the best rank agreement
import statistics as st
def score(o):
    x=[(int(pf[i+o][1]['new']),al[d0][k][2]) for i,k in enumerate(R) if 0<=i+o<len(pf)]
    c=collections.defaultdict(collections.Counter)
    for n,z in x: c[z][max(1024,1<<(max(n,1)-1).bit_length())]+=1
    return sum(v.most_common(1)[0][1] for v in c.values())/len(x)
o=max(range(-15,16),key=score); print('offset',o,'size agreement %.1f%%'%(100*score(o)))
T=collections.defaultdict(list)
for i,k in enumerate(R):
    if not 0<=i+o<len(pf): continue
    kv=pf[i+o][1]; n=int(kv['new']); p=int(kv['prefix']); bs=int(kv['bs']); L,c,z=al[d0][k]; s=c-max(prev[d0][k],L)
    nb='<1024' if n<1024 else '=1024' if n==1024 else '=2048' if n==2048 else '=4096' if n==4096 else '=8192' if n==8192 else 'other'
    pb=next(x for x in (64,128,256,400,600,2000) if p/bs<=x*1000)
    T[(nb,pb)].append((n,bs,int(kv['q'])>0,s,int(kv['infl'])))
print('| new | prefix per seq <=K | steps | one seq | queue not empty | mean infl | service ms | tokens share |'); tot=sum(x[0] for v in T.values() for x in v)
for k,v in sorted(T.items()):
    m=len(v); print(f"| {k[0]} | {k[1]} | {m} | {100*sum(x[1]==1 for x in v)/m:.0f}% | {100*sum(x[2] for x in v)/m:.0f}% | {sum(x[4] for x in v)/m:.1f} | {1000*sum(x[3] for x in v)/m:.0f} | {100*sum(x[0] for x in v)/tot:.1f}% |")
