"""stage0gap.py <log> <start> <end>: first-stage device idle, split by batches in the pipeline and by the PPFORM segments of the launch that ended it.
In flight = launched on stage 0 and not yet complete on stage 7, by device events (the host sees a result later than that)."""
import sys,re,io,contextlib,collections,gzip,bisect
src=open('stagewait.py').read(); buf=io.StringIO()
with contextlib.redirect_stdout(buf): exec(src)
d0,d7=ORDER[0],ORDER[7]
S0=sorted(al[d0][k][0] for k in R); E7=sorted(al[d7][k][1] for k in R)
rows=[]
for k in R:
    L,c,z=al[d0][k]; P=prev[d0][k]; g=L-P
    if g>0:
        nf=bisect.bisect_left(S0,L-1e-6)-bisect.bisect_right(E7,L); np=bisect.bisect_right(S0,P)-bisect.bisect_right(E7,P); rows.append((k,P,L,g,np,nf,z))
tot=sum(r[3] for r in rows); print('stage 0 idle %.1f%% of wall in %d gaps; mean gap %.0f ms'%(100*tot/W,len(rows),1000*tot/len(rows)))
for name,i in(('in flight when the gap opens',4),('in flight at the launch that ends it',5)):
    c=collections.Counter()
    for r in rows: c[r[i]]+=r[3]
    print(name+':',', '.join('%d: %.1f%%'%(k,100*v/W) for k,v in sorted(c.items())))
gl=collections.Counter()
for r in rows: gl[next(x for x in (.02,.05,.1,.2,.5,1,2,99) if r[3]<=x)]+=r[3]
print('by gap length (share of wall):',', '.join('<=%gs %.1f%%'%(k,100*v/W) for k,v in sorted(gl.items())))
# PPFORM launches: nth line in time order against the stage-0 forwards, by nearest second and running order
PF=[]; last=None
for l in gzip.open(f,'rt',errors='ignore'):
    if l[:2]=='[2' and 'PPFORM launch' in l[:70]:
        kv=dict(re.findall(r'(\w+)=(\S+)',l)); PF.append((sec(l[12:20]),kv))
if PF:
    pf=[p for p in PF if A-1<=p[0]<=B+1]; print('PPFORM launches',len(pf),'forwards',len(R))
    # align by offset maximising time agreement
    ks=R; best=min(range(-12,13),key=lambda o:sum(abs(pf[i+o][0]+0.5-al[d0][ks[i]][0]) for i in range(50,len(ks)-50) if 0<=i+o<len(pf)))
    seg=collections.Counter(); why=collections.Counter(); keys='form match evict hostload fence slot result release vote chunk hievt ingest boot xchg launch handoff ctl other'.split()
    gp={r[0]:r[3] for r in rows}; q0=0
    for i,k in enumerate(ks):
        if not 0<=i+best<len(pf) or k not in gp: continue
        kv=pf[i+best][1]; g=gp[k]; dt=float(kv['dt_ms'])/1e3; s={x:float(kv.get(x,0))/1e3 for x in keys}; t=sum(s.values()) or 1
        if kv.get('empty','0')!='0' or kv.get('why','none')!='none': why[kv.get('why')]+=g
        else: why['-']+=g
        if kv.get('q')=='0': q0+=g
        for x in keys: seg[x]+=g*s[x]/t
    print('offset',best,'| idle by why:',', '.join('%s %.1f%%'%(k,100*v/W) for k,v in why.most_common(8)),'| queue empty at the launch %.1f%%'%(100*q0/W))
    print('idle shared over the launch segments (pro rata, approximate):',', '.join('%s %.1f%%'%(k,100*v/W) for k,v in seg.most_common(12)))
