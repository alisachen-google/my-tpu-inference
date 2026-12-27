"""relaytest.py <run>.prefill.gz <hh:mm:ss from> <hh:mm:ss to>: does a prefill stage wait for an earlier stage to form a LATER batch before it launches this one?
Follows every batch through the eight devices as stagewait.py does, takes from the PPFORM lines when stage 0 entered the result exchange of batch n+a, and compares that
moment with the launch of batch n on stage k (only batches with 5 or more requests queued). If results travel one step late, stage 1 cannot launch before stage 0 is at batch
n+1, and stage 2 not before n+2: then almost no launch comes more than 5 ms before the moment, and many late ones come right after it. Needs the step diagnostics (PPFORM)."""
import gzip,re,sys,collections,statistics as st
f,a,b=sys.argv[1:4]; sec=lambda s:int(s[:2])*3600+int(s[3:5])*60+float(s[6:]); A,B=sec(a),sec(b)
ORDER=['0x0x0_TC0','0x0x0_TC1','0x1x0_TC0','0x1x0_TC1','1x1x0_TC0','1x1x0_TC1','1x0x0_TC0','1x0x0_TC1']
rx=re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
Q=collections.defaultdict(collections.deque); F=collections.defaultdict(list); PF=[]
for l in gzip.open(f,'rt',errors='ignore'):
    if l[:2]=='[2':
        if 'PPFORM launch' in l:
            PF.append((sec(l[12:20]),{k:float(v) for k,v in re.findall(r'(\w+)=([\d.]+)',l.split('PPFORM launch')[1])}))
        continue
    if 'Executables' not in l: continue
    m=rx.match(l)
    if not m: continue
    t=sec(m[1]); d=m[2]
    if m[3]=='Start': Q[d].append(t)
    elif Q[d]:
        s=Q[d].popleft()
        if 'fwd' in (m[4] or '') and 'dflash' not in m[4]: F[d].append((s,t,int(re.search(r'split(\d+)',m[4])[1])))
n=[len(F[d]) for d in ORDER]; print('forwards per stage',n,'PPFORM launches',len(PF))
# align PPFORM launches with stage-0 forwards by interval
L0=[x[0] for x in F[ORDER[0]]]; i0=next(i for i,t in enumerate(L0) if t>=A); j0=next(j for j,p in enumerate(PF) if p[0]>=int(A))
best=None
for off in range(-60,61):
    e=[abs(1000*(L0[i0+k]-L0[i0+k-1])-PF[j0+off+k][1]['dt_ms']) for k in range(1,600) if 0<=j0+off+k<len(PF)]
    m=st.median(e)
    if best is None or m<best[0]: best=(m,off)
print('alignment: median |interval difference| %.2f ms at offset %d'%best); off=best[1]
def walk(src,dst,mp):
    out={}; p=0; last=-1
    for k,(L,c,z) in src:
        j=max(p,last+1)
        while j<len(dst) and dst[j][1]<=c+0.004: j+=1
        p=j; hit=None
        for q in range(j,min(j+4,len(dst))):
            if dst[q][1]-c>3: break
            if mp is None or mp.get(dst[q][2])==z: hit=q; break
        if hit is not None: out[k]=hit; last=hit
    return out
S0=F[ORDER[0]]; src=[(k,S0[k]) for k in range(len(S0)) if A-5<=S0[k][0]<=B]; idx={ORDER[0]:{k:k for k,_ in src}}; size={k:x[2] for k,x in src}
for d0,d in zip(ORDER,ORDER[1:]):
    cur=[(k,(0,F[d0][x][1],size[k])) for k,x in sorted(idx[d0].items())]
    m=walk(cur,F[d],None); cc=collections.defaultdict(collections.Counter)
    for k,q in m.items(): cc[F[d][q][2]][size[k]]+=1
    mp={z:c.most_common(1)[0][0] for z,c in cc.items()}; idx[d]=walk(cur,F[d],mp)
rows=[]
for i in sorted(idx[ORDER[7]]):
    j=j0+off+(i-i0)
    if S0[i][0]<A or not all(i in idx[d] for d in ORDER) or not 0<=j<len(PF): continue
    r=dict(PF[j][1]); r['t']=S0[i][0]; r['late']=[]; r['svc']=[]; r['inp']=[]
    for s,d in enumerate(ORDER):
        x=idx[d][i]; L,c,z=F[d][x]; P=F[d][x-1][1] if x else 0; I=F[ORDER[s-1]][idx[ORDER[s-1]][i]][1] if s else 0
        r['late'].append(1000*max(0,L-max(P,I))); r['svc'].append(1000*(c-max(P,I,L))); r['inp'].append(1000*max(0,I-max(P,L)))
    rows.append(r)

by={}
for i in sorted(idx[ORDER[0]]):
    j=j0+off+(i-i0)
    if 0<=j<len(PF): by[i]=PF[j][1]
def q(x,p): x=sorted(x); return x[min(len(x)-1,int(p*len(x)))]
def X0(i):            # stage 0 enters the result exchange of the step that forms batch i
    p=by.get(i)
    return None if p is None or p.get('empty') else S0[i][0]-(p['slot']+p['launch'])/1000.0
def run(k,ahead,lo=5,label=''):
    d=ORDER[k]; tot=viol=0; inlate=[]; ontime=[]; lat=0; part=0; bound=[0,0]
    for i in sorted(idx[d]):
        if i+ahead not in by or i not in by or S0[i][0]<A or S0[i][0]>B or by[i]['q']<lo or i not in idx[ORDER[k-1]]: continue
        X=X0(i+ahead)
        if X is None: continue
        x=idx[d][i]; L=F[d][x][0]; P=F[d][x-1][1]; I=F[ORDER[k-1]][idx[ORDER[k-1]][i]][1]; r=max(P,I)
        tot+=1; viol+=1000*(L-X)<-5; late=1000*(L-r)
        if late>5: inlate.append(1000*(L-X)); lat+=late; part+=1000*max(0,min(L,X)-r); bound[0]+=1; bound[1]+=0<=1000*(L-X)<15
        else: ontime.append(1000*(L-X))
    print(f"stage {k}, against stage 0's step n+{ahead}: {tot} batches, launched more than 5 ms before it {viol} ({viol/tot:.1%}); late launches {bound[0]}, of these within 15 ms after it {bound[1]} ({bound[1]/max(1,bound[0]):.0%}); lateness a batch {lat/tot:.0f} ms, of it before that moment {part/tot:.0f} ms; launch minus moment: late p5/p25/p50/p75 "+'/'.join('%.0f'%q(inlate,p) for p in (.05,.25,.5,.75))+"; in time "+'/'.join('%.0f'%q(ontime,p) for p in (.05,.25,.5,.75)))
for k,a in ((1,1),(1,2),(2,1),(2,2),(2,3),(3,2),(3,3),(4,2),(4,3),(4,4),(6,3),(6,4),(6,5)): run(k,a)
