"""Replays the prefill's measured batches through a model of the eight stages' scheduler loops, to price how results
travel from stage to stage. usage: python3 relaysim.py <run>.prefill.gz <hh:mm:ss from> <hh:mm:ss to> [min queue [batches.json]]

Taken from the log, per batch: host work of the step (stage 0's PPFORM segments, used for every stage), whether forming it
waited for the device (fence), and the device time on each stage. Everything else follows from the loop
(scheduler_pp_mixin.event_loop_pp_disagg_prefill): what a stage may do when, given its own device, the input from the stage
before, and the results that come round the ring. `now` must reproduce the measured interval, trip and lateness; the other
rows change only the relay. The same batches in the same order: it says how much faster this work would pass, not what a
fuller queue would do with it. Needs a run with the step diagnostics (PPFORM lines)."""
import gzip,re,sys,collections,statistics as st
sys.setrecursionlimit(100000)
f,a,b=sys.argv[1:4]; QMIN=int(sys.argv[4]) if len(sys.argv)>4 else 5
sec=lambda s:int(s[:2])*3600+int(s[3:5])*60+float(s[6:]); A,B=sec(a),sec(b)
ORDER=['0x0x0_TC0','0x0x0_TC1','0x1x0_TC0','0x1x0_TC1','1x1x0_TC0','1x1x0_TC1','1x0x0_TC0','1x0x0_TC1']
rx=re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
Q=collections.defaultdict(collections.deque); F=collections.defaultdict(list); PF=[]
for l in gzip.open(f,'rt',errors='ignore'):
    if l[:2]=='[2':
        if 'PPFORM launch' in l: PF.append((sec(l[12:20]),{k:float(v) for k,v in re.findall(r'(\w+)=([\d.]+)',l.split('PPFORM launch')[1])}))
        continue
    if 'Executables' not in l: continue
    m=rx.match(l)
    if not m: continue
    t=sec(m[1]); d=m[2]
    if m[3]=='Start': Q[d].append(t)
    elif Q[d]:
        s=Q[d].popleft()
        if 'fwd' in (m[4] or '') and 'dflash' not in m[4]: F[d].append((s,t,int(re.search(r'split(\d+)',m[4])[1])))
L0=[x[0] for x in F[ORDER[0]]]; i0=next(i for i,t in enumerate(L0) if t>=A); j0=next(j for j,p in enumerate(PF) if p[0]>=int(A)); best=None
for off in range(-60,61):
    e=[abs(1000*(L0[i0+k]-L0[i0+k-1])-PF[j0+off+k][1]['dt_ms']) for k in range(1,600) if 0<=j0+off+k<len(PF)]
    m=st.median(e)
    if best is None or m<best[0]: best=(m,off)
off=best[1]; print('host and device launches aligned to %.2f ms'%best[0])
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
    r=dict(PF[j][1]); r['i']=i; r['svc']=[]; r['late']=[]; r['C']=[]; r['L']=[]
    for s,d in enumerate(ORDER):
        x=idx[d][i]; L,c,z=F[d][x]; P=F[d][x-1][1] if x else 0; I=F[ORDER[s-1]][idx[ORDER[s-1]][i]][1] if s else 0
        r['late'].append(1000*max(0,L-max(P,I))); r['svc'].append(1000*(c-max(P,I,L))); r['C'].append(c); r['L'].append(L)
    r['size']=z; rows.append(r)
R=[r for r in rows if r['q']>=QMIN and not r['empty']]; N=len(R); byi={r['i']:r for r in R}
HOST='result release vote chunk hievt ingest boot form match evict hostload handoff ctl other xchg'.split()
POST='form evict hostload'.split()                         # host work after the step's wait for the device, the rest comes before it
W1=[sum(r.get(k,0) for k in HOST if k not in POST) for r in R]; W2=[sum(r.get(k,0) for k in POST) for r in R]; FE=[r['fence']>2 for r in R]; LA=[r['launch'] for r in R]
lag=[1000*(r['L'][0]-byi[r['i']-8]['C'][7])-r['launch'] for r in R if r['i']-8 in byi and r['slot']>5]
if len(sys.argv)>5:       # the batches, for relayloop.py
    import json; json.dump([dict(before=W1[n],after=W2[n],fence=FE[n],launch=LA[n],device=R[n]['svc']) for n in range(N)],open(sys.argv[5],'w')); print('batches written to',sys.argv[5])
def show(name,iv,trip,late,slot,lagv): print(f"{name:34s} interval {iv:4.0f} ms  trip {trip:5.0f}  slot wait {slot:4.0f}  last stage done to result on stage 0 {lagv:4.0f}  launch late on stages 1-7: "+' '.join('%3.0f'%x for x in late)+f"  sum {sum(late):4.0f}")
mt=lambda x:sum(x)/len(x)
print(f'{N} batches with {QMIN}+ queued')
show('measured',mt([r['dt_ms'] for r in R]),mt([1000*(r['C'][7]-r['L'][0]) for r in R]),[mt([r['late'][s] for r in R]) for s in range(1,8)],mt([r['slot'] for r in R]),mt(lag))
def sim(eager=False,parity=True,commit=True,first=False,slots=9,hostx=1.0,d2h=4.0,hop=1.0,xfer=1.0,depth=2,nofence=False,digest=False,lastcommit=True,first0=False):
    """eager: a stage passes a result on when it has it, not in its next step. parity: even stages send first, odd ones receive
    first. commit: a stage waits until the next one has taken its previous result
    (lastcommit: the same for the last stage and stage 0). first: stages 1-7 launch before the exchange.
    first0: stage 0 launches before it receives the oldest result, if the hand-off has a free place; else the old order."""
    K=8; ahead=slots-1; FW=[0.0]*8; EA=[0]; X={}; RC={}; LN={}; CD={}; SE={}
    T0=0.0
    def c(k,n):
        if n<0 or k<0: return T0
        v=CD.get((k,n))
        if v is None: v=max(ln(k,n),c(k,n-1),(c(k-1,n)+xfer) if k else T0)+R[n]['svc'][k]; CD[k,n]=v
        return v
    def early(k,n):       # does stage k launch batch n before it receives the result of batch n-ahead?
        if k: return first
        return first0 and (n<depth or c(0,n-depth)<=x(0,n))
    def se(k,n):          # the host of stage k ends step n and starts step n+1
        if n<0: return T0
        v=SE.get((k,n))
        if v is None:
            v=ln(k,n) if not early(k,n) else max(ln(k,n),rc(k,n))
            if k<K-1 and n-depth>=0: v=max(v,c(k,n-depth))        # room in the hand-off's queue
            if k==K-1 and n>=1: v=max(v,c(k,n-1)+d2h)             # sends the previous result after this launch
            SE[k,n]=v
        return v
    def x(k,n):           # stage k has formed batch n and enters the exchange
        if n<0: return T0
        v=X.get((k,n))
        if v is None:
            t=se(k,n-1)
            if k: t=max(t,se(k-1,n-1))                            # its control message of step n
            if digest and k<K-1: t=max(t,se(k+1,n-2))             # the next stage has taken the digest of step n-1 (unified memory only)
            v=t+W1[n]*hostx
            if FE[n] and not nofence: w=max(v,c(k,n-1)); FW[k]+=w-v; v=w
            v+=W2[n]*hostx
            if commit and k<K-1:                                  # the next stage has taken the result sent one step ago
                m=n-1 if eager else n-2
                if m>=0: v=max(v,x(k+1,m))
            if lastcommit and k==K-1 and n-2+ahead<N and n>=2: v=max(v,x(0,n-2+ahead))   # stage 0 has taken the result sent one step ago
            X[k,n]=v
        return v
    def out(k,n):         # stage k hands the result of slot n-ahead to stage k+1
        if eager: return rc(k,n)+hop
        if n+1>=N: return rc(k,n)+hop
        return (x(k,n+1) if k%2==0 or not parity else rc(k,n+1))+hop
    def rc(k,n):          # stage k holds the result of batch n-ahead
        if n<0: return T0
        v=RC.get((k,n))
        if v is None:
            g=n-ahead
            t=(ln(k,n) if early(k,n) else x(k,n))
            if g>=0:
                if k==0: t=max(t,max(ln(7,g+1),c(7,g))+d2h) if g+1<N else t
                else: t=max(t,out(k-1,n))
            RC[k,n]=t; v=t
        return v
    def ln(k,n):
        if n<0: return T0
        v=LN.get((k,n))
        if v is None: v=(x(k,n) if early(k,n) else rc(k,n))+LA[n]; LN[k,n]=v; EA[0]+=k==0 and early(k,n)
        return v
    for n in range(N): ln(0,n)
    M=range(20,N-20)
    iv=(ln(0,N-20)-ln(0,20))/(N-40); trip=mt([c(7,n)-ln(0,n) for n in M]); slot=mt([rc(0,n)-x(0,n) for n in M])
    late=[mt([max(0,ln(k,n)-max(c(k,n-1),c(k-1,n))) for n in M]) for k in range(1,8)]
    lg=mt([rc(0,n)-c(7,n-ahead) for n in M if rc(0,n)-x(0,n)>5] or [0])
    global FWM,EARLY; FWM=[w/N for w in FW]; EARLY=EA[0]/N
    return iv,trip,late,slot,lg
base=sim(); show('model, relay as it is (now)',*base)
print(' '*34,'wait for the device while forming, mean a step: measured on stage 0 %.0f ms; model, stages 0-7: '%mt([r['fence'] for r in R])+' '.join('%.0f'%w for w in FWM)+f'; steps with one {sum(FE)/N:.0%}')
def row(name,**kw):
    r=sim(**kw); show(name,*r); print(' '*34,f'interval {r[0]/base[0]-1:+.1%}, launches a second {base[0]/r[0]-1:+.1%}')
row('no parity, still one step later',parity=False)
row('passed on at once',eager=True)
row('passed on at once, no commit wait',eager=True,commit=False,lastcommit=False)
row('the same, last stage still waits',eager=True,commit=False)
row('now, last stage does not wait',lastcommit=False)
row('at once, with the digest wait',eager=True,commit=False,lastcommit=False,digest=True)
row('launch before the exchange',first=True)
row('both, no commit wait',eager=True,first=True,commit=False,lastcommit=False)
row('at once, 10 slots',eager=True,commit=False,lastcommit=False,slots=10)
row('now, 10 slots',slots=10)
row('now, no fence waits',nofence=True)
row('at once, no fence waits',eager=True,commit=False,lastcommit=False,nofence=True)
row('stage 0 launches first, relay as it is',first0=True); print(' '*34,f'launches of stage 0 that took the new order: {EARLY:.0%}')
row('stage 0 first, passed on at once',first0=True,eager=True,commit=False,lastcommit=False); print(' '*34,f'launches of stage 0 that took the new order: {EARLY:.0%}')
row('every stage first, relay as it is',first0=True,first=True)
row('every stage first, passed on at once',first0=True,first=True,eager=True,commit=False,lastcommit=False); print(' '*34,f'launches of stage 0 that took the new order: {EARLY:.0%}')
