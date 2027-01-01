"""stagewait.py <PP prefill log gz> <start> <end>: per stage, wall time split into forward service and idle before each forward.
The nth forward of every stage's device is batch n. A forward can begin once: the device finished the previous forward (P), the previous
stage finished this batch (I), and its own host launched it (L). Idle = max(I, L) - P when positive; charged to 'input' if I >= L, else 'host launch'.
Transfer between stages is not separated from service. 'host launch late' counts from the input even while the device is still busy;
the last line counts only what is lost, launch after both input and device: 20 ms on odd and 50 to 60 ms on even stages while results
travel a step late (relaysim.py), about 5 ms once they are passed on at once (branch muse-main-pd-pp-relay)."""
import sys,re,gzip,collections
f, a, b = sys.argv[1:4]


def clock_seconds(value):
    return int(value[:2])*3600 + int(value[3:5])*60 + float(value[6:])


A, B = clock_seconds(a), clock_seconds(b)
if not 0 < B - A < 43200:
    raise ValueError("Use a same-day UTC measurement window shorter than 12 hours")
W = B - A


def sec(value):
    """Place log times on the day nearest this short, same-day benchmark.

    Startup/compilation may be on the preceding day. A raw 23:xx completion
    would otherwise stop the forward-only matching cursor at midnight.
    The short jobs inspected here fit within 12 hours of the window center.
    Do not round ordinary timestamps or discard the previous batch.
    """
    t = clock_seconds(value)
    delta = t - (A + B) / 2
    if delta > 43200:
        return t - 86400
    if delta < -43200:
        return t + 86400
    return t



ORDER=['0x0x0_TC0','0x0x0_TC1','0x1x0_TC0','0x1x0_TC1','1x1x0_TC0','1x1x0_TC1','1x0x0_TC0','1x0x0_TC1']
rx=re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
Q=collections.defaultdict(collections.deque); F=collections.defaultdict(list); BL=[]
for l in gzip.open(f,'rt',errors='ignore'):
    if l[:2]=='[2':
        if 'Prefill batch' in l and ' PP0 ' in l[:40]:
            g=lambda k:int(re.search(re.escape(k)+r': (\d+)',l)[1]); BL.append((sec(l[12:20]),g('#new-token'),g('#queue-req')))
        continue
    if 'Executables' not in l: continue
    m=rx.match(l)
    if not m: continue
    t=sec(m[1]); d=m[2]
    if m[3]=='Start': Q[d].append(t)
    elif Q[d]:
        s=Q[d].popleft(); n=m[4] or ''
        if 'fwd' in n and 'dflash' not in n: F[d].append((s,t,int(re.search(r'split(\d+)',n)[1])))
# Walk batch by batch: the match on stage i is the next forward there that completes after stage i-1 completed the batch, of the same size.
# Program ids can be numbered differently on a stage, so ids are first mapped by co-occurrence. Batches not matched on all stages are dropped.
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
src=[(k,F[ORDER[0]][k]) for k in range(len(F[ORDER[0]])) if A-5<=F[ORDER[0]][k][0]<=B]; idx={ORDER[0]:{k:k for k,_ in src}}; size={k:x[2] for k,x in src}
for d0,d in zip(ORDER,ORDER[1:]):
    cur=[(k,(0,F[d0][x][1],size[k])) for k,x in sorted(idx[d0].items())]
    m=walk(cur,F[d],None); cc=collections.defaultdict(collections.Counter)
    for k,q in m.items(): cc[F[d][q][2]][size[k]]+=1
    mp={z:c.most_common(1)[0][0] for z,c in cc.items()}; idx[d]=walk(cur,F[d],mp)
R=sorted(k for k in idx[ORDER[7]] if all(k in idx[d] for d in ORDER) and A<=F[ORDER[0]][k][0]); print('batches on all stages %d of %d'%(len(R),sum(A<=x[0] for k,x in src)))
al={d:{k:F[d][q][:2]+(size[k],) for k,q in idx[d].items()} for d in ORDER}
prev={d:{k:(F[d][q-1][1] if q else 0) for k,q in idx[d].items()} for d in ORDER}
print('median completion after stage 0 ms',[round(1000*sorted(al[d][k][1]-al[ORDER[0]][k][1] for k in R)[len(R)//2]) for d in ORDER])
print('| Stage | service | idle: input | idle: host launch | forward n | mean service ms |'); print('|---|---|---|---|---|---|')
svc=collections.defaultdict(lambda:[0,0.0]); lat=collections.Counter()
for i,d in enumerate(ORDER):
    sv=ii=ih=0
    for k in R:
        L,c,z=al[d][k]; P=prev[d][k]; I=al[ORDER[i-1]][k][1] if i else 0
        st=min(max(P,I,L),c); sv+=c-st; svc[(i,z)][0]+=1; svc[(i,z)][1]+=c-st
        g=max(I,L)-P
        if g>0:
            if I>=L: ii+=g
            else: ih+=g
        if i:
            lat['service']+=c-st; lat['behind own device']+=max(0,P-max(I,L)); lat['host launch late']+=max(0,L-max(I,0))
        else: lat['service']+=c-st; lat['queue at stage 0']+=max(0,P-L)
    print(f'| {i} | {100*sv/W:.1f}% | {100*ii/W:.1f}% | {100*ih/W:.1f}% | {len(R)} | {1000*sv/len(R):.1f} |')
n=len(R); tot=sum(al[ORDER[7]][k][1]-al[ORDER[0]][k][0] for k in R)/n
print('mean time through the pipeline %.0f ms; per batch ms:'%(1000*tot),{k:round(1000*v/n) for k,v in lat.items()})
late=[1000*sum(max(0,al[d][k][0]-max(prev[d][k],al[ORDER[i]][k][1])) for k in R)/n for i,d in enumerate(ORDER[1:])]
print('launched after input and device were ready, ms a batch on stages 1 to 7: '+' '.join('%.0f'%x for x in late)+', together %.0f'%sum(late))
zs=sorted({z for i,z in svc})
print('service ms by size (split id): '+'; '.join('split%d n=%d '%(z,svc[(0,z)][0])+' '.join('%.0f'%(1000*svc[(i,z)][1]/max(1,svc[(i,z)][0])) for i in range(8)) for z in zs))
# service of a stage by whether all stages equal: bottleneck per batch
print('slowest stage per batch:',collections.Counter(max(range(8),key=lambda i:al[ORDER[i]][k][1]-min(max(prev[ORDER[i]][k],al[ORDER[i-1]][k][1] if i else 0,al[ORDER[i]][k][0]),al[ORDER[i]][k][1])) for k in R).most_common())
print("stage-0 service per new token us %.2f"%(1e6*sum(svc[(0,z)][1] for z in zs)/max(1,sum(x[1] for x in BL if A<=x[0]<=B))))
b2=[x for x in BL if A<=x[0]<=B]; h=collections.Counter(); tk=collections.Counter()
for t,x,q in b2:
    e=next(k for k in (64,256,512,1024,2048,4096,6144,8192,1<<20) if x<=k); h[e]+=1; tk[e]+=x
S=sum(tk.values()); print('new tokens per step:',', '.join(f'<={k}: {100*h[k]/len(b2):.0f}% steps {100*tk[k]/S:.1f}% tokens' for k in sorted(h)),'| queue empty at %.0f%% of steps'%(100*sum(q==0 for _,_,q in b2)/len(b2)))
