import sys,re,gzip,collections,statistics as S
f=sys.argv[1]
def tod(h,m,s): return int(h)*3600+int(m)*60+float(s)
rx=re.compile(r'I\d{4} (\d\d):(\d\d):(\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \(0x0x0_TC0\)Executables(Start|Complete)(?:\(([^)]*)\))?')
q=collections.deque(); prev=None; runs=[]; W=[]; B=[]; F=[]
for l in gzip.open(f,'rt',errors='ignore'):
    if l[:1]=='I':
        m=rx.match(l)
        if not m: continue
        t=tod(*m.groups()[:3])
        if m.group(4)=='Start': q.append(t)
        elif q:
            s=q.popleft(); a=s if prev is None else max(s,prev); prev=t; runs.append((a,t,m.group(5)))
        continue
    m=re.match(r'\[\d{4}-\d\d-\d\d (\d\d):(\d\d):(\d\d) TP0 EP0',l)
    if not m: continue
    t=tod(*m.groups())
    if 'Cache wait diag over' in l:
        w={k:int(ms)/1000 for k,c,ms in re.findall(r'(\w+) (\d+) / (\d+) ms',l)}
        w.update({'n_'+k:int(c) for k,c,ms in re.findall(r'(\w+) (\d+) / (\d+) ms',l)})
        W.append((t,w))
    elif 'Prefill batch' in l:
        B.append((t,int(re.search(r'#queue-req: (\d+)',l).group(1))))
    elif 'KV free fence over' in l:
        m2=re.search(r'device syncs (\d+) \([\d.]+ per allocation, ([\d.]+) ms\).*deferred (\d+), immediate (\d+), past write horizon (\d+)',l)
        if m2: F.append((t,)+tuple(float(x) for x in m2.groups()))
W=W[-60:-1]
rows=[]
for t,w in W:
    a0=t-60
    busy=sum(min(b,t)-max(a,a0) for a,b,n in runs if b>a0 and a<t)
    fw=[(a,b) for a,b,n in runs if a0<=a<t and n and 'unquant' in n]
    qs=[qq for tt,qq in B if a0<=tt<t]
    rows.append((60-busy, w.get('ack_wait',0), w.get('evict_for_alloc',0), len(fw), S.mean(qs) if qs else 0, w.get('n_evict_for_alloc',0)))
def corr(x,y):
    mx,my=S.mean(x),S.mean(y); return sum((a-mx)*(b-my) for a,b in zip(x,y))/((sum((a-mx)**2 for a in x)*sum((b-my)**2 for b in y))**.5)
idle=[r[0] for r in rows]; ack=[r[1] for r in rows]; ev=[r[2] for r in rows]; nf=[r[3] for r in rows]; qm=[r[4] for r in rows]
print('minutes',len(rows),'mean idle %.1f ack %.1f evict %.1f forwards/min %.0f'%(S.mean(idle),S.mean(ack),S.mean(ev),S.mean(nf)))
print('corr(idle,ack)=%.2f corr(forwards,ack)=%.2f corr(queue,ack)=%.2f'%(corr(idle,ack),corr(nf,ack),corr(qm,ack)))
for lo,hi in ((0,1),(1,3),(3,99)):
    r=[x for x in rows if lo<=x[4]<hi]
    if r: print('mean queue %d-%d: %2d min | idle %.1f s | evict %.1f s ack %.1f s | forwards %.0f | evict calls %.0f'%(lo,hi,len(r),S.mean([x[0] for x in r]),S.mean([x[2] for x in r]),S.mean([x[1] for x in r]),S.mean([x[3] for x in r]),S.mean([x[5] for x in r])))
F=F[-60:-1]
print('fence per min: device syncs %.1f, %.1f s waiting for the running forward; backup DMAs deferred %.1f, under the forward %.1f'%(S.mean([x[1] for x in F]),S.mean([x[2] for x in F])/1000,S.mean([x[3]+x[4] for x in F]),S.mean([x[5] for x in F])))
# gap histogram between forwards when queue>0 not available per gap; overall gaps before a forward
g=[]; last=None
for a,b,n in runs:
    if last is not None and a-last>0.005: g.append(a-last)
    last=b
T=W[0][0]-60
# --- lateness per forward: Start line = host issue time; late = issue - previous complete (>0 means device waited for the host)
print('--- per forward, minutes by mean queue')
rx2=re.compile(r'I\d{4} (\d\d):(\d\d):(\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \(0x0x0_TC0\)Executables(Start|Complete)(?:\(([^)]*)\))?')
q=collections.deque(); ev=[]; lastc=None
for l in gzip.open(f,'rt',errors='ignore'):
    if l[:1]!='I': continue
    m=rx2.match(l)
    if not m: continue
    t=tod(*m.groups()[:3])
    if m.group(4)=='Start': q.append((t,lastc))
    elif q:
        s,lc=q.popleft(); ev.append((s,t,m.group(5) or '',lc)); lastc=t
# idle gap attributed to the executable that ends it; group gaps into cycles ending at each forward
cyc=[]; gap=0.0; prevc=None
for s,t,n,lc in ev:
    if prevc is not None and s>prevc: gap+=s-prevc
    prevc=t if prevc is None else max(prevc,t)
    if 'unquant' in n: cyc.append((s,gap,t-max(s,lc or s))); gap=0.0
qm={}
for (t,w),r in zip(W,rows): qm[t]=r[4]
import bisect
ts=sorted(qm)
for lo,hi in ((0,1),(1,3),(3,99)):
    g=[]
    for s,gp,d in cyc:
        i=bisect.bisect_left(ts,s)
        if i<len(ts) and ts[i]-60<=s and lo<=qm[ts[i]]<hi: g.append(gp)
    if not g: continue
    g.sort(); late=[x for x in g if x>0.02]
    print('queue %d-%d: forwards %d, host-late (device waited >20 ms) %.0f%%; wait per late forward p50 %.0f p90 %.0f ms; idle from waits >100 ms %.0f%%, >500 ms %.0f%%'%(lo,hi,len(g),100*len(late)/len(g),1000*late[len(late)//2],1000*late[int(.9*len(late))],100*sum(x for x in g if x>.1)/sum(g),100*sum(x for x in g if x>.5)/sum(g)))
# regression idle ~ a + b*evict + c*loadback over minutes with queue>=1
import numpy as np
sel=[i for i,r in enumerate(rows) if r[4]>=1]
X=np.array([[1,rows[i][2],W[i][1].get('init_load_back',0)] for i in sel]); y=np.array([rows[i][0] for i in sel])
c,res,_,_=np.linalg.lstsq(X,y,rcond=None); pred=X@c
print('backlog minutes %d: idle = %.1f + %.2f*evict + %.2f*load_back ; R2 %.2f'%(len(sel),c[0],c[1],c[2],1-((y-pred)**2).sum()/((y-y.mean())**2).sum()))
