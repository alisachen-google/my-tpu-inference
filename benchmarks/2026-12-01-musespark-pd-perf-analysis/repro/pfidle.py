"""pfidle.py <dir> <job>: for one P/D run's timed hour, where the prefill device's idle time goes. Needs in <dir>
pd0.<job>.txt.gz (prefill diag lines of chip 0x0x0_TC0 and of rank TP0 EP0) and db.<job>.txt.gz (decode rank 0
'Decode batch' lines). Prints the decode's states, the prefill device's busy share and idle seconds in each, the
gaps between batches split by whether a request was ready, and the prefill scheduler's per-minute waits by state."""
import sys,re,gzip,collections,math
S,J=sys.argv[1],sys.argv[2]; cap=int(sys.argv[3]) if len(sys.argv)>3 else 16
def tod(h,m,s): return int(h)*3600+int(m)*60+float(s)
D=[]
for l in gzip.open(f'{S}/db.{J}.txt.gz','rt',errors='ignore'):
    m=re.match(r'\[\d{4}-\d\d-\d\d (\d\d):(\d\d):(\d\d)',l)
    if not m: continue
    g=lambda k:float(re.search(re.escape(k)+r': ([\d.]+)',l).group(1))
    D.append((int(tod(*m.groups())),int(g('#running-req')),int(g('#prealloc-req')),int(g('#transfer-req')),int(g('#queue-req')),g('gen throughput (token/s)')))
T1=D[-1][0]-30; T0=T1-3540
NAMES=('decode at cap','decode starved, prefill behind','decode below cap, requests in transfer','decode below cap, nothing coming')
st={}; gen=collections.defaultdict(lambda:[0,0.0,0.0])
for i in range(len(D)-1):
    d=D[i]
    if not(T0<=d[0]<=T1): continue
    c=NAMES[0] if d[1]>=cap else (NAMES[1] if d[2]>0 else (NAMES[2] if d[3]>0 or d[4]>0 else NAMES[3]))
    n=min(D[i+1][0],d[0]+5)-d[0]
    for s in range(d[0],d[0]+n): st[s]=c
    gen[c][0]+=n; gen[c][1]+=d[5]*n; gen[c][2]+=d[1]*n
rx=re.compile(r'I\d{4} (\d\d):(\d\d):(\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \(0x0x0_TC0\)Executables(Start|Complete)(?:\(([^)]*)\))?')
q=collections.deque(); prev=None; runs=[]; B=[]; cur=[]; W=[]
for l in gzip.open(f'{S}/pd0.{J}.txt.gz','rt',errors='ignore'):
    if l[:1]=='I':
        m=rx.match(l)
        if not m: continue
        t=tod(m.group(1),m.group(2),m.group(3))
        if m.group(4)=='Start': q.append(t)
        elif q:
            s=q.popleft(); a=s if prev is None else max(s,prev); prev=t
            if T0<=a<=T1: runs.append((a,t,re.sub(r'\d+','#',m.group(5)).replace('tt_jit_','')))
        continue
    m=re.match(r'\[\d{4}-\d\d-\d\d (\d\d):(\d\d):(\d\d) TP0 EP0',l)
    if not m: continue
    t=int(tod(*m.groups()))
    if 'Recompute diag' in l:
        cur.append(float(re.search(r'waited=([\d.]+)s',l).group(1)))
    elif 'Prefill batch' in l:
        g=lambda k:int(re.search(re.escape(k)+r': (\d+)',l).group(1))
        B.append((t,g('#queue-req'),g('#bootstrap-req'),cur,g('#new-token'),g('#cached-token'),g('#host-hit-token'))); cur=[]
    elif 'Cache wait diag over' in l and T0+60<=t<=T1:
        w={k:int(ms)/1000 for k,c,ms in re.findall(r'(\w+) (\d+) / (\d+) ms',l)}
        w.update({'st_'+k:int(v)/1000 for k,v in re.findall(r'(\w+) (\d+)',re.search(r'stages ms: (.*?);',l).group(1))}); W.append((t,w))
busy=collections.Counter(); fw=[b-a for a,b,n in runs if n.startswith('unquant')]
for a,b,n in runs:
    s=int(a)
    while s<b: busy[s]+=min(b,s+1)-max(a,s); s+=1
tb=sum(b-a for a,b,n in runs)
print(f'{J}: window {T0//3600:02d}:{T0%3600//60:02d} to {T1//3600:02d}:{T1%3600//60:02d}; prefill device busy {100*tb/3540:.1f}%, forwards {len(fw)} x {1000*sum(fw)/len(fw):.0f} ms')
tg=sum(v[1] for v in gen.values()); ts=sum(v[0] for v in gen.values())
print(f'decode output mean {tg/ts:.0f} tok/s, at cap {gen[NAMES[0]][1]/gen[NAMES[0]][0]:.0f}; always at cap would be {100*(gen[NAMES[0]][1]/gen[NAMES[0]][0])/(tg/ts)-100:+.1f}%')
cyc=[]; gap=0.0
for i,(a,b,n) in enumerate(runs):
    if i and a-runs[i-1][1]>0.02 and not runs[i-1][2].startswith('unquant'): gap+=a-runs[i-1][1]
    if n.startswith('unquant'): cyc.append((a,gap)); gap=0.0
j=0; gs=collections.defaultdict(lambda:collections.defaultdict(float)); tok=collections.defaultdict(float)
for a,gp in cyc:
    s=int(a)
    while j<len(B) and B[j][0]<s-1: j+=1
    if not(j<len(B) and B[j][0]<=s+1): continue
    b=B[j]; j+=1; c=st.get(s)
    if c is None: continue
    tok[c]+=b[4]+b[5]
    if gp<=0: continue
    x=gs[c]
    if b[3]: w=max(b[3]); x['ready']+=min(gp,w); x['notready']+=gp-min(gp,w)
    elif b[1]>0: x['ready']+=gp
    else: x['unknown']+=gp
    x['n']+=1; x['q']+=b[1]; x['boot']+=b[2]; x['host']+= (b[6]>0)
print('state: share of hour | decode running, out tok/s | prefill busy, idle s, prompt tok/s | gap s: request ready / not ready / unknown | at gap end: queued, in bootstrap, share of next batches loading from host')
for c in NAMES:
    n=gen[c][0]
    if not n: continue
    bs=sum(min(busy[s],1.0) for s in range(T0,T1) if st.get(s)==c); x=gs[c]; k=max(x['n'],1)
    print(f'  {c:40s} {100*n/ts:5.1f}% | {gen[c][2]/n:4.1f} {gen[c][1]/n:5.0f} | {100*bs/n:5.1f}% {n-bs:5.0f} s {tok[c]/n/1000:4.0f}K | {x["ready"]:5.0f} / {x["notready"]:5.0f} / {x["unknown"]:5.0f} | {x["q"]/k:4.1f} {x["boot"]/k:4.1f} {100*x["host"]/k:3.0f}%')
# per-minute waits by how starved the minute was
rows=[]
for t,w in W:
    sv=sum(1 for s in range(t-60,t) if st.get(s)==NAMES[1]); rows.append((sv,w,sum(1-min(busy[s],1.0) for s in range(t-60,t))))
def show(name,R):
    if not R: return
    m=lambda k:sum(r[1].get(k,0) for r in R)/len(R)
    print(f'  {name:26s} {len(R):2d} min | device idle {sum(r[2] for r in R)/len(R):4.1f} | next_batch {m("st_get_next_batch_to_run"):4.1f} result {m("st_process_batch_result"):4.1f} queue {m("st_process_queue"):4.1f} other {m("st_other"):4.1f} | evict {m("evict_for_alloc"):4.1f} ack {m("ack_wait"):4.1f} load_back {m("load_back"):4.1f}')
print('prefill scheduler, s per minute:')
show('all minutes',rows); show('starved 20 s or more',[r for r in rows if r[0]>=20]); show('no starvation',[r for r in rows if r[0]==0])
