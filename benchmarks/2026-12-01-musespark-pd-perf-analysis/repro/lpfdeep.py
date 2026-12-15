import sys,re,gzip,calendar,bisect,collections,json
S=sys.argv[1]; J=sys.argv[2]
def ts(l):
    m=re.match(r'\[(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)',l); return calendar.timegm(tuple(int(x) for x in m.groups())) if m else None
D=[]
for l in gzip.open(f'{S}/db.{J}.txt.gz','rt',errors='ignore'):
    t=ts(l)
    if t is None: continue
    g=lambda k:float(re.search(re.escape(k)+r': ([\d.]+)',l).group(1))
    D.append((t,int(g('#running-req')),int(g('#prealloc-req')),int(g('#transfer-req')),int(g('#queue-req')),g('gen throughput (token/s)'),g('full token usage'),g('accept len')))
t1=D[-1][0]-30;t0=t1-3540
P=[]
for l in gzip.open(f'{S}/pf.{J}.txt.gz','rt',errors='ignore'):
    if 'Prefill batch' not in l: continue
    t=ts(l); g=lambda k:float(re.search(re.escape(k)+r': ([\d.]+)',l).group(1))
    P.append((t,int(g('#queue-req')),int(g('#bootstrap-req')),int(g('#inflight-req')),int(g('#new-token')),int(g('#cached-token')),int(g('#host-hit-token')),g('full token usage')))
PT=[p[0] for p in P]
# A: by running count
R=collections.defaultdict(lambda:[0,0.0]); tot=0
for i in range(len(D)-1):
    d=D[i]; dt=min(D[i+1][0]-d[0],5)
    if not(t0<=d[0]<=t1) or dt<=0: continue
    b=d[1]; R[b][0]+=dt; R[b][1]+=d[5]*dt; tot+=dt
print('A decode by running count: share of hour, mean gen tok/s (rank log)')
gt=0
for b in sorted(R):
    s,g=R[b]; gt+=g
    if s/tot>0.01: print(f'  run {b:2d}: {100*s/tot:5.1f}%  {g/s:7.0f} tok/s  per-req {g/s/max(b,1):6.1f}')
print(f'  mean gen {gt/tot:.0f} tok/s; at cap {R[16][1]/R[16][0]:.0f}; bound if always at cap {100*(R[16][1]/R[16][0])/(gt/tot)-100:+.1f}%')
# B: below-cap states with prefill state
st=collections.defaultdict(lambda:[0,0,0,0,0,0,0,0])
for i in range(len(D)-1):
    d=D[i]; dt=min(D[i+1][0]-d[0],5)
    if not(t0<=d[0]<=t1) or dt<=0: continue
    k=bisect.bisect_right(PT,d[0])-1; p=P[k] if k>=0 and d[0]-P[k][0]<=5 else None
    if d[1]>=16: c='at cap'
    elif d[4]>0: c='below, transferred waiting'
    elif d[2]>0: c='below, prealloc queue>0 (transfer window full?)'
    elif d[3]>0: c='below, in transfer only'
    else: c='below, nothing'
    x=st[c]; x[0]+=dt; x[1]+=d[1]*dt; x[2]+=d[2]*dt; x[3]+=d[3]*dt; x[4]+=d[5]*dt
    if p: x[5]+=dt; x[6]+=p[1]*dt; x[7]+=p[3]*dt
print('B states: share, running, prealloc, transfer, gen tok/s | prefill queue, inflight')
for c,x in sorted(st.items(),key=lambda z:-z[1][0]):
    print(f'  {c:48s} {100*x[0]/tot:5.1f}% run {x[1]/x[0]:4.1f} pre {x[2]/x[0]:4.1f} tr {x[3]/x[0]:4.1f} gen {x[4]/x[0]:5.0f} | pq {x[6]/max(x[5],1):4.1f} pin {x[7]/max(x[5],1):4.1f}')
# C: prefill scheduler stages per minute
agg=collections.Counter(); n=0; rows=[]
for l in gzip.open(f'{S}/cw.{J}.txt.gz','rt',errors='ignore'):
    t=ts(l)
    if t is None or 'over 60s' not in l or not(t0<=t<=t1+60): continue
    n+=1
    for k,c,ms in re.findall(r'(\w+) (\d+) / (\d+) ms',l): agg['w:'+k]+=int(ms); agg['n:'+k]+=int(c)
    m=re.search(r'stages ms: (.*?);',l)
    for k,v in re.findall(r'(\w+) (\d+)',m.group(1)): agg['s:'+k]+=int(v)
    for k,v in re.findall(r'(backup_\w+) (\d+)',l.split('tokens:')[1].split(';')[0]): agg['t:'+k]+=int(v)
print(f'C prefill scheduler, mean s per minute over {n} minutes')
for k,v in sorted(agg.items(),key=lambda z:-z[1]):
    if k[0]=='s': print(f'  stage {k[2:]:28s} {v/n/1000:6.1f} s')
for k,v in sorted(agg.items(),key=lambda z:-z[1]):
    if k[0]=='w' and v/n>300: print(f'  wait  {k[2:]:28s} {v/n/1000:6.1f} s  n/min {agg["n:"+k[2:]]/n:.0f}')
for k,v in agg.items():
    if k[0]=='t': print(f'  tokens/min {k[2:]} {v/n/1e6:.2f}M')
# D prefill usage
tp=[p for p in P if t0<=p[0]<=t1]
u=sorted(p[7] for p in tp); print('D prefill full token usage p10/p50/p90/max', u[len(u)//10],u[len(u)//2],u[9*len(u)//10],u[-1])
u=sorted(d[6] for d in D if t0<=d[0]<=t1); print('  decode full token usage p10/p50/p90/max', u[len(u)//10],u[len(u)//2],u[9*len(u)//10],u[-1])
u=[d[7] for d in D if t0<=d[0]<=t1]; print('  decode accept len mean', sum(u)/len(u))
