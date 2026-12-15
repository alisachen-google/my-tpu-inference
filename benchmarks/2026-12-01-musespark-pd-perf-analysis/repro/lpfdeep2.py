import sys,re,gzip,calendar,bisect,collections,json
S=sys.argv[1]; J=sys.argv[2]
def ts(l):
    m=re.match(r'\[(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)',l); return calendar.timegm(tuple(int(x) for x in m.groups())) if m else None
D=[]
for l in gzip.open(f'{S}/db.{J}.txt.gz','rt',errors='ignore'):
    t=ts(l)
    if t is None: continue
    g=lambda k:float(re.search(re.escape(k)+r': ([\d.]+)',l).group(1))
    D.append((t,int(g('#running-req')),int(g('#prealloc-req')),int(g('#transfer-req')),int(g('#queue-req'))))
t1=D[-1][0]-30;t0=t1-3540
# per-second state
st={}
for i in range(len(D)-1):
    d=D[i]
    if not(t0<=d[0]<=t1): continue
    c='cap' if d[1]>=16 else ('starved' if d[2]>0 else ('pipe' if d[3]>0 else 'nothing'))
    for s in range(d[0],min(D[i+1][0],d[0]+5)): st[s]=c
agg=collections.defaultdict(lambda:[0,0,0,0,0,0.0]); secs=collections.Counter(st.values())
for l in gzip.open(f'{S}/pf.{J}.txt.gz','rt',errors='ignore'):
    if 'Prefill batch' not in l: continue
    t=ts(l); c=st.get(t)
    if c is None: continue
    g=lambda k:float(re.search(re.escape(k)+r': ([\d.]+)',l).group(1))
    a=agg[c]; a[0]+=1; a[1]+=g('#new-token'); a[2]+=g('#cached-token'); a[3]+=g('#host-hit-token'); a[4]+=g('#new-seq'); a[5]+=g('full token usage')
print('prefill by decode state: s, batches/s, seqs/s, new tok/s, prompt tok/s (new+cached), host share of hits, device usage')
for c,a in agg.items():
    s=secs[c]; print(f'  {c:8s} {s:5d} s  {a[0]/s:4.2f} b/s  {a[4]/s:4.2f} seq/s  {a[1]/s:6.0f} new/s  {(a[1]+a[2])/s/1000:5.0f}K tok/s  host {100*a[3]/max(a[2],1):4.1f}%  usage {a[5]/a[0]:.2f}')
# episodes of starved
ep=[];cur=None
for s in sorted(st):
    if st[s]=='starved':
        if cur and s-cur[1]<=3: cur[1]=s
        else:
            cur=[s,s]; ep.append(cur)
L=sorted(e[1]-e[0]+1 for e in ep); print('starved episodes',len(L),'total s',sum(L),'p50',L[len(L)//2],'p90',L[9*len(L)//10],'max',L[-1], 'share in episodes >=30s', sum(x for x in L if x>=30)/sum(L))
