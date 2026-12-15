import sys,re,gzip,collections,pickle
S,J=sys.argv[1],sys.argv[2]
runs=pickle.load(open(f'{S}/runs.{J}.pkl','rb')); T0=22*3600+21*60+53
sec=lambda m:int(m.group(1))*3600+int(m.group(2))*60+int(m.group(3))
# decode state per second
D=[]
for l in gzip.open(f'{S}/db.{J}.txt.gz','rt',errors='ignore'):
    m=re.match(r'\[2026-12-14 (\d\d):(\d\d):(\d\d)',l)
    if not m: continue
    g=lambda k:int(re.search(re.escape(k)+r': (\d+)',l).group(1))
    D.append((sec(m),g('#running-req'),g('#prealloc-req'),g('#transfer-req'),g('#queue-req')))
st={}
for i in range(len(D)-1):
    d=D[i]; c='decode at cap' if d[1]>=16 else ('decode starved, prefill behind (prealloc queued)' if d[2]>0 else ('decode below cap, requests in transfer' if d[3]>0 or d[4]>0 else 'decode below cap, nothing coming'))
    for s in range(d[0],min(D[i+1][0],d[0]+5)): st[s]=c
# device busy/idle per second on prefill chip 0
busy=collections.Counter()
for a,b,n in runs:
    s=int(a)
    while s<b:
        busy[s]+=min(b,s+1)-max(a,s); s+=1
agg=collections.defaultdict(lambda:[0,0.0])
for s in range(T0,T0+3540):
    c=st.get(s)
    if c: agg[c][0]+=1; agg[c][1]+=min(busy[s],1.0)
print('prefill device by decode state: seconds, busy %, idle s')
ti=0
for c,(n,b) in sorted(agg.items(),key=lambda z:-z[1][0]): print(f'  {c:50s} {n:5d} s  busy {100*b/n:5.1f}%  idle {n-b:6.0f} s'); ti+=n-b
print('  idle total',round(ti))
# gaps with work waiting: batch lines + recompute diag waited
cyc=[]; gap=0.0
for i,(a,b,n) in enumerate(runs):
    if i and a-runs[i-1][1]>0.02 and runs[i-1][2]=='index_copy': gap=a-runs[i-1][1]
    if n.startswith('unquant'): cyc.append((a,gap)); gap=0.0
B=[]; cur=[]
for l in gzip.open(f'{S}/pd0.{J}.txt.gz','rt',errors='ignore'):
    m=re.match(r'\[2026-12-14 (\d\d):(\d\d):(\d\d) TP0 EP0',l)
    if not m: continue
    if 'Recompute diag' in l:
        w=re.search(r'waited=([\d.]+)s',l); p=re.search(r'prefix=(\d+)',l); cur.append((float(w.group(1)),int(p.group(1))))
    elif 'Prefill batch' in l:
        g=lambda k:int(re.search(re.escape(k)+r': (\d+)',l).group(1))
        B.append((sec(m),g('#queue-req'),g('#bootstrap-req'),cur)); cur=[]
j=0; out=collections.defaultdict(float); bystate=collections.defaultdict(lambda:collections.defaultdict(float))
for a,gp in cyc:
    s=int(a)
    while j<len(B) and B[j][0]<s-1: j+=1
    if not(j<len(B) and B[j][0]<=s+1): continue
    b=B[j]; j+=1
    if gp<=0: continue
    c=st.get(s,'?')
    if b[3]:
        w=max(x[0] for x in b[3]); work=min(gp,w); out['work waiting (request had been queued)']+=work; out['no ready request']+=gp-work
        bystate[c]['work']+=work; bystate[c]['nowork']+=gp-work
    elif b[1]>0: out['work waiting (others still queued)']+=gp; bystate[c]['work']+=gp
    else: out['unknown (small request, no wait record)']+=gp; bystate[c]['unk']+=gp
t=sum(out.values()); print('gap time split by whether a request was ready:')
for k,v in sorted(out.items(),key=lambda z:-z[1]): print(f'  {k:45s} {v:7.1f} s  {100*v/t:5.1f}%')
print('by decode state: gap s with work waiting / no ready request / unknown')
for c,d in bystate.items(): print(f'  {c:50s} {d["work"]:6.1f} / {d["nowork"]:6.1f} / {d["unk"]:6.1f}')
