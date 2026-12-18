import sys,re,gzip,collections,statistics as st
f=sys.argv[1]
rx=re.compile(r'I\d{4} (\d\d):(\d\d):(\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \(0x0x0_TC0\)Executables(Start|Complete)(?:\(([^)]*)\))?')
q=collections.deque(); prev=None; F=[]; B=[]
for l in gzip.open(f,'rt',errors='ignore'):
    if l[:1]=='I':
        m=rx.match(l)
        if not m: continue
        t=int(m.group(1))*3600+int(m.group(2))*60+float(m.group(3))
        if m.group(4)=='Start': q.append(t)
        elif q:
            s=q.popleft(); a=s if prev is None else max(s,prev); prev=t
            if m.group(5) and m.group(5).startswith('unquant'): F.append((a,t-a,m.group(5)))
        continue
    m=re.match(r'\[\d{4}-\d\d-\d\d (\d\d):(\d\d):(\d\d) TP0 EP0',l)
    if m and 'Prefill batch' in l:
        g=lambda k:int(re.search(re.escape(k)+r': (\d+)',l).group(1))
        B.append((int(m.group(1))*3600+int(m.group(2))*60+int(m.group(3)),g('#new-seq'),g('#new-token'),g('#cached-token')))
print('all forwards',len(F),'all batches',len(B))
# greedy time-ordered match: each batch line is logged just before its forward starts; class must agree
j=0; P=[]; miss=0
for b in B:
    want='split3' if b[2]<=4096 else 'split4'
    k=j
    while k<len(F) and F[k][0]<b[0]-1.5: k+=1
    if k<len(F) and want in F[k][2] and F[k][0]<=b[0]+2.5: P.append((b,F[k][1])); j=k+1
    else: miss+=1
P=P[len(P)//4:]; print('matched (last 3/4)',len(P),'unmatched',miss)
def row(lbl,x):
    if len(x)>20: d=sorted(a for a,_ in x); print(f'  {lbl:28s} n={len(x):5d} median {1000*st.median(d):4.0f} ms  p25 {1000*d[len(d)//4]:4.0f}  p75 {1000*d[3*len(d)//4]:4.0f}  cached ctx median {st.median([c for _,c in x])/1000:4.0f}K')
print('by new tokens in the batch:')
for lo,hi in ((1,512),(513,1024),(1025,2048),(2049,3072),(3073,4096),(4097,5120),(5121,6144),(6145,7168),(7169,8191),(8192,8192)):
    row(f'{lo}-{hi}',[(d,b[3]) for b,d in P if lo<=b[2]<=hi])
print('8,192 graph, by cached context:')
for lo,hi in ((0,50),(50,100),(100,150),(150,250),(250,600)):
    row(f'ctx {lo}-{hi}K',[(d,b[3]) for b,d in P if b[2]>4096 and lo*1000<=b[3]<hi*1000])
print('8,192 graph, context 50-150K, by new tokens:')
for lo,hi in ((4097,5500),(5501,7000),(7001,8192)):
    row(f'{lo}-{hi}',[(d,b[3]) for b,d in P if lo<=b[2]<=hi and 50000<=b[3]<150000])
print('4,096 graph, context 50-150K, by new tokens:')
for lo,hi in ((1,1024),(1025,2500),(2501,4096)):
    row(f'{lo}-{hi}',[(d,b[3]) for b,d in P if lo<=b[2]<=hi and 50000<=b[3]<150000])
