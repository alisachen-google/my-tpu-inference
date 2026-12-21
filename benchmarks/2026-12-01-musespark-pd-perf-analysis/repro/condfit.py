"""condfit.py <run>...: prefill pass cost by content (least squares on queued passes) and decode output by batch size."""
import re,json,datetime as dt,collections,statistics as st,sys
import numpy as np
H='/mnt/disks/scratch/alisachen/ubench-muse/'
for n in sys.argv[1:]:
    ph=[json.loads(l)['metadata'] for l in open(H+'perreq/%s.jsonl'%n)]; t0=min(m['request_start_ns'] for m in ph if m['benchmark_phase']=='profiling')/1e9
    X=[];Y=[];pq=False;A=[]
    for l in open(H+'stall/%s.prefill.sel'%n,errors='replace'):
        if 'Prefill batch' not in l: continue
        m=re.search(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)',l); t=dt.datetime.strptime(m[1],'%Y-%m-%d %H:%M:%S').replace(tzinfo=dt.timezone.utc).timestamp()
        if not t0<=t<t0+2700: continue
        g=lambda k:(lambda m:float(m[1]) if m else 0)(re.search('#'+k+r': (\d+)',l)); p=re.search(r'input throughput \(token/s\): ([\d.]+)',l)
        if not p or float(p[1])<=0: continue
        new,q,c,ho,s=g('new-token'),g('queue-req'),g('cached-token'),g('host-hit-token'),g('new-seq'); d=1e3*new/float(p[1]); A.append((new,s,d,pq))
        if pq and d<4000: X.append([1,new/1e3,s,c/1e5,ho/1e5]);Y.append(d)
        pq=q>0
    X=np.array(X);Y=np.array(Y); b=np.linalg.lstsq(X,Y,rcond=None)[0]; print(n,'queued',len(Y),'ms = %.0f + %.1f/K new + %.1f/seq + %.1f/100K cached + %.1f/100K host'%tuple(b),'mean %.0f'%Y.mean(), 'passes',len(A),'seq/pass %.2f'%(sum(a[1] for a in A)/len(A)))
    for lo,hi in ((0,1100),(1100,2100),(2100,4100),(4100,8193)):
        r=[a[2] for a in A if lo<a[0]<=hi and a[3]]; r1=[a[2] for a in A if lo<a[0]<=hi and a[3] and a[1]==1]
        if r: print('   new %d-%d: n %d median %.0f ms; one sequence: n %d median %.0f'%(lo,hi,len(r),st.median(r),len(r1),st.median(r1) if r1 else 0))
    G=collections.defaultdict(list)
    for l in open(H+'stall/%s.decode.sel'%n,errors='replace'):
        a=re.search(r'#running-req: (\d+)',l); q=re.search(r'gen throughput \(token/s\): ([\d.]+)',l)
        if a and q: G[int(a[1])].append(float(q[1]))
    print('   gen tok/s by running',{k:round(st.median(v)) for k,v in sorted(G.items()) if len(v)>8})
