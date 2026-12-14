"""pfsum.py <gz of prefill rank-0 "Prefill batch" and "Recompute diag" lines> <label>: new and cached tok/s, hit rate from each request's first recompute line, zero-prefix requests of 60K or more, wait, and queue / bootstrap / inflight means over the timed hour."""
import sys,re,calendar,gzip,statistics as st
f,J=sys.argv[1],sys.argv[2]; B=[];R=[]
for l in gzip.open(f,'rt',errors='ignore'):
    m=re.match(r'\[(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)',l)
    if not m: continue
    t=calendar.timegm(tuple(int(x) for x in m.groups()))
    if 'Prefill batch' in l:
        g=lambda k: float(re.search(k+r': ([\d.]+)',l).group(1))
        B.append((t,g('#new-token'),g('#cached-token'),g('#host-hit-token'),g('#queue-req'),g('#bootstrap-req'),g('#inflight-req'),g('full token usage')))
    else:
        m2=re.search(r'rid=(\w+) isl=(\d+) waited=([\d.]+)s full_kv_hit=(\d+) .*prefix=(\d+) uncached=(\d+)',l)
        if m2: R.append((t,m2[1],int(m2[2]),float(m2[3]),int(m2[5]),int(m2[6])))
t1=max(B[-1][0],R[-1][0])-30;t0=t1-3500
b=[x for x in B if t0<=x[0]<=t1]; first={}
for r in R:
    if t0<=r[0]<=t1 and r[1] not in first: first[r[1]]=r
F=list(first.values()); isl=sum(r[2] for r in F); unc=sum(r[5] for r in F)
lost=[r for r in F if r[4]==0 and r[2]>=60000]; w=sorted(r[3] for r in F)
print(J,'| new tok/s %.0f'%(sum(x[1] for x in b)/3500),'cached tok/s %.0f'%(sum(x[2] for x in b)/3500),'| hit %.3f'%(1-unc/isl),'zero-prefix>=60K %d/%.1fM'%(len(lost),sum(r[2] for r in lost)/1e6),
 '| wait p50/p90 %.1f/%.1f'%(w[len(w)//2],w[int(len(w)*.9)]),'| queue %.1f bootstrap %.1f inflight %.1f usage %.2f'%tuple(st.mean(x[i] for x in b) for i in (4,5,6,7)))
