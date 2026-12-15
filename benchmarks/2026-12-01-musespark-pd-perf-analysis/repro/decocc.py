"""decocc.py <decode rank-0 'Decode batch' lines gz> <prefill rank-0 'Prefill batch' lines gz> [cap=16]: over the timed
hour, how the decode's time splits by running requests and, when it is below its cap, where the other requests are
(transferred and waiting, in transfer = handshaken and still at the prefill or on the wire, waiting for preallocation,
or nowhere), with the prefill's queue at the same second."""
import sys,re,gzip,calendar,bisect,collections
cap=int(sys.argv[3]) if len(sys.argv)>3 else 16
def ts(l):
    m=re.match(r'\[(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)',l); return calendar.timegm(tuple(int(x) for x in m.groups())) if m else None
D=[]
for l in gzip.open(sys.argv[1],'rt',errors='ignore'):
    t=ts(l)
    if t is None: continue
    g=lambda k:int(re.search(re.escape(k)+r': (\d+)',l).group(1))
    D.append((t,g('#running-req'),g('#prealloc-req'),g('#transfer-req'),g('#queue-req')))
P=[]
for l in gzip.open(sys.argv[2],'rt',errors='ignore'):
    t=ts(l)
    if t is None: continue
    g=lambda k:int(re.search(re.escape(k)+r': (\d+)',l).group(1))
    P.append((t,g('#queue-req'),g('#bootstrap-req'),g('#inflight-req'),g('#new-seq')))
t1=D[-1][0]-30;t0=t1-3540; PT=[p[0] for p in P]
W=collections.Counter(); tot=0; S=collections.defaultdict(float); R=collections.Counter(); pipe=collections.Counter()
for i in range(len(D)-1):
    t,run,pre,tr,q=D[i]; dt=min(D[i+1][0]-t,5)
    if not (t0<=t<=t1) or dt<=0: continue
    tot+=dt; R[run]+=dt
    k=bisect.bisect_right(PT,t)-1; pq,pb,pi=(P[k][1],P[k][2],P[k][3]) if k>=0 and t-P[k][0]<=5 else (0,0,0)
    if run>=cap: c='at the cap'
    elif q>0: c='below cap, transferred requests waiting to join'
    elif tr>0 or pre>0: c='below cap, requests on their way (handshaken: at the prefill or in transfer)'
    else: c='below cap, nothing on its way'
    W[c]+=dt
    if run<cap:
        S['n']+=dt; S['run']+=run*dt; S['tr']+=tr*dt; S['pre']+=pre*dt; S['q']+=q*dt; S['pq']+=pq*dt; S['pb']+=pb*dt; S['pi']+=pi*dt
        pipe[min(run+tr+pre+q,cap+8)]+=dt
    S['all_tr']+=tr*dt; S['all_run']+=run*dt; S['all_q']+=q*dt; S['all_pre']+=pre*dt
print('timed hour %.0f s; mean running %.1f, in transfer %.1f, transferred waiting %.1f, waiting for preallocation %.1f'%(tot,S['all_run']/tot,S['all_tr']/tot,S['all_q']/tot,S['all_pre']/tot))
for k,v in W.most_common(): print('  %5.1f%%  %s'%(100*v/tot,k))
n=S['n']; print('while below the cap (%.0f%% of the hour): running %.1f, in transfer %.1f, transferred waiting %.2f, waiting for preallocation %.2f; prefill at that second: queue %.1f, bootstrap %.1f, inflight %.1f'%(100*n/tot,S['run']/n,S['tr']/n,S['q']/n,S['pre']/n,S['pq']/n,S['pb']/n,S['pi']/n))
print('while below the cap, share of time with running + on-the-way at or above the cap: %.0f%%'%(100*sum(v for k,v in pipe.items() if k>=cap)/n))
print('running distribution:',' '.join('%d:%.0f%%'%(k,100*v/tot) for k,v in sorted(R.items()) if v/tot>=0.015))
