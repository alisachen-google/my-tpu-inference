import re,sys,statistics as st,collections
D=sys.argv[1]; lo,hi='2026-12-01 04:15:48','2026-12-01 05:16:16'
pf=[];dc=[]
for l in open(D+'/server.log',errors='replace'):
    if not l.startswith('[2026'): continue
    ts=l[1:20]
    if not (lo<=ts<=hi): continue
    if 'Prefill batch' in l:
        g=dict(re.findall(r'#?([a-zA-Z\- ()/]+?): ([0-9.]+)',l.split('Prefill batch,')[1])); pf.append((ts,{k.strip():float(x) for k,x in g.items()}))
    elif 'Decode batch' in l:
        g=dict(re.findall(r'#?([a-zA-Z\- ()/]+?): ([0-9.]+)',l.split('Decode batch,')[1])); dc.append((ts,{k.strip():float(x) for k,x in g.items()}))
print('prefill lines',len(pf),'decode lines',len(dc)); print(pf[0][1].keys()); print(dc[0][1].keys())
def q(xs,p): xs=sorted(xs); return xs[min(len(xs)-1,int(p*len(xs)))]
def desc(n,xs): print(f'{n:28s} mean={st.mean(xs):.1f} p10={q(xs,.1):.1f} p50={q(xs,.5):.1f} p90={q(xs,.9):.1f} max={max(xs):.1f} sum={sum(xs):.0f}')
for k in ['new-seq','new-token','cached-token','hbm-hit-token','host-hit-token','running-req','queue-req','pending-token','input throughput (token/s)','full token usage']:
    desc('PF '+k,[d[k] for _,d in pf if k in d])
for k in ['running-req','accept len','gen throughput (token/s)','queue-req','full token usage']:
    desc('DC '+k,[d[k] for _,d in dc if k in d])
by=collections.defaultdict(list)
for _,d in dc: by[int(d['running-req'])].append((d['gen throughput (token/s)'],d['accept len']))
print('n  lines  thr_p50  thr_p90  thr_max  accept  step_ms@p90  step_ms@max   v2fit(6.5+1.27n)')
for n in sorted(by):
    t=[x for x,_ in by[n]]; a=st.mean(y for _,y in by[n])
    print(f'{n:2d} {len(t):5d} {q(t,.5):8.0f} {q(t,.9):8.0f} {max(t):8.0f} {a:6.2f} {1000*n*a/q(t,.9):9.1f} {1000*n*a/max(t):9.1f} {6.5+1.27*n:8.1f}')
# prefill batches per second timeline & chunk sizes
sz=collections.Counter(int(d['new-token'])//1024 for _,d in pf); print('new-token KiB hist',sorted(sz.items()))
