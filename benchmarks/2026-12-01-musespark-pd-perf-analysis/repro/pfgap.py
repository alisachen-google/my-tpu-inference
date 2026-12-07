"""pfgap.py <sample.pf.txt.gz>: device idle gaps of the prefill joined with the first rank's PPTICK queue state and Prefill batch lines.
Samples are 40 s windows; pairing restarts at each window."""
import sys,gzip,re,collections,bisect,statistics as st
S=re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\((\w+)\)ExecutablesStart: \+\+in_flight_computations_count_: (\d+)')
D=re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\((\w+)\)ExecutablesComplete\(([^)]*)\): --in_flight_computations_count_: (\d+)')
T=re.compile(r'PPTICK t_ms=([\d.]+) it=(\d+) (.*)')
B=re.compile(r'\[\d+-\d+-\d+ (\d\d):(\d\d):(\d\d) \w+\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+).*?#queue-req: (\d+).*?#bootstrap-req: (\d+), #inflight-req: (\d+)')
ev=collections.defaultdict(list); ticks=[]; batches=[]
for l in gzip.open(sys.argv[1],'rt',errors='ignore'):
    m=S.match(l)
    if m: ev[m[4]].append((int(m[1])*3600+int(m[2])*60+float(m[3]),'s',None,int(m[5]))); continue
    m=D.match(l)
    if m: ev[m[4]].append((int(m[1])*3600+int(m[2])*60+float(m[3]),'d',m[5],int(m[6]))); continue
    m=T.search(l)
    if m:
        t=(float(m[1])/1e3)%86400; kv=dict(re.findall(r'(\w+)=([\d.]+)',m[3])); ticks.append((t,'idle' in m[3],int(float(kv.get('wait',0))),int(float(kv.get('boot',0))),int(float(kv.get('inflight',0))),'reqs' in kv)); continue
    m=B.search(l)
    if m: batches.append((int(m[1])*3600+int(m[2])*60+int(m[3]),int(m[4]),int(m[5]),int(m[6]),int(m[7]),int(m[8]),int(m[9])))
ticks.sort(); tt=[x[0] for x in ticks]
def state_at(t):
    i=bisect.bisect_right(tt,t)-1
    return ticks[i] if i>=0 and t-tt[i]<1.0 else None
for dev in sorted(ev):
    e=ev[dev]; span=busy=0.0; gaps=[]; q=collections.deque(); prev=None; skip=0; synced=False; last=None; fw=[]
    for t,k,name,cnt in e:
        if last is not None and t-last>5: synced=False; q.clear(); prev=None
        last=t
        if not synced:
            if k=='d': synced=True; skip=cnt; prev=t
            continue
        if k=='d' and skip>0 and not q: skip-=1; span+=t-prev; busy+=t-prev; prev=t; continue
        if k=='s': q.append(t)
        else:
            if not q: prev=t; continue
            ls=q.popleft()
            if ls>prev: gaps.append((prev,ls-prev))
            busy+=t-max(prev,ls); span+=t-prev; prev=t
            if 'fwd' in (name or ''): fw.append(t-max(prev,ls))
    if span<20: continue
    cls=collections.Counter(); n=collections.Counter()
    for g0,g in gaps:
        if g<0.005: c='<5ms'
        else:
            s=state_at(g0+min(g,0.3)/2)
            if s is None: c='no tick state'
            elif s[2]>0: c='queue has requests'
            elif s[3]>0: c='requests bootstrapping'
            elif s[4]>0: c='only in-flight (sending)'
            else: c='nothing anywhere'
            c=('gap 5-200ms: ' if g<0.2 else 'gap >200ms: ')+c
        cls[c]+=g; n[c]+=1
    print(f'== {dev}: {span:.0f} s sampled, busy {100*busy/span:.1f}%, idle {100*(span-busy)/span:.1f}%')
    for c,v in sorted(cls.items(),key=lambda kv:-kv[1]): print(f'   {100*v/span:5.1f}%  n={n[c]:4d}  mean {1e3*v/n[c]:7.1f} ms  {c}')
if batches:
    tok=[b[2] for b in batches]; print(f'batches {len(batches)}: new tokens mean {st.mean(tok):.0f} median {st.median(tok):.0f}; <=1024: {100*sum(t<=1024 for t in tok)/len(tok):.0f}%  >=4000: {100*sum(t>=4000 for t in tok)/len(tok):.0f}%; multi-seq batches {100*sum(b[1]>1 for b in batches)/len(batches):.0f}%; queue>0 at batch {100*sum(b[4]>0 for b in batches)/len(batches):.0f}%  bootstrap>0 {100*sum(b[5]>0 for b in batches)/len(batches):.0f}%')
