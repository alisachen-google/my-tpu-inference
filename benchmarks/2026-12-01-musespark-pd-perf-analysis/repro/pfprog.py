import sys,gzip,re,collections,statistics as st
S=re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\((\w+)\)ExecutablesStart: \+\+in_flight_computations_count_: (\d+)')
D=re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\((\w+)\)ExecutablesComplete\(([^)]*)\): --in_flight_computations_count_: (\d+)')
ev=collections.defaultdict(list)
for l in gzip.open(sys.argv[1],'rt',errors='ignore'):
    m=S.match(l)
    if m: ev[m[4]].append((int(m[1])*3600+int(m[2])*60+float(m[3]),'s',None,int(m[5]))); continue
    m=D.match(l)
    if m: ev[m[4]].append((int(m[1])*3600+int(m[2])*60+float(m[3]),'d',m[5],int(m[6])))
def progs(e):
    out=[]; q=collections.deque(); prev=None; skip=0; synced=False; last=None
    for t,k,name,cnt in e:
        if last is not None and t-last>5: synced=False; q.clear()
        last=t
        if not synced:
            if k=='d': synced=True; skip=cnt; prev=t
            continue
        if k=='d' and skip>0 and not q: skip-=1; prev=t; continue
        if k=='s': q.append(t)
        else:
            if not q: prev=t; continue
            ls=q.popleft(); b=max(prev,ls); out.append((b,t,name,ls)); prev=t
    return out
P={d:progs(e) for d,e in ev.items()}
for d,p in P.items():
    by=collections.defaultdict(list)
    for b,t,n,ls in p: by[re.sub(r'\d+','#',n)].append(t-b)
    print('==',d)
    for n,v in sorted(by.items(),key=lambda kv:-sum(kv[1]))[:5]:
        v=sorted(v); q=lambda f: 1e3*v[int(f*(len(v)-1))]
        print(f'  {n[:44]:44s} n={len(v):5d} total {sum(v):6.1f}s  p10 {q(.1):7.1f} p25 {q(.25):7.1f} p50 {q(.5):7.1f} p75 {q(.75):7.1f} p90 {q(.9):7.1f} p99 {q(.99):7.1f} ms')
import pickle; pickle.dump(P,open('/dev/shm/gsclog/iter/progs.pkl','wb'))
