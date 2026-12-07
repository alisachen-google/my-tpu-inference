import sys,gzip,re,collections,statistics as st
S=re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\((\w+)\)ExecutablesStart: \+\+in_flight_computations_count_: (\d+)')
D=re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\((\w+)\)ExecutablesComplete\(([^)]*)\): --in_flight_computations_count_: (\d+)')
ev=collections.defaultdict(list)
for l in gzip.open(sys.argv[1],'rt',errors='ignore'):
    m=S.match(l)
    if m: ev[m[4]].append((int(m[1])*3600+int(m[2])*60+float(m[3]),'s',None,int(m[5]))); continue
    m=D.match(l)
    if m: ev[m[4]].append((int(m[1])*3600+int(m[2])*60+float(m[3]),'d',re.sub(r'\d+','#',m[5]),int(m[6])))
only=sys.argv[2] if len(sys.argv)>2 else None
for dev in sorted(ev):
    e=ev[dev]
    # skip until queue state known: begin at first complete that leaves count 0, else pair FIFO from first start
    skip=0; q=collections.deque(); prev=None; per=collections.defaultdict(list); idle=0.0; idles=[]; busy=0.0; t0=None; t1=None; depth=[]
    synced=False
    for t,k,name,cnt in e:
        if not synced:
            if k=='d':
                synced=True; skip=cnt; prev=t; t0=t
            continue
        if k=='d' and skip>0 and not q:
            skip-=1; prev=t; t0=t; continue
        if k=='s':
            q.append(t); depth.append(cnt)
        else:
            if not q: prev=t; continue
            ls=q.popleft(); b=max(prev,ls); dur=t-b
            if ls>prev: idle+=ls-prev; idles.append(ls-prev)
            per[name].append(dur); busy+=dur; prev=t; t1=t
    if t0 is None or t1 is None:
        print(dev,'never drained to 0 in window; events',len(e)); continue
    span=t1-t0
    print(f'== {dev}: window {span:.1f}s busy {100*busy/span:.1f}% idle {100*idle/span:.1f}% (idle events {len(idles)}, median {1e3*st.median(idles) if idles else 0:.1f} ms, max {1e3*max(idles) if idles else 0:.0f} ms) queue depth at launch median {st.median(depth) if depth else 0}')
    bk=[(0,0.005),(0.005,0.03),(0.03,0.2),(0.2,9e9)]
    print('   idle by gap size: '+'  '.join(f'{int(a*1e3)}-{int(b*1e3) if b<1e3 else "inf"}ms: n={sum(1 for x in idles if a<=x<b)} {100*sum(x for x in idles if a<=x<b)/span:.1f}%' for a,b in bk))
    if only and dev!=only and only!='all': continue
    ex=sum(sum(max(0,x-1.25*st.median(v)) for x in v) for n,v in per.items() if len(v)>20 and st.median(v)>0.005)
    nx=sum(sum(1 for x in v if x>1.25*st.median(v)) for n,v in per.items() if len(v)>20 and st.median(v)>0.005)
    print(f'   time of big programs beyond 1.25x their median: {100*ex/span:.1f}% of window in {nx} instances; ticks/s {max(len(v) for n,v in per.items() if "fwd" in n)/span:.2f}')
    if only=='sum': continue
    rows=sorted(per.items(),key=lambda kv:-sum(kv[1]))[:12]
    for n,v in rows:
        print(f'   {100*sum(v)/span:5.1f}%  n={len(v):4d} median {1e3*st.median(v):8.2f} ms  mean {1e3*st.mean(v):8.2f}  max {1e3*max(v):8.1f}  {n[:60]}')
