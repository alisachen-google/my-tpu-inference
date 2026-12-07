"""pflock.py <sample.pf.txt.gz>: lockstep wait of the PP prefill from the launch log of two devices.
Per tick (a stage-forward program followed by the hand-off custom-kernel program, which every device of the slice
runs in step): forward ms, hand-off ms, tick ms. The hand-off's time beyond its floor is the wait for the slowest stage."""
import sys,gzip,re,collections,statistics as st
S=re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\((\w+)\)ExecutablesStart: \+\+in_flight_computations_count_: (\d+)')
D=re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\((\w+)\)ExecutablesComplete\(([^)]*)\): --in_flight_computations_count_: (\d+)')
ev=collections.defaultdict(list)
for l in gzip.open(sys.argv[1],'rt',errors='ignore'):
    m=S.match(l)
    if m: ev[m[4]].append((int(m[1])*3600+int(m[2])*60+float(m[3]),'s',None,int(m[5]))); continue
    m=D.match(l)
    if m: ev[m[4]].append((int(m[1])*3600+int(m[2])*60+float(m[3]),'d',m[5],int(m[6])))
def ticks(e):
    out=[]; q=collections.deque(); prev=None; skip=0; synced=False; last=None; cur=None
    for t,k,name,cnt in e:
        if last is not None and t-last>5: synced=False; q.clear(); cur=None
        last=t
        if not synced:
            if k=='d': synced=True; skip=cnt; prev=t
            continue
        if k=='d' and skip>0 and not q: skip-=1; prev=t; continue
        if k=='s': q.append(t)
        else:
            if not q: prev=t; continue
            ls=q.popleft(); b=max(prev,ls); gap=max(0.0,ls-prev)
            if name.endswith('_fwd') and 'dflash' not in name:
                if cur: out.append(cur)
                cur=dict(t0=b,fwd=t-b,hand=0.0,gap=gap,end=t)
            elif cur is not None:
                if 'custom_kernel' in name: cur['hand']+=t-b
                cur['gap']+=gap; cur['end']=t
            prev=t
    return out
T={d:ticks(e) for d,e in ev.items()}
for d,tk in sorted(T.items()):
    tk=[x for x in tk if x['end']-x['t0']<3]
    fw=[1e3*x['fwd'] for x in tk]; hd=[1e3*x['hand'] for x in tk]; gp=[1e3*x['gap'] for x in tk]
    tot=sum(fw)+sum(hd)+sum(gp); floor=sorted(hd)[len(hd)//20]
    q=lambda v,f: sorted(v)[int(f*(len(v)-1))]
    print(f'== {d}: ticks {len(tk)}, {tot/1e3:.0f} s; forward mean {st.mean(fw):.1f} ms (p50 {q(fw,.5):.0f}, p90 {q(fw,.9):.0f}); hand-off mean {st.mean(hd):.1f} ms (p5 {floor:.1f}, p50 {q(hd,.5):.0f}, p90 {q(hd,.9):.0f}); launch gaps mean {st.mean(gp):.1f} ms')
    wait=sum(max(0,h-floor) for h in hd)
    print(f'   share of device time: forward {100*sum(fw)/tot:.1f}%, hand-off {100*sum(hd)/tot:.1f}% (beyond its p5 floor: {100*wait/tot:.1f}%), idle gaps {100*sum(gp)/tot:.1f}%;  tick mean {tot/len(tk):.1f} ms = {(tot/len(tk))/st.mean(fw):.2f}x own forward')
ds=sorted(T)
if len(ds)==2:
    a,b=T[ds[0]],T[ds[1]]; j=0; pairs=[]
    for x in a:
        while j<len(b) and b[j]['t0']<x['t0']-0.003: j+=1
        if j<len(b) and abs(b[j]['t0']-x['t0'])<=0.003: pairs.append((x,b[j]))
    print(f'ticks whose forward begins within 3 ms on both devices: {len(pairs)} of {len(a)} / {len(b)}')
    if pairs:
        mn=[1e3*min(x['hand'],y['hand']) for x,y in pairs]
        slow=sum(1 for v in mn if v<8)
        print(f'   in {100*slow/len(pairs):.0f}% of them one of the two has a hand-off under 8 ms (it was the slowest stage of the tick); expected 25% if the slowest of 8 stages is uniform')
        d=[abs(1e3*((x["fwd"]+x["hand"])-(y["fwd"]+y["hand"]))) for x,y in pairs]
        print(f'   |forward+hand-off| difference between the two devices: median {st.median(d):.1f} ms, p90 {sorted(d)[int(.9*len(d))]:.1f} ms')
