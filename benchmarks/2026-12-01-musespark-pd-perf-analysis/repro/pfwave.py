"""pfwave.py <diag-prefill.txt.gz> [skip_s]: what sets each tick of the PP prefill wave, from the complete launch log of all
devices plus the per-rank host section log (PPSEC, SGLANG_PP_TICK_SECTIONS=1).
A tick on a device = its stage-forward program followed by the hand-off custom-kernel program that all devices run in step.
For each tick (devices matched by forward begin within 4 ms): tick length, each device's forward, and the hand-off floor.
  compute-bound tick: some device's hand-off is at its floor (that stage's forward set the tick)
  stalled tick: every device waits in the hand-off; the PPSEC lines ending in that tick name the host section that took long."""
import sys,gzip,re,collections,statistics as st
S=re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\((\w+)\)ExecutablesStart: \+\+in_flight_computations_count_: (\d+)')
D=re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\((\w+)\)ExecutablesComplete\(([^)]*)\): --in_flight_computations_count_: (\d+)')
P=re.compile(r' (PP\d+)\] PPSEC end_ms=([\d.]+) batch=(\d) (.*)')
skip=float(sys.argv[2]) if len(sys.argv)>2 else 0.0
ev=collections.defaultdict(list); sec=[]
for l in gzip.open(sys.argv[1],'rt',errors='ignore'):
    m=S.match(l)
    if m: ev[m[4]].append((int(m[1])*3600+int(m[2])*60+float(m[3]),'s',None)); continue
    m=D.match(l)
    if m: ev[m[4]].append((int(m[1])*3600+int(m[2])*60+float(m[3]),'d',m[5])); continue
    m=P.search(l)
    if m: sec.append(((float(m[2])/1e3)%86400,m[1],int(m[3]),[(a,int(b)) for a,b in (x.split(':') for x in m[4].split())]))
def ticks(e):
    out=[]; q=collections.deque(); prev=None; cur=None; first=None
    for t,k,name in e:
        if first is None: first=t
        if k=='s': q.append(t); continue
        if prev is None: prev=t; q.clear(); continue
        if not q: prev=t; continue
        ls=q.popleft(); b=max(prev,ls); gap=max(0.0,ls-prev)
        if name.endswith('_fwd') and 'dflash' not in name:
            if cur: out.append(cur)
            cur=dict(t0=b,fwd=t-b,hand=0.0,gap=gap,end=t)
        elif cur is not None:
            if 'custom_kernel' in name: cur['hand']+=t-b
            cur['gap']+=gap; cur['end']=t
        prev=t
    return [x for x in out if x['t0']-first>=skip]
T={d:ticks(sorted(e)) for d,e in ev.items()}
devs=sorted(T); print('devices',len(devs),'PPSEC lines',len(sec))
floor={}
for d in devs:
    tk=T[d]; hd=sorted(x['hand'] for x in tk); floor[d]=hd[len(hd)//20] if hd else 0
    tot=sum(x['fwd']+x['hand']+x['gap'] for x in tk)
    if not tk: continue
    print(f'{d}: ticks {len(tk)} forward {100*sum(x["fwd"] for x in tk)/tot:5.1f}% (mean {1e3*st.mean(x["fwd"] for x in tk):6.1f} ms)  hand-off {100*sum(x["hand"] for x in tk)/tot:5.1f}% (floor {1e3*floor[d]:.1f} ms)  idle gaps {100*sum(x["gap"] for x in tk)/tot:4.1f}%  tick mean {1e3*tot/len(tk):6.1f} ms')
# align ticks across devices on forward begin
ref=max(devs,key=lambda d: len(T[d])); idx={d:0 for d in devs}; rows=[]
for x in T[ref]:
    row={ref:x}
    for d in devs:
        if d==ref: continue
        tk=T[d]; i=idx[d]
        while i<len(tk) and tk[i]['t0']<x['t0']-0.004: i+=1
        idx[d]=i
        if i<len(tk) and abs(tk[i]['t0']-x['t0'])<=0.004: row[d]=tk[i]
    if len(row)==len(devs): rows.append(row)
print(f'ticks aligned on all {len(devs)} devices: {len(rows)} of {len(T[ref])}')
if not rows: sys.exit()
sec.sort(); import bisect; st_t=[s[0] for s in sec]
tot_tick=tot_own=0.0; cls=collections.Counter(); clst=collections.Counter(); slow=collections.Counter(); stall_sec=collections.Counter(); stall_rank=collections.Counter()
excess_compute=excess_stall=0.0
for row in rows:
    x=row[ref]; T_=x['fwd']+x['hand']
    waits={d:row[d]['hand']-floor[d] for d in devs}
    dmin=min(waits,key=waits.get); mean_fwd=st.mean(row[d]['fwd'] for d in devs); mx=max(row[d]['fwd'] for d in devs)
    tot_tick+=T_; tot_own+=mean_fwd
    if waits[dmin]<0.008:
        cls['compute-bound']+=1; clst['compute-bound']+=T_; slow[dmin]+=1; excess_compute+=T_-mean_fwd
    else:
        cls['stalled']+=1; clst['stalled']+=T_; excess_stall+=T_-mean_fwd
        # host sections ending inside this tick, longest
        i=bisect.bisect_left(st_t,x['t0']); best=None
        while i<len(sec) and sec[i][0]<=x['t0']+T_+0.02:
            for a,b in sec[i][3]:
                if best is None or b>best[2]: best=(sec[i][1],a,b)
            i+=1
        if best and best[2]>=20000: stall_sec[best[1]]+=waits[dmin]; stall_rank[best[0]]+=waits[dmin]
        else: stall_sec['(no long host section)']+=waits[dmin]
n=len(rows)
print(f'tick mean {1e3*tot_tick/n:.1f} ms; mean of the 8 forwards {1e3*tot_own/n:.1f} ms; tick / mean forward = {tot_tick/tot_own:.2f}x')
for k in cls: print(f'  {k}: {100*cls[k]/n:.1f}% of ticks, {100*clst[k]/tot_tick:.1f}% of tick time')
print(f'  time above the mean forward: set by the slowest stage {100*excess_compute/tot_tick:.1f}% of tick time, in stalled ticks {100*excess_stall/tot_tick:.1f}%')
print('  slowest stage when compute-bound: '+', '.join(f'{d}:{100*c/max(1,cls["compute-bound"]):.0f}%' for d,c in slow.most_common()))
tw=sum(stall_sec.values()) or 1
print('  stalled ticks, wait by the longest host section in the tick: '+', '.join(f'{k}:{100*v/tw:.0f}%' for k,v in stall_sec.most_common(8)))
print('  by rank: '+', '.join(f'{k}:{100*v/tw:.0f}%' for k,v in stall_rank.most_common(8)))
