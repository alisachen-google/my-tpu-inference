"""pfwave.py <diag-prefill.txt.gz> [skip_s | HH:MM:SS start] [extra file with PPSEC lines]; PFWAVE_END=HH:MM:SS ends the window: what sets each tick of the PP prefill wave, from the complete launch log of all
devices (TPU VLOG ExecutablesStart / ExecutablesComplete) plus the per-rank host section log (PPSEC, SGLANG_PP_TICK_SECTIONS=1).
A tick on a device = its stage-forward program followed by the hand-off custom-kernel program, which ends on all devices
together. The device whose hand-off BEGINS last is the one the others waited for (the "last joiner"); its tick is split into
  host before forward (device had no program), its forward, host before hand-off (forward done, hand-off not yet launched),
  hand-off itself.
The lockstep loss is the last joiner's forward minus the mean forward of the stages in that tick."""
import sys,gzip,re,collections,statistics as st,bisect
S=re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\((\w+)\)ExecutablesStart: \+\+in_flight_computations_count_: (\d+)')
D=re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\((\w+)\)ExecutablesComplete\(([^)]*)\): --in_flight_computations_count_: (\d+)')
P=re.compile(r' (PP\d+)\] PPSEC end_ms=([\d.]+) batch=(\d) (.*)')
a2=sys.argv[2] if len(sys.argv)>2 else '0'
t_from=sum(float(x)*m for x,m in zip(a2.split(':'),(3600,60,1))) if ':' in a2 else None; skip=0.0 if t_from is not None else float(a2)
ev=collections.defaultdict(list); sec=[]
for l in gzip.open(sys.argv[1],'rt',errors='ignore'):
    m=S.match(l)
    if m: ev[m[4]].append((int(m[1])*3600+int(m[2])*60+float(m[3]),0,None)); continue
    m=D.match(l)
    if m: ev[m[4]].append((int(m[1])*3600+int(m[2])*60+float(m[3]),1,m[5])); continue
    m=P.search(l)
    if m: sec.append(((float(m[2])/1e3)%86400,m[1],int(m[3]),[(a,int(b)) for a,b in (x.split(':') for x in m[4].split())]))
def programs(e):
    """Programs run one at a time per device in launch order: begin = max(previous end, own launch)."""
    out=[]; q=collections.deque(); prev=None
    for t,k,name in e:
        if k==0: q.append(t); continue
        if prev is None or not q: prev=t; q.clear(); continue
        ls=q.popleft(); out.append((max(prev,ls),t,ls,name)); prev=t
    return out
PR={d:programs(sorted(e)) for d,e in ev.items()}
devs=sorted(d for d in PR if len(PR[d])>1000)
isf=lambda n: n.endswith('_fwd') and 'dflash' not in n
# the hand-off ends on all devices together: take the ends from the device with the fewest custom kernels and
# keep those that every device also has (within 4 ms)
ref=min(devs,key=lambda d: sum(1 for x in PR[d] if 'custom_kernel' in x[3]))
ends=[x[1] for x in PR[ref] if 'custom_kernel' in x[3]]
H={}
for d in devs:
    hk=[x for x in PR[d] if 'custom_kernel' in x[3]]; he=[x[1] for x in hk]; m={}
    for k,t in enumerate(ends):
        i=bisect.bisect_left(he,t-0.004)
        if i<len(he) and he[i]<=t+0.004: m[k]=hk[i]
    H[d]=m
common=[k for k in range(len(ends)) if all(k in H[d] for d in devs)]
t_first=ends[common[0]]
common=[k for k in common if (ends[k]>=t_from if t_from is not None else ends[k]-t_first>=skip)]
import os
if os.environ.get('PFWAVE_END'):
    t_to=sum(float(x)*m for x,m in zip(os.environ['PFWAVE_END'].split(':'),(3600,60,1))); common=[k for k in common if ends[k]<=t_to]
print('devices',len(devs),'PPSEC lines',len(sec),f'hand-offs on {ref}: {len(ends)}, common to all devices: {len(common)+0}', 'span %.0f s'%(ends[common[-1]]-ends[common[0]]))
rows=[]; allrows=[]; OT={d:collections.Counter() for d in devs}
pidx={d:0 for d in devs}
for a,b in zip(common,common[1:]):
    if b!=a+1: continue
    t0,t1=ends[a],ends[b]; row={}
    for d in devs:
        pr=PR[d]; i=pidx[d]
        while i<len(pr) and pr[i][1]<=H[d][a][1]+1e-9: i+=1
        pidx[d]=i; hb=H[d][b][0]; fwd=pre=mid=0.0; fb=fe=None; k=i
        while k<len(pr) and pr[k][1]<=hb+1e-9:
            bg,en,ls,name=pr[k]
            if isf(name):
                fwd+=en-bg; fe=en
                if fb is None: fb=bg
            elif fb is None: pre+=en-bg; OT[d]['before forward: '+re.sub(r'\d+','#',name)[7:]]+=en-bg
            else: mid+=en-bg; OT[d]['after forward: '+re.sub(r'\d+','#',name)[7:]]+=en-bg
            k+=1
        if fb is None: row[d]=dict(t0=t0,he=t1,hb=hb,fb=None,fe=None,fwd=0.0,pre=pre,mid=0.0,idle_pre=max(0.0,hb-t0-pre),idle_mid=0.0,empty=True)
        else: row[d]=dict(t0=t0,he=t1,hb=hb,fb=fb,fe=fe,fwd=fwd,pre=pre,mid=mid,idle_pre=max(0.0,fb-t0-pre),idle_mid=max(0.0,hb-fb-fwd-mid),empty=False)
    allrows.append(row)
    if not any(x['empty'] for x in row.values()): rows.append(row)
tk=lambda r: r[devs[0]]['he']-r[devs[0]]['t0']
aspan=sum(tk(r) for r in allrows)
print(f'all ticks: {len(allrows)}, {aspan:.0f} s. By number of stages running a forward (ticks / share of time / mean tick ms / device time in forwards):')
byn=collections.defaultdict(list)
for r in allrows: byn[sum(1 for x in r.values() if not x['empty'])].append(r)
for k in sorted(byn):
    v=byn[k]; t=sum(tk(r) for r in v)
    print(f'   {k} stages: n={len(v):5d} {100*t/aspan:5.1f}% of time, mean tick {1e3*t/len(v):6.1f} ms, forwards fill {100*sum(x["fwd"] for r in v for x in r.values())/(len(devs)*t) if t else 0:5.1f}% of the 8 devices')
tf=sum(x['fwd'] for r in allrows for x in r.values())
act=[r for r in allrows if any(not x['empty'] for x in r.values())]; tact=sum(tk(r) for r in act)
mx=sum(max(x['fwd'] for x in r.values()) for r in act)
print(f'device time over all ticks: forwards {100*tf/(len(devs)*aspan):.1f}%; ticks with no forward anywhere {100*(aspan-tact)/aspan:.1f}% of time')
print(f'in ticks with at least one forward ({100*tact/aspan:.1f}% of time): longest forward of the tick {100*mx/tact:.1f}% of the tick, rest (hand-off, host) {100*(tact-mx)/tact:.1f}%;')
print(f'   device time: forwards {100*tf/(len(devs)*tact):.1f}%, empty stage slots {100*sum(max(y["fwd"] for y in r.values()) for r in act for x in r.values() if x["empty"])/(len(devs)*tact):.1f}%, running stages waiting for the longest forward {100*sum(max(y["fwd"] for y in r.values())-x["fwd"] for r in act for x in r.values() if not x["empty"])/(len(devs)*tact):.1f}%, hand-off and host {100*(tact-mx)/tact:.1f}%')
full=rows; rows=act; span=sum(tk(r) for r in rows); n=len(rows)
print(f'ticks with a forward on at least one device: {n}, {span:.0f} s, mean tick {1e3*span/n:.1f} ms (per-device lines below are over these)')
for d in devs:
    v=[r[d] for r in rows]; f=lambda k: 100*sum(x[k] for x in v)/span
    print(f'{d}: forward {f("fwd"):5.1f}% (mean {1e3*st.mean(x["fwd"] for x in v):6.1f} p50 {1e3*st.median(x["fwd"] for x in v):4.0f} p90 {1e3*sorted(x["fwd"] for x in v)[int(.9*n)]:4.0f} ms) | hand-off (incl. wait) {100*sum(x["he"]-x["hb"] for x in v)/span:5.1f}% | programs before fwd {f("pre"):4.1f}% after fwd {f("mid"):4.1f}% | no program before fwd {f("idle_pre"):4.1f}% after fwd {f("idle_mid"):4.1f}% | '+', '.join(f'{k[:34]} {x:.0f}s' for k,x in OT[d].most_common(2)))
if len(sys.argv)>3:
    for l in open(sys.argv[3],errors='ignore'):
        m=P.search(l)
        if m: sec.append(((float(m[2])/1e3)%86400,m[1],int(m[3]),[(a,int(b)) for a,b in (x.split(':') for x in m[4].split())]))
sec.sort(); st_t=[s[0] for s in sec]
A=collections.Counter(); who=collections.Counter(); whoT=collections.Counter(); who_empty=collections.Counter()
lab0=lambda Tk: '<0.2' if Tk<.2 else '0.2-0.4' if Tk<.4 else '0.4-0.6' if Tk<.6 else '0.6-1.5' if Tk<1.5 else '>=1.5'
B={k:collections.Counter() for k in ('<0.2','0.2-0.4','0.4-0.6','0.6-1.5','>=1.5')}; BT=collections.Counter(); BN=collections.Counter()
longsec=collections.Counter(); longsec_rank=collections.Counter(); floor=sorted(min(r[d]['he']-r[d]['hb'] for d in devs) for r in rows)[n//20]
for row in rows:
    x0=row[devs[0]]; Tk=x0['he']-x0['t0']
    X=max(devs,key=lambda d: row[d]['hb']); x=row[X]
    fmean=st.mean(row[d]['fwd'] for d in devs if not row[d]['empty'])
    c={}
    if x['empty']: who_empty[lab0(Tk)]+=Tk
    c['hand-off itself (last joiner)']=x['he']-x['hb']
    c['forward: mean of the running stages']=min(fmean,x['fwd'])
    c['forward: last joiner above the mean (lockstep)']=max(0.0,x['fwd']-fmean)
    c['programs before the forward (last joiner)']=x['pre']
    c['programs between forward and hand-off (last joiner)']=x['mid']
    c['no program before the forward or, on an empty stage, before its hand-off (last joiner: host)']=x['idle_pre']
    c['no program between forward and hand-off (last joiner: host)']=x['idle_mid']
    lab='<0.2' if Tk<.2 else '0.2-0.4' if Tk<.4 else '0.4-0.6' if Tk<.6 else '0.6-1.5' if Tk<1.5 else '>=1.5'
    for k,v in c.items(): A[k]+=v; B[lab][k]+=v
    BT[lab]+=Tk; BN[lab]+=1; who[X]+=1; whoT[X]+=Tk
    if Tk>=0.6:
        i=bisect.bisect_left(st_t,x0['t0']-0.05); best=None
        while i<len(sec) and sec[i][0]<=x0['he']+0.05:
            for a,b in sec[i][3]:
                if best is None or b>best[2]: best=(sec[i][1],a,b)
            i+=1
        if best: longsec[best[1]]+=Tk; longsec_rank[best[0]]+=Tk
print(f'hand-off floor (p5 of the shortest hand-off in a tick) {1e3*floor:.1f} ms. Share of tick time by component of the last joiner:')
for k,v in A.most_common(): print(f'   {k:70s} {100*v/span:5.1f}%  ({1e3*v/n:6.1f} ms per tick)')
print('by tick length:')
for lab in B:
    if not BN[lab]: continue
    print(f'   {lab:8s} n={BN[lab]:5d} {100*BT[lab]/span:5.1f}% of time: '+', '.join(f'{k[:40]} {100*v/BT[lab]:.0f}%' for k,v in B[lab].most_common()))
print('time in ticks whose last joiner had no forward (its host launched the hand-off last): '+', '.join(f'{k} {100*v/span:.1f}%' for k,v in who_empty.items()))
print('last joiner by device (share of ticks / of time): '+', '.join(f'{d} {100*who[d]/sum(who.values()):.0f}%/{100*whoT[d]/span:.0f}%' for d in devs))
if longsec:
    tw=sum(longsec.values())
    print('ticks of 0.6 s or more, longest host section inside the tick (share of their time): '+', '.join(f'{k} {100*v/tw:.0f}%' for k,v in longsec.most_common(6))+' | by rank: '+', '.join(f'{k} {100*v/tw:.0f}%' for k,v in longsec_rank.most_common(8)))
# host sections per rank
if sec:
    R=collections.defaultdict(collections.Counter); N=collections.Counter()
    for t,r,b,sp in sec:
        N[r]+=1
        for a,v in sp: R[r][a]+=v
    print('host sections, mean ms per logged iteration:')
    for r in sorted(R): print(f'   {r} n={N[r]}: '+', '.join(f'{a} {v/N[r]/1e3:.1f}' for a,v in R[r].most_common(7)))
ls_=[(tk(r),sum(1 for d in devs if not r[d]['empty']),r[max(devs,key=lambda d: r[d]['hb'])]) for r in rows if tk(r)>=0.6]
idle=[t for t,k,x in ls_ if k==1]; fw=[t for t,k,x in ls_ if k>=2 and x['fwd']+x['pre']+x['mid']>=0.6*t]; host=[t for t,k,x in ls_ if k>=2 and x['fwd']+x['pre']+x['mid']<0.6*t]
print(f'ticks of 0.6 s or more: one stage running (first batch after an empty pipeline) n={len(idle)} {100*sum(idle)/span:.1f}% of time; 2+ stages running and the last joiner computing n={len(fw)} {100*sum(fw)/span:.1f}%; 2+ stages running and the last joiner host-late (stall) n={len(host)} {100*sum(host)/span:.1f}% (sum {sum(host):.0f} s, median {1e3*st.median(host) if host else 0:.0f} ms)')
# detail of the long ticks: last joiner, where its time went, and every host section over 150 ms that ended in the tick
if sec and '--long' in sys.argv:
    print('ticks of 0.6 s or more:')
    for row in rows:
        x0=row[devs[0]]; Tk=x0['he']-x0['t0']
        if Tk<0.6: continue
        X=max(devs,key=lambda d: row[d]['hb']); x=row[X]
        i=bisect.bisect_left(st_t,x0['t0']-0.02); big=[]
        while i<len(sec) and sec[i][0]<=x0['he']+0.25:
            big+=[f'{sec[i][1]}.{a}={b//1000}' for a,b in sec[i][3] if b>=150000 and a not in ('result','recv_proxy_out','send')]
            i+=1
        t=x0['t0']; print(f'  {int(t//3600):02d}:{int(t%3600//60):02d}:{t%60:06.3f} tick {1e3*Tk:5.0f} ms, stages running {sum(1 for d in devs if not row[d]["empty"])}, last joiner {X} (fwd {1e3*x["fwd"]:.0f}, no program before {1e3*x["idle_pre"]:.0f}, after fwd {1e3*x["idle_mid"]:.0f}) | host sections >=150 ms: '+' '.join(big[:10]))
