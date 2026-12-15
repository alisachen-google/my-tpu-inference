"""spanov.py <file.gz> [min_gap_ms]: lay the prefill scheduler's span lines ("Sched span <name> <epoch start> <ms>",
rank TP0 EP0) over the device's program log of chip 0x0x0_TC0, and say what the scheduler was doing while the
device was idle. Device idle = in-flight program count 0 (Start +1, Complete -1). Each idle moment goes to the
innermost span covering it; "none" = no span of 30 ms or more (short steps, polling)."""
import sys,re,gzip,collections,bisect,calendar,time
f=sys.argv[1]; MIN=float(sys.argv[2])/1000 if len(sys.argv)>2 else 0.1
ORDER=['ack_wait','sync_wait','backup_sync','backup_async','evict_host','evict_pool_shortfalls','evict_for_alloc','evict','load_back','init_load_back',
 'backup_for_write_back','loading_check','check_events','process_hicache_events','is_disagg_prefill_batch_result_ready','get_next_disagg_prefill_batch_to_run',
 'run_batch','process_batch_result','ingest_requests','process_disagg_prefill_transfer_queue']
def tod(h,m,s): return int(h)*3600+int(m)*60+float(s)
rx=re.compile(r'I\d{4} (\d\d):(\d\d):(\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \(0x0x0_TC0\)Executables(Start|Complete)')
dev=[]; spans=collections.defaultdict(list); B=[]; ST=[]
for l in gzip.open(f,'rt',errors='ignore'):
    if l[:1]=='I':
        m=rx.match(l)
        if m: dev.append((tod(*m.groups()[:3]),1 if m.group(4)=='Start' else -1))
        continue
    if 'TP0 EP0' not in l: continue
    m=re.search(r'Sched span (\w+) ([\d.]+) ([\d.]+)',l)
    if m:
        s=float(m.group(2))%86400; spans[m.group(1)].append((s,s+float(m.group(3))/1000)); continue
    m=re.search(r'Sched state ([\d.]+) work=(\d) empty=(\d)',l)
    if m: ST.append((float(m.group(1))%86400,int(m.group(2)),int(m.group(3)))); continue
    m=re.match(r'\[\d{4}-\d\d-\d\d (\d\d):(\d\d):(\d\d) .*Prefill batch.*#queue-req: (\d+)',l)
    if m: B.append((tod(*m.groups()[:3]),int(m.group(4))))
allsp=[s for v in spans.values() for s in v]
T0=min(s for s,e in allsp)+60; T1=max(e for s,e in allsp)-30
if len(sys.argv)>3: T0=max(T0,T1-float(sys.argv[3]))
dev.sort(); n=0; idle=[]; t_idle=None
for t,d in dev:
    n+=d
    if n<=0:
        n=0; t_idle=t
    elif t_idle is not None:
        if t-t_idle>=MIN and T0<=t_idle and t<=T1: idle.append((t_idle,t))
        t_idle=None
for v in spans.values(): v.sort()
starts={k:[s for s,e in v] for k,v in spans.items()}
def covering(k,t):
    v=spans.get(k)
    if not v: return None
    i=bisect.bisect_right(starts[k],t)-1
    return v[i] if i>=0 and v[i][1]>t else None
bt=[b[0] for b in B]
def label(a,b,acc):
    t=a
    while t<b-1e-6:
        for k in ORDER:
            c=covering(k,t)
            if c: nxt=min(b,c[1]); acc[k]+=nxt-t; t=nxt; break
        else:
            nxt=b
            for k in ORDER:
                i=bisect.bisect_right(starts.get(k,[]),t)
                if k in starts and i<len(starts[k]): nxt=min(nxt,starts[k][i])
            acc['none']+=max(nxt,t+1e-4)-t; t=max(nxt,t+1e-4)
ST.sort(); stt=[x[0] for x in ST]
def state_at(t):
    i=bisect.bisect_right(stt,t)-1
    return (ST[i][1],ST[i][2]) if i>=0 else (0,0)
GN=('work waiting','no request ready')
tot={g:collections.defaultdict(float) for g in GN}; secs=collections.Counter()
for a,b in idle:
    cuts=[a]+[t for t in stt[bisect.bisect_right(stt,a):bisect.bisect_left(stt,b)]]+[b]
    for x,y in zip(cuts,cuts[1:]):
        if y<=x: continue
        w,e=state_at(x); g=GN[0] if w else GN[1]; secs[g]+=y-x
        acc=collections.defaultdict(float); label(x,y,acc)
        for k,v in acc.items():
            if k=='none' and w: k='no step of 30 ms or more; last batch formation returned nothing' if e else 'no step of 30 ms or more'
            tot[g][k]+=v
span=T1-T0; ti=sum(b-a for a,b in idle)
allidle=0.0; n=0; t_idle=None
for t,d in dev:
    n+=d
    if n<=0: n=0; t_idle=t
    elif t_idle is not None:
        allidle+=max(0,min(t,T1)-max(t_idle,T0)); t_idle=None
print(f'window {span:.0f} s; device idle in total {allidle:.0f} s ({100*allidle/span:.1f}%); in gaps of {MIN*1000:.0f} ms or more: {len(idle)} gaps, {ti:.0f} s ({100*ti/span:.1f}%)')
for g in GN:
    print(f'{g}: {secs[g]:.0f} s = {100*secs[g]/ti:.1f}% of that idle, {100*secs[g]/span:.1f}% of the window')
    for k,v in sorted(tot[g].items(),key=lambda x:-x[1]):
        if v/max(ti,1e-9)>=0.005: print(f'    {k:70s} {v:7.1f} s  {100*v/ti:5.1f}% of idle')
print('span totals, s:',{k:round(sum(e-s for s,e in v if T0<=s<=T1)) for k,v in spans.items()})
