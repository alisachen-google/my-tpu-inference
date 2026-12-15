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
dev=[]; spans=collections.defaultdict(list); B=[]
for l in gzip.open(f,'rt',errors='ignore'):
    if l[:1]=='I':
        m=rx.match(l)
        if m: dev.append((tod(*m.groups()[:3]),1 if m.group(4)=='Start' else -1))
        continue
    if 'TP0 EP0' not in l: continue
    m=re.search(r'Sched span (\w+) ([\d.]+) ([\d.]+)',l)
    if m:
        s=float(m.group(2))%86400; spans[m.group(1)].append((s,s+float(m.group(3))/1000)); continue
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
tot=collections.defaultdict(lambda:collections.defaultdict(float)); cnt=collections.Counter(); secs=collections.Counter()
for a,b in idle:
    j=bisect.bisect_left(bt,b-1); q=B[j][1] if j<len(B) else 0
    g='queue 3 or more' if q>=3 else ('queue 1-2' if q>=1 else 'queue 0')
    label(a,b,tot[g]); cnt[g]+=1; secs[g]+=b-a
span=T1-T0
print(f'window {span:.0f} s; device idle gaps of {MIN*1000:.0f} ms or more: {len(idle)}, {sum(b-a for a,b in idle):.0f} s ({100*sum(b-a for a,b in idle)/span:.1f}% of the window)')
for g in ('queue 3 or more','queue 1-2','queue 0'):
    if not cnt[g]: continue
    print(f'{g}: {cnt[g]} gaps, {secs[g]:.0f} s')
    for k,v in sorted(tot[g].items(),key=lambda x:-x[1]):
        if v/secs[g]>=0.01: print(f'    {k:42s} {v:7.1f} s  {100*v/secs[g]:5.1f}%')
print('span totals, s:',{k:round(sum(e-s for s,e in v if T0<=s<=T1)) for k,v in spans.items()})
