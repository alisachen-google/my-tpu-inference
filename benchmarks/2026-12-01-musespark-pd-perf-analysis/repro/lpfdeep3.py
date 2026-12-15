import sys,re,gzip,calendar,collections
S=sys.argv[1]; J=sys.argv[2]
def ts(l):
    m=re.match(r'\[(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)',l); return calendar.timegm(tuple(int(x) for x in m.groups())) if m else None
D=[]
for l in gzip.open(f'{S}/db.{J}.txt.gz','rt',errors='ignore'):
    t=ts(l)
    if t is None: continue
    g=lambda k:float(re.search(re.escape(k)+r': ([\d.]+)',l).group(1))
    D.append((t,int(g('#running-req')),int(g('#prealloc-req'))))
t1=D[-1][0]-30;t0=t1-3540; starved=set()
for i in range(len(D)-1):
    d=D[i]
    if t0<=d[0]<=t1 and d[1]<16 and d[2]>0:
        for s in range(d[0],min(D[i+1][0],d[0]+5)): starved.add(s)
PB=collections.Counter(); PT=collections.Counter()
for l in gzip.open(f'{S}/pf.{J}.txt.gz','rt',errors='ignore'):
    if 'Prefill batch' not in l: continue
    t=ts(l); g=lambda k:float(re.search(re.escape(k)+r': ([\d.]+)',l).group(1))
    PT[t]+=g('#new-token')+g('#cached-token')
rows=[]
for l in gzip.open(f'{S}/cw.{J}.txt.gz','rt',errors='ignore'):
    t=ts(l)
    if t is None or 'over 60s' not in l or not(t0+60<=t<=t1): continue
    sv=sum(1 for s in range(t-60,t) if s in starved); tok=sum(PT[s] for s in range(t-60,t))/60
    w={k:int(ms)/1000 for k,c,ms in re.findall(r'(\w+) (\d+) / (\d+) ms',l)}
    st={k:int(v)/1000 for k,v in re.findall(r'(\w+) (\d+)',re.search(r'stages ms: (.*?);',l).group(1))}
    rows.append((sv,tok,w,st))
def show(name,R):
    n=len(R); m=lambda f:sum(f(r) for r in R)/n
    print(f'{name}: {n} min, starved {m(lambda r:r[0]):.0f} s/min, prompt {m(lambda r:r[1])/1000:.0f}K tok/s | stages: next_batch {m(lambda r:r[3].get("get_next_batch_to_run",0)):.1f} result {m(lambda r:r[3].get("process_batch_result",0)):.1f} queue {m(lambda r:r[3].get("process_queue",0)):.1f} other {m(lambda r:r[3].get("other",0)):.1f} run {m(lambda r:r[3].get("run_batch",0)):.1f} idle {m(lambda r:r[3].get("idle",0)):.1f} | waits: evict {m(lambda r:r[2].get("evict_for_alloc",0)):.1f} ack {m(lambda r:r[2].get("ack_wait",0)):.1f} load_back {m(lambda r:r[2].get("load_back",0)):.1f} wb_backup {m(lambda r:r[2].get("backup_for_write_back",0)):.1f}')
rows.sort(key=lambda r:-r[0])
show('most starved minutes',rows[:10]); show('no starvation',[r for r in rows if r[0]==0]); show('all',rows)
