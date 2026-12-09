import sys, re, collections
exe, dtxt = sys.argv[1], sys.argv[2]
day=[0,None]
def tsec(s):
    h,m,r=s.split(":"); t=int(h)*3600+int(m)*60+float(r)
    if day[1] is not None and t < day[1]-43200: day[0]+=86400
    day[1]=t; return t+day[0]
starts=collections.deque(); prev=None; gaps=[]
for line in open(exe, errors="ignore"):
    p=line.split()
    if len(p)<2: continue
    try: t=tsec(p[0])
    except ValueError: continue
    if p[1]=="Start": starts.append(t)
    elif p[1]=="Complete" and starts:
        s=starts.popleft(); beg=max(s,prev) if prev is not None else s
        if prev is not None and beg-prev>=0.02: gaps.append((prev%86400,beg%86400))
        prev=t
day=[0,None]
rows=[]
for line in open(dtxt, errors="ignore"):
    m=re.match(r"\[\d+-\d+-\d+ (\d+:\d+:\d+) TP0\] SCHEDSTAGE (.*)", line)
    if not m: continue
    t=tsec(m[1]+".0"); kv=dict(x.split("=") for x in m[2].split()); w=int(kv["window_ms"])/1e3
    rows.append(((t-w)%86400,t%86400,{k:int(v) for k,v in kv.items()}))
import bisect
gs=sorted(gaps)
out=[]
for a,b,kv in rows:
    idle=sum(min(e,b)-max(s,a) for s,e in gs if e>a and s<b)
    out.append((idle,kv))
tend=max(b for a,b,kv in rows)-60
sel=[(idle,kv) for (idle,kv),(a,b,_) in zip(out,rows) if tend-3600<=b<=tend]
bins=[(0,0.1),(0.1,0.5),(0.5,1.5),(1.5,99)]
keys=["get_next_batch_to_run","process_batch_result","process_queue","run_batch","recv_requests","cpu_ms"]
print(len(sel),"windows in the timed hour; total long-gap idle", round(sum(x[0] for x in sel)),"s")
print(f"{'long-gap idle in window':24s} {'n':>4s} {'idle s':>7s} "+" ".join(f"{k[:14]:>14s}" for k in keys)+"   (ms per 10 s)")
for lo,hi in bins:
    g=[x for x in sel if lo<=x[0]<hi]
    if not g: continue
    print(f"{lo:4.1f} to {hi:4.1f} s            {len(g):4d} {sum(x[0] for x in g):7.1f} "+" ".join(f"{sum(x[1].get(k,0)*10000/x[1]['window_ms'] for x in g)/len(g):14.0f}" for k in keys))
