"""dec_gaps.py <decode exe one-device file> [WIN]: where the decode device's idle time sits in the step cycle.
Programs are paired FIFO (Start has no name, Complete has); a program ran from max(its Start, previous Complete)
to its Complete. Idle gaps are keyed by (program before, program after), names reduced to their family."""
import sys, collections, re
WIN = int(sys.argv[2]) if len(sys.argv) > 2 else 3600
day=[0,None]
def tsec(s):
    h,m,r=s.split(":"); t=int(h)*3600+int(m)*60+float(r)
    if day[1] is not None and t < day[1]-43200: day[0]+=86400
    day[1]=t; return t+day[0]
fam=lambda n: re.sub(r"_L\d+_split\d+", "", n)
starts=collections.deque(); prev=None; ev=[]
for line in open(sys.argv[1], errors="ignore"):
    p=line.split()
    if len(p)<2: continue
    try: t=tsec(p[0])
    except ValueError: continue
    if p[1]=="Start": starts.append(t)
    elif p[1]=="Complete" and starts:
        s=starts.popleft(); beg=max(s,prev) if prev is not None else s
        ev.append((beg,t,fam(p[2]) if len(p)>2 else "?", s)); prev=t
t1=ev[-1][1]-60; t0=t1-WIN
ev=[e for e in ev if t0<=e[1]<=t1]
busy=collections.Counter(); cnt=collections.Counter()
for b,e,n,s in ev: busy[n]+=e-b; cnt[n]+=1
tot=sum(busy.values())
print(f"window {WIN} s: device busy {tot:.0f} s = {100*tot/WIN:.1f}%")
for n,v in busy.most_common(8): print(f"  {n:28s} n={cnt[n]:7d} total {v:7.1f} s  mean {1e3*v/cnt[n]:7.3f} ms  share of window {100*v/WIN:5.1f}%")
gap=collections.Counter(); gn=collections.Counter(); big=collections.Counter(); bign=collections.Counter()
for a,b in zip(ev,ev[1:]):
    g=b[0]-a[1]
    if g<=0: continue
    k=(a[2],b[2])
    if g>=0.02: big[k]+=g; bign[k]+=1
    else: gap[k]+=g; gn[k]+=1
print(f"idle in gaps under 20 ms: {sum(gap.values()):.0f} s ({100*sum(gap.values())/WIN:.1f}%); in gaps of 20 ms or more: {sum(big.values()):.0f} s ({100*sum(big.values())/WIN:.1f}%)")
print("short gaps by (before -> after):")
for k,v in gap.most_common(8): print(f"  {k[0]:24s} -> {k[1]:24s} n={gn[k]:7d} total {v:6.1f} s mean {1e3*v/gn[k]:6.2f} ms")
print("long gaps by (before -> after):")
for k,v in big.most_common(6): print(f"  {k[0]:24s} -> {k[1]:24s} n={bign[k]:7d} total {v:6.1f} s mean {1e3*v/bign[k]:6.1f} ms")
# queueing: how long a program waited between its Start (enqueue) and when the device was free
q=collections.Counter(); qn=collections.Counter()
for b,e,n,s in ev: q[n]+=b-s; qn[n]+=1
print("time a program sat enqueued behind the previous one (Start to begin), by family:")
for n,v in q.most_common(5): print(f"  {n:28s} total {v:7.1f} s mean {1e3*v/qn[n]:7.3f} ms")
