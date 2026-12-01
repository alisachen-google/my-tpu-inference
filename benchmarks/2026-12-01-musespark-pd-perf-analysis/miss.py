import re,sys,datetime
rx=re.compile(r"\[(\d+-\d+-\d+ \d+:\d+:\d+) \w+\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), #hbm-hit-token: (\d+), #host-hit-token: (\d+)")
t0=sys.argv[2] if len(sys.argv)>2 else None; t1=sys.argv[3] if len(sys.argv)>3 else None
rows=[]
for l in open(sys.argv[1],errors='ignore'):
    m=rx.search(l)
    if not m: continue
    ts=m[1][11:]
    if t0 and not (t0<=ts<=t1): continue
    rows.append((ts,int(m[2]),int(m[3]),int(m[4]),int(m[5]),int(m[6])))
N=sum(r[2] for r in rows); C=sum(r[3] for r in rows); H=sum(r[4] for r in rows); O=sum(r[5] for r in rows)
print(f"batches {len(rows)} new {N} cached {C} hit {C/(N+C):.4f} hbm {H} host {O} host share {O/max(C,1):.2f}")
hitl=[r for r in rows if r[3]>0]; cold=[r for r in rows if r[3]==0]
print(f"batches with a prefix hit: {len(hitl)}, new tokens in them {sum(r[2] for r in hitl)} ({sum(r[2] for r in hitl)/N:.1%}), mean new {sum(r[2] for r in hitl)/max(len(hitl),1):.0f}, mean cached {sum(r[3] for r in hitl)/max(len(hitl),1):.0f}")
print(f"batches with no cached token: {len(cold)}, new tokens {sum(r[2] for r in cold)} ({sum(r[2] for r in cold)/N:.1%})")
# streaks of cold batches
st=[];cur=0
for r in rows:
    if r[3]==0: cur+=r[2]
    else:
        if cur: st.append(cur)
        cur=0
if cur: st.append(cur)
st.sort()
if st:
    big=[s for s in st if s>=32768]
    print(f"cold streaks {len(st)}: median {st[len(st)//2]}, p90 {st[int(len(st)*.9)]}, max {st[-1]}; streaks >=32k tokens: {len(big)} holding {sum(big)} tokens ({sum(big)/N:.1%} of new)")
import collections
h=collections.Counter(min(r[2]//512*512,4096) for r in hitl)
print("new tokens in hit batches (bucket: count):", sorted(h.items()))
