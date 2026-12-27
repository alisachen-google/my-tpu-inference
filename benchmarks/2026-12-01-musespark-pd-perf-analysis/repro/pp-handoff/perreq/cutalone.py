"""cutalone.py <run> [<run> ...]: launches of the PP8 prefill under load (300 to 900 s, 5 or more queued) that carry 1,024 tokens of a long prompt and nothing else.
The chunk sharer cuts the continuing chunk to make room for waiting requests; when the KV pool then refuses the first of them, the pass ends and the cut stays.
A launch counts when its 'Prefill batch' line has one sequence, 1,024 tokens and no cached token (a continuing chunk logs none; a first chunk logs its prefix)."""
import gzip,re,statistics as st,sys
from launchgap import S
B=re.compile(r'\[\S+ (\d\d:\d\d:\d\d) PP0 PID\d+\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), .*?full token usage: ([\d.]+), .*?#queue-req: (\d+), #pending-token: (\d+), .*?input throughput \(token/s\): ([\d.]+)')
base='/mnt/disks/scratch/alisachen/ubench-muse/stall/'; R=[]; first=0; streak=[]
for run in sys.argv[1:]:
    A=S(re.search(r'timed (?:phase|window) (\S+) to',open(base+run+'.collect.txt').read())[1]); k=0
    for l in gzip.open(base+run+'.prefill.gz','rt',errors='ignore'):
        for m in B.finditer(l):
            t=S(m[1])-A; seq,tok,cached,pool,q,pend,thr=int(m[2]),int(m[3]),int(m[4]),float(m[5]),int(m[6]),int(m[7]),float(m[8])
            if not 300<=t<=900 or q<5: continue
            a=seq==1 and tok==1024 and cached==0; first+=seq==1 and tok==1024 and cached>0
            R.append((t,seq,tok,pool,q,pend,1e3*tok/thr if thr else 0,a))
            if a: k+=1
            elif k: streak.append(k); k=0
    if k: streak.append(k)
if not R or not sum(r[6] for r in R):
    sys.exit("No timed launches with at least five queued requests")
n=len(sys.argv)-1; al=[r for r in R if r[7]]; T=sum(r[6] for r in R); tk=sum(r[2] for r in R)
print(f"{n} runs, {len(R)} launches under load, {T/1e3/n:.0f} s and {tk/n/1e6:.2f}M new tokens a run (new tokens/s {tk/T*1e3:,.0f})")
print(f"alone with 1,024 tokens of a continuing prompt: {len(al)} = {len(al)/len(R):.1%} of the launches, {sum(r[6] for r in al)/T:.1%} of the time, {sum(r[2] for r in al)/tk:.1%} of the new tokens; first chunks of 1,024: {first}")
if al and len(al)<len(R):
    print(f"  gap median {st.median(r[6] for r in al):.0f} ms (all other launches {st.median(r[6] for r in R if not r[7]):.0f} ms); in a row: median {st.median(streak):.0f}, longest {max(streak)}; pending tokens median {st.median(r[5] for r in al):,.0f} (8 full steps = 65,536)")
print("\n| pool in use | launches | share of the time | alone at 1,024: share of launches | of the time | tokens a launch | tokens a launch without them | new tokens/s |\n|---|---|---|---|---|---|---|---|")
for a,b in ((0,.6),(.6,.8),(.8,.9),(.9,.96),(.96,1.01)):
    w=[r for r in R if a<=r[3]<b]; x=[r for r in w if r[7]]; o=[r for r in w if not r[7]]; tw=sum(r[6] for r in w)
    if not w or not tw: continue
    other = f"{st.mean(r[2] for r in o):,.0f}" if o else "n/a"
    print(f"| {a:.0%} to {min(b,1):.0%} | {len(w)} | {tw/T:.0%} | {len(x)/len(w):.0%} | {sum(r[6] for r in x)/tw:.0%} | {st.mean(r[2] for r in w):,.0f} | {other} | {sum(r[2] for r in w)/tw*1e3:,.0f} |")
for full in (4096,8192): print(f"if each of them had carried {full:,} tokens in the same time: +{len(al)*(full-1024)/tk:.1%} new tokens under load")
