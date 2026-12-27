"""loadtime.py <run> [<run> ...]: where the PP8 prefill's time goes while requests are queued (stage 0 log, 300 to 900 s of the timed phase, launches with 5+ queued).
Every launch owns the gap to the launch before it. Gaps are grouped by length and by how full the KV pool was; 'needed' is 8,192 tokens every 246 ms (the median step)."""
import sys,statistics as st
import launchgap as lg
A=[]
for r in sys.argv[1:]: A+=[x for x in lg.rows(r) if 300<=x['t']<900 and x['gap']]
H=[x for x in A if x['q']>=5]; T=sum(x['gap'] for x in H); n=len(sys.argv)-1
print(f"{n} runs: loaded time {T/1e3/n:.0f} s of 600 a run, launches {len(H)/n:.0f}, new tokens/s while loaded {sum(x['tok'] for x in H)/T*1e3:,.0f}\n\n| gap to the launch before | launches | share of the loaded time | tokens a launch | pool in use, median |\n|---|---|---|---|---|")
for a,b in ((0,150),(150,300),(300,500),(500,1000),(1000,2000),(2000,1e9)):
    w=[x for x in H if a<=x['gap']<b]
    if w: print(f"| {a} to {b if b<1e9 else '...'} ms | {len(w)/len(H):.0%} | {sum(x['gap'] for x in w)/T:.0%} | {st.mean(x['tok'] for x in w):,.0f} | {st.median(x['pool'] for x in w):.2f} |")
print('\n| pool in use at the launch | share of the loaded time | step, median / mean | tokens a launch | new tokens/s | steps over 500 ms, share of the time |\n|---|---|---|---|---|---|')
for a,b in ((0,.6),(.6,.8),(.8,.9),(.9,.96),(.96,1.01)):
    w=[x for x in H if a<=x['pool']<b]; t=sum(x['gap'] for x in w)
    if w: print(f"| {a:.0%} to {min(b,1):.0%} | {t/T:.0%} | {st.median(x['gap'] for x in w):.0f} / {st.mean(x['gap'] for x in w):.0f} ms | {st.mean(x['tok'] for x in w):,.0f} | {sum(x['tok'] for x in w)/t*1e3:,.0f} | {sum(x['gap'] for x in w if x['gap']>=500)/t:.0%} |")
free=[x for x in H if x['pool']<.6]; r=sum(x['tok'] for x in free)/sum(x['gap'] for x in free)*1e3
print(f"\nat the rate it reaches with less than 60% of the pool in use ({r:,.0f} new tokens/s) the same tokens need {sum(x['tok'] for x in H)/r*1e3/T:.0%} of the loaded time")
