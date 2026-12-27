"""rowhold.py <name> [...]: how long a PP prefill holds each request's KV row on its first stage, from the "PP prefill row released" lines
(SGLANG_PP_PREFILL_ROW_TRACE=1): first launch -> result point -> release, over the timed phase. Run from ubench-muse.
Mean rows held = rate x hold (Little's law). A second pair of columns gives the pipeline's step time (gaps of the PP0 batch lines while busy)."""
import re,sys,gzip,statistics as st
def sec(s): return int(s[:2])*3600+int(s[3:5])*60+float(s[6:])
rx=re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) PP0 .*PP prefill row released rid=\S+ (\w+): launch->result ([\d.]+) ms, result->release ([\d.]+) ms, hold ([\d.]+) ms')
def q(v,p): v=sorted(v); return v[min(len(v)-1,int(len(v)*p))]
print('| run | rows | a second | launch to result: mean, p50, p90 s | result to release: mean, p50, p90 s | hold: mean, p50, p90 s | rows held at a time |\n|---|---|---|---|---|---|---|')
for n in sys.argv[1:]:
    t=open(f'stall/{n}.collect.txt').read(); a,b=re.search(r'timed (?:window|phase) ([\d:]+) to ([\d:]+)',t).groups(); A,B=sec(a),sec(b)
    R=[]
    for l in gzip.open(f'stall/{n}.prefill.gz','rt',errors='ignore'):
        if 'row released' not in l: continue
        m=rx.match(l)
        if m and A<=sec(m[1])<=B: R.append((float(m[3])/1e3,float(m[4])/1e3,float(m[5])/1e3))
    f=lambda i:'%.2f, %.2f, %.2f'%(st.mean(r[i] for r in R),q([r[i] for r in R],.5),q([r[i] for r in R],.9))
    rate=len(R)/(B-A); print(f'| {n} | {len(R)} | {rate:.2f} | {f(0)} | {f(1)} | {f(2)} | {rate*st.mean(r[2] for r in R):.1f} |')
