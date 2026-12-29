"""lockrate.py <name> [<name> ...]: new tokens/s of the first prefill rank against the share of its full KV pool that is locked, over the timed phase.
Reads stall/<name>.prefill.gz ("Prefill batch" lines: #new-token, full token usage = pages in use that cannot be evicted, #queue-req) and the window in
stall/<name>.collect.txt. Each interval between two lines counts with the values of the line that opens it, at most 5 s. Only intervals with 5 or more
requests queued are binned, so a low rate is not a lack of work. Tokens of an interval = tokens of the line that opens it. Correlation, not proof."""
import re,sys,gzip,collections
sec=lambda s:int(s[:2])*3600+int(s[3:5])*60+float(s[6:])
rx=re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) (PP0|TP0 EP0|TP0|)\s?.*?Prefill batch.*?#new-token: (\d+), #cached-token: (\d+), #hbm-hit-token: (\d+), #host-hit-token: (\d+), full token usage: ([\d.]+).*?#queue-req: (\d+)')
bins=[(0,.4),(.4,.6),(.6,.7),(.7,.8),(.8,.9),(.9,1.01)]
tot=collections.defaultdict(lambda:[0.,0,0,0]); per={}
for n in sys.argv[1:]:
    a,b=re.search(r'timed (?:window|phase) ([\d:]+) to ([\d:]+)',open(f'stall/{n}.collect.txt').read()).groups(); A,B=sec(a),sec(b); X=[]
    for l in gzip.open(f'stall/{n}.prefill.gz','rt',errors='ignore'):
        if 'Prefill batch' not in l or not (' PP0 ' in l[:32] or ' TP0 EP0 ' in l[:36]): continue
        m=rx.match(l)
        if m and A<=sec(m[1])<=B: X.append((sec(m[1]),int(m[3]),int(m[6]),float(m[7]),int(m[8])))
    if len(X) < 2 or B <= A:
        raise ValueError(f'{n} lacks a valid timed window or two matching prefill samples')
    wall=B-A; q=0.; d=collections.defaultdict(lambda:[0.,0])
    for x,y in zip(X,X[1:]):
        dt=min(y[0]-x[0],5.)
        if x[4]<5: continue
        for i,(lo,hi) in enumerate(bins):
            if lo<=x[3]<hi: t=tot[i]; t[0]+=dt; t[1]+=x[1]; t[2]+=1; t[3]+=x[2]; d[i][0]+=dt; d[i][1]+=x[1]
        q+=dt
    per[n]=(wall,q,d)
N=len(per); W=sum(v[0] for v in per.values()); Q=sum(t[0] for t in tot.values()); T=sum(t[1] for t in tot.values())
if Q < 0 or W <= 0:
    raise ValueError('Check sample order and timed windows')
if Q == 0:
    print(f'{N} runs, {W:.0f} s of timed phase, 0 s with 5 or more queued at log resolution. Mean and bins unavailable.')
    sys.exit(0)
print(f'{N} runs, {W:.0f} s of timed phase, {Q:.0f} s ({Q/W:.0%}) with 5 or more queued; mean {T/Q/1e3:.1f}K new tokens/s in them')
print('| locked share of the pool | share of the queued time | new tokens/s | launches/s | new tokens a launch | loaded from host a second |\n|---|---|---|---|---|---|')
for i,(lo,hi) in enumerate(bins):
    t=tot[i]
    if t[0]>5: print(f'| {lo:.0%} to {min(hi,1):.0%} | {t[0]/Q:.0%} | {t[1]/t[0]/1e3:.1f}K | {t[2]/t[0]:.2f} | {t[1]/max(t[2],1):,.0f} | {t[3]/t[0]/1e3:.0f}K |')
