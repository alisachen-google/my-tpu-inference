"""lockfill.py <name> [<name> ...]: how full the PP prefill's launches are by locked share of the KV pool, against each launch's own token limit.
For trees with PPFORM lines (measurement tree bcf7cc9c00); first stage, timed window, 5 or more requests queued.
"PPFORM launch" gives new= (tokens), lim= (the chunk limit the scheduler set for this launch), bs= (sequences), dt_ms= (since the last launch); the
"Prefill batch" line right after it gives the locked share. A launch below its limit with requests queued means nothing more could be admitted.
Also prints what the time would be if every launch of a bucket were as full as below 60% locked at the same interval."""
import re,sys,gzip,collections
sec=lambda s:int(s[:2])*3600+int(s[3:5])*60+float(s[6:])
L=[(0,.6,'under 60%'),(.6,.8,'60% to 80%'),(.8,.9,'80% to 90%'),(.9,1.01,'over 90%')]
T=collections.defaultdict(lambda:[0,0.,0,0,0,0,0]); wall=0.; quiet=[0.,0]
for n in sys.argv[1:]:
    a,b=re.search(r'timed (?:window|phase) ([\d:]+) to ([\d:]+)',open(f'stall/{n}.collect.txt').read()).groups(); A,B=sec(a),sec(b); wall+=B-A; p=None
    for l in gzip.open(f'stall/{n}.prefill.gz','rt',errors='ignore'):
        if ' PP0 ' not in l[:32]: continue
        if 'PPFORM launch' in l[:70]: p=dict(re.findall(r'(\w+)=(\S+)',l)); p['t']=sec(l[12:20]); continue
        if p is None or 'Prefill batch' not in l: continue
        m=re.search(r'full token usage: ([\d.]+)',l); q,p=p,None
        if not m or not A<=q['t']<=B: continue
        dt=min(float(q['dt_ms'])/1e3,10.); nw=int(q['new'])
        if int(q['q'])<5: quiet[0]+=dt; quiet[1]+=nw; continue
        u=float(m[1]); j=next(i for i,k in enumerate(L) if k[0]<=u<k[1]); t=T[j]; lim=int(q['lim'])
        t[0]+=1; t[1]+=dt; t[2]+=nw; t[3]+=lim; t[4]+=nw<.75*lim; t[5]+=lim>=8192; t[6]+=int(q['bs'])
print('| pool locked | time | launches | tokens a launch | its limit | filled | launches under 75% full | sequences | interval | new tokens/s |\n|'+'---|'*10)
for j,k in enumerate(L):
    t=T[j]
    if t[0]: print(f'| {k[2]} | {t[1]:.0f} s | {t[0]} | {t[2]/t[0]:,.0f} | {t[3]/t[0]:,.0f} | {t[2]/t[3]:.0%} | {t[4]/t[0]:.0%} | {t[6]/t[0]:.1f} | {1e3*t[1]/t[0]:.0f} ms | {t[2]/t[1]/1e3:.1f}K |')
print(f'fewer than 5 queued: {quiet[0]:.0f} s, {quiet[1]/max(quiet[0],1)/1e3:.1f}K new tokens/s; wall {wall:.0f} s')
b=T[0]; fill=b[2]/b[3]; rate=b[2]/b[1]
lost=sum((t[3]*fill-t[2])/rate for j,t in T.items() if j)
slow=sum(t[1]-t[0]*b[1]/b[0] for j,t in T.items() if j)
print(f'tokens missing from launches fuller than that: {sum(t[3]*fill-t[2] for j,t in T.items() if j)/1e6:.2f}M = {lost:.0f} s at the under-60% rate ({lost/wall:.1%} of wall); longer intervals: {slow:.0f} s ({slow/wall:.1%} of wall)')
tt=sum(t[2] for t in T.values()); ts=sum(t[1] for t in T.values()); print(f'all time with 5 or more queued: {ts:.0f} s ({ts/wall:.0%} of wall) at {tt/ts/1e3:.1f}K; the same tokens at the under-60% rate take {tt/rate:.0f} s')
