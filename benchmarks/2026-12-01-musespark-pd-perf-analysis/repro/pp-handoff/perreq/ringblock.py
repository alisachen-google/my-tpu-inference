"""ringblock.py <PP prefill log gz> <start> <end>: with little or no queue, does the first stage's launch wait for an older batch's result although its device is idle?
An iteration without a batch still takes a slot of the ring. With batches in flight and nothing to launch the loop runs through the free slots in milliseconds and then blocks in the receive of
the oldest result; a request that comes in meanwhile is launched only after that result. Sign of it: launches after an idle gap come right after a completion on the last stage.
Counts launches after an idle gap over 20 ms by what was queued at the launch before."""
import sys,re,io,contextlib,collections,gzip,bisect,os
d=os.path.dirname(os.path.abspath(__file__)); src=open(os.path.join(d,'stagewait.py')).read()
with contextlib.redirect_stdout(io.StringIO()): exec(src)
import statistics as st
T=[x[0] for x in BL]; q=lambda t:(lambda i:BL[i][2] if i>=0 else 0)(bisect.bisect_right(T,t+1.0)-1)
d0,d7=ORDER[0],ORDER[7]; C=sorted(al[d7][k][1] for k in al[d7]); W0=max(al[d0][k][0] for k in R)-min(al[d0][k][0] for k in R)
groups=collections.defaultdict(list)
for k in R:
    if k-1 not in al[d0]: continue
    L=al[d0][k][0]; P=prev[d0][k]; g=L-P
    if g<=.02: continue
    i=bisect.bisect_right(C,L)-1
    if i<0: continue
    nf=sum(1 for j in range(k-16,k) if j in al[d7] and al[d0][j][0]<L<al[d7][j][1])       # still in the pipeline at the launch
    c=C[i]; old=al[d7][k-8][1] if k-8 in al[d7] else None
    qq=q(al[d0][k-1][0]); groups['none' if qq==0 else '1-2' if qq<3 else '3+'].append((L-c,g,nf,L-max(P,c) if c>P else None))
print('seconds of the phase %.0f, launches %d'%(W0,len(R)))
print('| queued at the launch before | launches after an idle gap | their idle time, s | 5-20 ms after a completion on the last stage | same if at random | idle time of those, s | batches in flight then: 1-2, 3-5, 6-7 | idle time by the same |')
print('|---|---|---|---|---|---|---|---|')
for name in ('none','1-2','3+'):
    x=groups[name]
    if not x: continue
    hit=[y for y in x if .005<=y[0]<=.02]
    # at random: share of the time that lies 5-20 ms after a completion, within the gaps themselves
    cov=0.0; tot=0.0
    for k in R:
        if k-1 not in al[d0]: continue
        L=al[d0][k][0]; P=prev[d0][k]
        if L-P<=.02: continue
        qq=q(al[d0][k-1][0]); nm='none' if qq==0 else '1-2' if qq<3 else '3+'
        if nm!=name: continue
        tot+=L-P; a=bisect.bisect_left(C,P-.02); 
        while a<len(C) and C[a]+.005<L: cov+=max(0,min(L,C[a]+.02)-max(P,C[a]+.005)); a+=1
    f=lambda y:'1-2' if y[2]<=2 else '3-5' if y[2]<=5 else '6-7'
    cn=collections.Counter(map(f,hit)); ci=collections.Counter()
    for y in hit: ci[f(y)]+=y[1]
    print(f"| {name} | {len(x)} | {sum(y[1] for y in x):.0f} | {len(hit)/len(x):.0%} | {cov/tot:.0%} | {sum(y[1] for y in hit):.0f} | {cn['1-2']}, {cn['3-5']}, {cn['6-7']} | {ci['1-2']:.0f}, {ci['3-5']:.0f}, {ci['6-7']:.0f} s |")
