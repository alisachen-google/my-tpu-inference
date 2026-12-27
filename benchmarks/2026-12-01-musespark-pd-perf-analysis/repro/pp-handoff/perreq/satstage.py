"""satstage.py <PP prefill log gz> <start> <end> [least queue=3] [batches in the ring=8]: the pipeline while requests wait for the prefill. Takes the batches launched on the first stage with at least that many requests queued (its 'Prefill batch' line) right after another such batch, and gives
per stage: device busy share, service, and the idle time before a forward by reason (input = the stage before was not done, host = this stage's own launch came late);
for the first stage: the launch interval, and how much of its idle time passed with the ring full (until the batch that many launches earlier left the last stage) and how much after that."""
import sys,re,io,contextlib,collections,gzip,bisect,os
LEAST=int(sys.argv[4]) if len(sys.argv)>4 else 3; D=int(sys.argv[5]) if len(sys.argv)>5 else 8; sys.argv=sys.argv[:4]; src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'stagewait.py')).read()
with contextlib.redirect_stdout(io.StringIO()): exec(src)
import statistics as st   # after exec: stagewait.py uses the name itself
T=[x[0] for x in BL]
def queue(t):
    i=bisect.bisect_right(T,t+1.0)-1; return BL[i][2] if i>=0 else 0          # the line of a launch is written in the second of the launch or the one before
d0,d7=ORDER[0],ORDER[7]; K=[k for a_,k in zip(R,R[1:]) if k==a_+1 and queue(al[d0][k][0])>=LEAST and queue(al[d0][a_][0])>=LEAST and al[d0][k][0]-al[d0][a_][0]<3]
span=sum(al[d0][k][0]-al[d0][k-1][0] for k in K); print(f'{len(K)} launches with {LEAST} or more queued, {span:.0f} s of {W:.0f}; launch interval mean {1e3*span/len(K):.0f} ms, median {1e3*st.median(al[d0][k][0]-al[d0][k-1][0] for k in K):.0f}')
print('| Stage | busy | service ms | idle for its input ms | idle for its own host ms |\n|---|---|---|---|---|')
for i,d in enumerate(ORDER):
    sv=inp=ho=0
    for k in K:
        L,c,z=al[d][k]; P=prev[d][k]; I=al[ORDER[i-1]][k][1] if i else 0; s=min(max(P,I,L),c); sv+=c-s; g=max(I,L)-P
        if g>0:
            if I>=L: inp+=g
            else: ho+=min(g,L-max(P,I)); inp+=max(0,I-P)
    n=len(K); print(f'| {i+1} | {sv/span:.0%} | {1e3*sv/n:.0f} | {1e3*inp/n:.0f} | {1e3*ho/n:.0f} |')
ring=after=free=0; back=[]; E=[al[d7][k][1] for k in sorted(al[d7])]; ks=sorted(al[d7]); pos={k:i for i,k in enumerate(ks)}
for k in K:
    L,P=al[d0][k][0],prev[d0][k]
    if k-D not in al[d7]: continue
    e=al[d7][k-D][1]; g=L-P
    if g<=0: continue
    w=max(0,min(e,L)-P); ring+=w; after+=g-w if w>0 else 0; free+=g if w<=0 else 0
    if w>0: back.append(1e3*(L-e))
n=len(K); print(f'first stage idle a launch: {1e3*(ring+after+free)/n:.0f} ms = {1e3*ring/n:.0f} ms with {D} batches in the ring + {1e3*after/n:.0f} ms from the return of the oldest to the launch + {1e3*free/n:.0f} ms with a free place in the ring; the ring held up {len(back)} of {n} launches, from its return to the launch median {st.median(back) if back else 0:.0f} ms')
tr=[al[d7][k][1]-al[d0][k][0] for k in K]; print(f'trip through the pipeline: mean {1e3*st.mean(tr):.0f} ms, median {1e3*st.median(tr):.0f}')
c=collections.Counter()
for k in K: L=al[d0][k][0]; c[sum(1 for j in range(k-16,k) if j in al[d7] and al[d0][j][0]<L<al[d7][j][1])]+=1
print('already in the ring at a launch:',', '.join(f'{n}: {v/len(K):.0%}' for n,v in sorted(c.items())))
