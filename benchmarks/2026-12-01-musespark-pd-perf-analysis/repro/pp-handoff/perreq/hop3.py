"""hop3.py <log> <start> <end>: within-batch transfer cost. For a batch, stages where it waited behind the stage's own previous forward for >=80 ms after its
input was complete (transfer hidden) give the pure forward time; stages idle before it, launched early, show forward + transfer. Difference per hop."""
import re,io,contextlib,collections,sys
src=open('stagewait.py').read()
with contextlib.redirect_stdout(io.StringIO()): exec(src)
D=collections.defaultdict(list); 
for k in R:
    z=al[ORDER[0]][k][2]; hid=[]; vis=[]
    for i in range(1,8):
        L,c,_=al[ORDER[i]][k]; I=al[ORDER[i-1]][k][1]; P=prev[ORDER[i]][k]
        if P-I>=0.08 and L<P: hid.append(c-P)
        elif I-P>0.005 and L<I-0.005: vis.append((i,c-I))
    if hid and vis:
        b0=sum(hid)/len(hid)
        for i,x in vis: D[(z,i)].append((1e3*(x-b0),1e3*b0))
m=lambda v:sorted(v)[len(v)//2]
for z in sorted({z for z,_ in D}):
    if sum(len(D[(z,i)]) for i in range(1,8))<40: continue
    print('split',z,'forward %.0f ms |'%m([y for i in range(1,8) for _,y in D[(z,i)]]),'extra per hop 1..7, median ms (n):',' '.join('%.0f(%d)'%(m([x for x,_ in D[(z,i)]] or [0]),len(D[(z,i)])) for i in range(1,8)))
