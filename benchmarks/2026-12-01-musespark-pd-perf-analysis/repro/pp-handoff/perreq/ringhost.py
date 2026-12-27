"""ringhost.py <PP prefill log gz> <start> <end> <async depth> [least queue=3]: which event the first stage's launches follow while requests queue.
In iteration n the last stage sends the result of launch n-A (A = pp_async_batch_depth) after it has launched n; the first stage receives the result of launch n-(8+A-1) before it launches n.
So launch n of stage 1 needs, on the last stage, the launch of n-7 (host) and the completion of n-(7+A) (device). Whatever A is, the first of the two keeps eight launches in the ring.
Prints how long after each of the two events the first stage launches and how often it follows it directly."""
import sys,re,io,contextlib,collections,gzip,bisect,os
A_=int(sys.argv[4]); LEAST=int(sys.argv[5]) if len(sys.argv)>5 else 3; sys.argv=sys.argv[:4]; src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'stagewait.py')).read()
with contextlib.redirect_stdout(io.StringIO()): exec(src)
import statistics as st
T=[x[0] for x in BL]; q=lambda t:(lambda i:BL[i] if i>=0 else (0,0,0))(bisect.bisect_right(T,t+1.0)-1)
d0,d7=ORDER[0],ORDER[7]; pc=lambda v,p:1e3*sorted(v)[int(p*(len(v)-1))]
K=[k for k in R if k-1 in al[d0] and k-7-A_ in al[d7] and k-7 in al[d7] and q(al[d0][k][0])[2]>=LEAST and al[d0][k][0]-al[d0][k-1][0]<3]
f1=[]; f2=[]; f3=[]; rows=[]
for k in K:
    L=al[d0][k][0]; l7=al[d7][k-7][0]; c7=al[d7][k-7-A_][1]; pl=al[d0][k-1][0]
    rows.append((k,L,l7,c7,pl))
def show(name,g):
    print(f'{name}: quantiles 5 10 25 50 75 90 ms',' '.join('%.0f'%pc(g,p) for p in (.05,.1,.25,.5,.75,.9)),f'| before it {sum(x<-.002 for x in g)/len(g):.0%}, 0-15 ms after {sum(-.002<=x<=.015 for x in g)/len(g):.0%}, 15-50 {sum(.015<x<=.05 for x in g)/len(g):.0%}')
print(len(K),'launches with',LEAST,'or more queued, async depth',A_)
show('launch n on stage 1 after launch n-7 on the last stage',[L-l for _,L,l,c,p in rows])
show(f'launch n on stage 1 after completion n-{7+A_} on the last stage',[L-c for _,L,l,c,p in rows])
b=[(max(l,c),'launch' if l>c else 'completion',L,p) for _,L,l,c,p in rows]
c=collections.Counter()
for m,w,L,p in b:
    c[(w if m>p else 'neither (both before the previous launch)')]+=1
print('the later of the two, if after the previous launch of stage 1:',', '.join(f'{k} {v/len(b):.0%}' for k,v in c.most_common()))
h=[(L-m,w) for m,w,L,p in b if m>p]
for w in ('launch','completion'):
    g=[x for x,y in h if y==w]
    if g: show(f'  held by the {w}: from it to the launch',g)
idle=lambda k:max(0,al[d0][k][0]-prev[d0][k])
tot=sum(idle(k) for k in K); by=collections.Counter()
for (k,L,l,cc,p),(m,w,_,_) in zip(rows,b):
    P=prev[d0][k]; g=max(0,L-P)
    if g: a=max(0,min(m,L)-P); by[w]+=a; by['after both']+=g-a
print('first stage idle a launch %.0f ms:'%(1e3*tot/len(K)),', '.join(f'{k} {1e3*v/len(K):.0f}' for k,v in by.most_common()))
# lead of the last stage's launches over the arrival of their input
d6=ORDER[6]; g=[al[d7][k][0]-al[d6][k][1] for k in K if k in al[d6]]; show('launch on the last stage after its input is complete on stage 7',g)
g=[al[d7][k][0]-al[d6][k][0] for k in K if k in al[d6]]; show('launch on the last stage after the launch on stage 7',g)
for i in range(1,8):
    g=[al[ORDER[i]][k][0]-al[ORDER[i-1]][k][0] for k in K if k in al[ORDER[i-1]]]; print(f'  launch on stage {i+1} after the same launch on stage {i}: median %.0f ms, 25%% %.0f, 75%% %.0f'%(pc(g,.5),pc(g,.25),pc(g,.75)),end=';')
print()
