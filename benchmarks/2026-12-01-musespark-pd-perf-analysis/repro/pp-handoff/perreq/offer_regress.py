"""offer_regress.py <run> <role> <start> <end>: idle time in gaps of 2-300 ms per second of the decode against that second's events: arrivals (store_offer), pushes stored (store_push), joins"""
import sys,gzip,collections,statistics as st
from decode_idle import load,s,U
run,role,t0,t1=sys.argv[1:5]; a,b=s(t0),s(t1); X,G=load(run,role,a,b); n=b-a
gap=[0.]*n; big=[0.]*n
for g in G:
    if a<=g[1]<b:
        k=int(g[1])-a
        if .002<=g[0]<.3: gap[k]+=1e3*g[0]
J=[0]*n; last=0
for x in sorted(x[0] for x in X if x[2]=='index_copy' and x[0]):
    if x-last>.005 and a<=x<b: J[int(x)-a]+=1
    last=x
V=[0]*n
for x in X:
    if x[2]=='verify' and a<=x[1]<b: V[int(x[1])-a]+=1
ev=collections.defaultdict(lambda:[0]*n); pages=[0]*n
for l in gzip.open(f'{U}stall/{run}.{role}.gz','rt',errors='ignore'):
    if '[dram-offload-trace]' not in l or ' TP0 ' not in l[:40]: continue
    k=s(l[12:20])-a
    if not 0<=k<n: continue
    if 'ev=store_offer' in l: ev['offer'][k]+=1; pages[k]+=int(l.split('prompt=')[1].split()[0])
    elif 'ev=store_push' in l: ev['push '+l.split('result=')[1].split()[0]][k]+=1
print(run,role,{k:sum(v) for k,v in ev.items()},'joins',sum(J),'gap s',round(sum(gap)/1e3,1))
def ols(y,xs):
    m=len(xs)+1; A=[[0.]*m for _ in range(m)]; B=[0.]*m
    for i in range(len(y)):
        r=[1.]+[x[i] for x in xs]
        for p in range(m):
            B[p]+=r[p]*y[i]
            for q in range(m): A[p][q]+=r[p]*r[q]
    M=[A[i][:]+[B[i]]+[1. if i==j else 0. for j in range(m)] for i in range(m)]
    for i in range(m):
        p=max(range(i,m),key=lambda r:abs(M[r][i])); M[i],M[p]=M[p],M[i]; d=M[i][i]; M[i]=[v/d for v in M[i]]
        for r in range(m):
            if r!=i: f=M[r][i]; M[r]=[u-f*v for u,v in zip(M[r],M[i])]
    c=[M[i][m] for i in range(m)]; e=[y[i]-c[0]-sum(c[j+1]*xs[j][i] for j in range(len(xs))) for i in range(len(y))]; v=sum(x*x for x in e)/(len(y)-m); se=[(v*M[i][m+1+i])**.5 for i in range(m)]
    return c,se
on=[i for i in range(1,n-1) if V[i]>20]                       # seconds in which the decode works
sm=lambda x:[x[i] for i in on]
names=['offer']+[k for k in ev if k.startswith('push')]; xs=[sm(ev[k]) for k in names]+[sm(J)]; names=names+['join']
c,se=ols(sm(gap),xs)
print('  ms of gap a second = %.1f (se %.1f) '%(c[0],se[0])+' '.join('+ %.1f (se %.1f) x %s'%(c[i+1],se[i+1],names[i]) for i in range(len(names))))
tot=sum(sm(gap)); print('  share explained by count: '+', '.join(f'{names[i]} {c[i+1]*sum(xs[i])/tot:.0%}' for i in range(len(names))))
pt=[pages[i]/1e5 for i in on]; c,se=ols(sm(gap),[pt]+xs[1:]); print('  with 100K prompt tokens arriving instead of offers: %.1f (se %.1f) ms per 100K tokens'%(c[1],se[1]))
