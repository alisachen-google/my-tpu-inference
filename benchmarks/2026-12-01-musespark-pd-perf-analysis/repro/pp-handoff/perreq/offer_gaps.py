"""offer_gaps.py <run> <role> <start> <end>: is the decode's device idle when the loop makes an offer? Each store_offer line gets the time of the device-log lines written just before and after it (the file is in time order); then every
idle gap of the first core is split by whether an offer was made in it, and compared with the same number of points at random"""
import sys,gzip,re,bisect,random,statistics as st
from decode_idle import load,s,U
run,role,t0,t1=sys.argv[1:5]; a,b=s(t0),s(t1); W=b-a; X,G=load(run,role,a,b); G=sorted((g[1],g[1]+g[0],g[0]) for g in G if a<=g[1]<b)
rx=re.compile(r'I\d{4} (\d\d:\d\d:\d\d)\.(\d{6})'); last=None; O=[]; wait=[]
for l in gzip.open(f'{U}stall/{run}.{role}.gz','rt',errors='ignore'):
    if l[0]=='I':
        m=rx.match(l)
        if m:
            t=s(m[1])+int(m[2])/1e6
            for o in wait: o[1]=t
            wait=[]; last=t
    elif 'ev=store_offer' in l and last:
        o=[last,None,int(l.split('prompt=')[1].split()[0])]; O.append(o); wait.append(o)
O=[o for o in O if o[1] and a<=o[0]<b]; w=sorted(1e3*(o[1]-o[0]) for o in O)
print(f'{run} {role}: {len(O)} offers; the two device lines around an offer are {st.median(w):.2f} ms apart at the median, p90 {w[int(.9*len(w))]:.1f}; {sum(g[2] for g in G):.1f} s idle')
st_=[g[0] for g in G]
def hit(points,tol=.001):
    H=set()
    for lo,hi in points:
        i=bisect.bisect(st_,hi+tol)-1
        while i>=0 and G[i][1]>=lo-tol:
            H.add(i); i-=1
            if i>=0 and G[i][1]<lo-.5: break
    return H
P=[(o[0],o[1]) for o in O]; H=hit(P); rng=random.Random(1); R=[]
for _ in range(20):
    d=rng.uniform(5,W-5); R.append(hit([(a+(p[0]-a+d)%W,a+(p[0]-a+d)%W+(p[1]-p[0])) for p in P]))
for lo,hi in ((.002,.01),(.01,.02),(.02,.05),(.05,.1),(.1,.3),(.002,.3)):
    k=[i for i,g in enumerate(G) if lo<=g[2]<hi]; tot=sum(G[i][2] for i in k); h=sum(G[i][2] for i in k if i in H); r=st.mean(sum(G[i][2] for i in k if i in q) for q in R)
    print(f'  gaps {1e3*lo:g}-{1e3*hi:g} ms: {len(k)} = {tot:.1f} s; with an offer in them {sum(1 for i in k if i in H)} = {h:.1f} s ({h/max(tot,1e-9):.0%}); at shifted times {r:.1f} s ({r/max(tot,1e-9):.0%})')
