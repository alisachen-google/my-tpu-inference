"""How much of a batch's time on each prefill stage is waiting for its host-cache load? usage: python3 loadgate.py <run>.prefill.gz <from> <to>
Device time is fitted on batches without a host hit (time ~ a + b x padded tokens + c x new x prefix), what a batch with a host
hit takes beyond that is counted as its load wait. Needs the step diagnostics (PPFORM lines) for tokens and hits."""
import sys,json,subprocess,os,runpy,io,contextlib
import statistics as st
f,a,b=sys.argv[1:4]
# reuse the joined batches of relaysim.py
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'relaysim.py')).read(); i=src.index("HOST='result")
sys.argv=[sys.argv[0],f,a,b,'0']; g={}; exec(compile(src[:i],'relaysim','exec'),g); R=g['R']
def solve(X,y):
    n=len(X[0]); A=[[sum(r[i]*r[j] for r in X) for j in range(n)]+[sum(r[i]*v for r,v in zip(X,y))] for i in range(n)]
    for i in range(n):
        p=max(range(i,n),key=lambda k:abs(A[k][i])); A[i],A[p]=A[p],A[i]
        for k in range(n):
            if k!=i: m=A[k][i]/A[i][i]; A[k]=[u-m*v for u,v in zip(A[k],A[i])]
    return [A[i][n]/A[i][i] for i in range(n)]
row=lambda r:[1.0,r['new']/1e3,r['new']*r['prefix']/max(r['bs'],1)/1e9]
clean=[r for r in R if r['host']==0]; print(len(R),'batches,',len(clean),'without a host hit')
fit=[]
for s in range(8):
    y=[r['svc'][s] for r in clean]; X=[row(r) for r in clean]; c=solve(X,y)
    for _ in range(5):                        # drop outliers above the fit, the waits that are not device time
        res=[v-sum(p*q for p,q in zip(c,x)) for x,v in zip(X,y)]; m=st.median(abs(e) for e in res)*4+3; keep=[abs(e)<m for e in res]
        c=solve([x for x,k in zip(X,keep) if k],[v for v,k in zip(y,keep) if k])
    fit.append(c)
print('fit, ms: '+'; '.join(f'stage {s}: {c[0]:.0f} + {c[1]:.1f} x new K + {c[2]:.0f} x new x prefix/1e9' for s,c in enumerate(fit)))
extra=lambda r,s:r['svc'][s]-sum(p*q for p,q in zip(fit[s],row(r)))
print('\n| host hit, tokens | batches | time over the fit on stage 0, ms: mean / p50 / p90 | mean on stages 1 to 7, ms | share of all device time |\n|---|---|---|---|---|')
tot=sum(sum(r['svc']) for r in R)
for lo,hi in ((0,1),(1,5e4),(5e4,1.5e5),(1.5e5,3e5),(3e5,6e5),(6e5,1e9)):
    x=[r for r in R if lo<=r['host']<hi]
    if len(x)<5: continue
    e=sorted(extra(r,0) for r in x); print(f"| {lo:,.0f} to {hi:,.0f} | {len(x)} | {st.mean(e):.0f} / {e[len(e)//2]:.0f} / {e[int(.9*len(e))]:.0f} | "+' '.join('%.0f'%st.mean(extra(r,s) for r in x) for s in range(1,8))+f" | {sum(sum(max(0,extra(r,s)) for s in range(8)) for r in x)/tot:.1%} |")
q=[r for r in R if r['q']>=5]; print(f"\nwith 5+ queued: {len(q)} batches, {sum(r['host']>0 for r in q)/len(q):.0%} with a host hit; time over the fit, mean a batch and stage: "+' '.join('%.0f'%st.mean(max(0,extra(r,s)) for r in q) for s in range(8))+f" ms, together {sum(st.mean(max(0,extra(r,s)) for r in q) for s in range(8)):.0f} ms of a trip")
