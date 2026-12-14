"""slowfit.py <out.json of slowdec.py>: how full the decode is over time (requests between first token and end), a least-squares fit of per-request ITL on the requests decoding and their context sum, and what separates the slow decile."""
import json,sys,bisect,collections
R=json.load(open(sys.argv[1])); R=[r for r in R if r['itl']]
ev=[]
for r in R: ev.append((r['ft'],1,r['isl'])); ev.append((r['e'],-1,-r['isl']))
ev.sort(); T=[e[0] for e in ev]; N=[];C=[]; n=0;c=0
for t,d,x in ev: n+=d; c+=x; N.append(n); C.append(c)
IN=[0.0];IC=[0.0]
for k in range(1,len(T)): dt=T[k]-T[k-1]; IN.append(IN[-1]+N[k-1]*dt); IC.append(IC[-1]+C[k-1]*dt)
def integ(I,arr,t):
    k=bisect.bisect_right(T,t)-1
    return 0.0 if k<0 else I[k]+arr[k]*(t-T[k])
for r in R:
    d=r['e']-r['ft']
    if d<=0: r['n']=None; continue
    r['n']=(integ(IN,N,r['e'])-integ(IN,N,r['ft']))/d; r['c']=(integ(IC,C,r['e'])-integ(IC,C,r['ft']))/d/150000.0
R=[r for r in R if r.get('n') and r['osl']>=50]
def solve(A,b):
    m=len(A)
    M=[row[:]+[b[i]] for i,row in enumerate(A)]
    for i in range(m):
        p=max(range(i,m),key=lambda k:abs(M[k][i])); M[i],M[p]=M[p],M[i]
        for k in range(i+1,m):
            f=M[k][i]/M[i][i]
            for j in range(i,m+1): M[k][j]-=f*M[i][j]
    x=[0]*m
    for i in reversed(range(m)): x[i]=(M[i][m]-sum(M[i][j]*x[j] for j in range(i+1,m)))/M[i][i]
    return x
X=[[1.0,r['n'],r['c']] for r in R]; y=[r['itl'] for r in R]
A=[[sum(x[i]*x[j] for x in X) for j in range(3)] for i in range(3)]; b=[sum(x[i]*yy for x,yy in zip(X,y)) for i in range(3)]
co=solve(A,b); pred=[sum(a*b for a,b in zip(co,x)) for x in X]; ym=sum(y)/len(y)
r2=1-sum((a-b)**2 for a,b in zip(y,pred))/sum((a-ym)**2 for a in y)
def pct(v,p): v=sorted(v); return v[min(len(v)-1,int(len(v)*p))]
ns=[r['n'] for r in R]; cs=[r['c']*0.15 for r in R]
print('requests (osl>=50): %d   running while decoding: mean %.1f p10 %.1f p50 %.1f p90 %.1f   context sum M: mean %.2f p10 %.2f p90 %.2f'%(len(R),sum(ns)/len(ns),pct(ns,.1),pct(ns,.5),pct(ns,.9),sum(cs)/len(cs),pct(cs,.1),pct(cs,.9)))
print('ITL ms = %.2f + %.3f x running + %.3f x (context sum / 150K)   R2 %.2f'%(co[0],co[1],co[2],r2))
sp=[1000/v for v in y]; p10=pct(sp,.1); p40=pct(sp,.4); p60=pct(sp,.6)
print('speed p10 %.1f  p50 %.1f'%(p10,pct(sp,.5)))
def desc(idx,name):
    m=lambda f: sum(f(i) for i in idx)/len(idx)
    print('%-11s n=%4d  running %.1f  ctx sum %.2fM  own prompt %4.0fK  out %4.0f  ttft %.1fs  ITL %.2f  predicted %.2f  residual %+.2f'%(name,len(idx),m(lambda i:R[i]['n']),m(lambda i:R[i]['c']*0.15),m(lambda i:R[i]['isl']/1e3),m(lambda i:R[i]['osl']),m(lambda i:R[i]['ttft']),m(lambda i:y[i]),m(lambda i:pred[i]),m(lambda i:y[i]-pred[i])))
    return m(lambda i:y[i]),m(lambda i:pred[i])
slow=[i for i in range(len(R)) if sp[i]<=p10]; mid=[i for i in range(len(R)) if p40<sp[i]<p60]; rest=[i for i in range(len(R)) if sp[i]>p10]
a=desc(slow,'slow 10%'); desc(rest,'other 90%'); bm=desc(mid,'middle 20%')
print('slow decile ITL above the middle by %.2f ms; batch load (running, context) explains %.2f ms (%.0f%%)'%(a[0]-bm[0],a[1]-bm[1],100*(a[1]-bm[1])/(a[0]-bm[0])))
tot=T[-1]-T[0]; w=collections.Counter(); wn=collections.Counter()
for k in range(len(T)-1): dt=T[k+1]-T[k]; w[round(C[k]/500000)*0.5]+=dt; wn[N[k]]+=dt
print('time share by requests decoding:', ' '.join('%d:%.0f%%'%(k,100*v/tot) for k,v in sorted(wn.items()) if v/tot>0.01))
print('time share by context sum (M tokens):', ' '.join('%.1f:%.0f%%'%(k,100*v/tot) for k,v in sorted(w.items()) if v/tot>0.015))
print('own prompt of the slow decile, share over 300K: %.0f%%; of all: %.0f%%'%(100*sum(1 for i in slow if R[i]['isl']>300000)/len(slow),100*sum(1 for r in R if r['isl']>300000)/len(R)))
print('output length: slow decile p50 %d, all p50 %d'%(pct([R[i]['osl'] for i in slow],.5),pct([r['osl'] for r in R],.5)))
