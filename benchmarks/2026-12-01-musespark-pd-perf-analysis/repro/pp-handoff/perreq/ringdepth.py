"""ringdepth.py <PP prefill log gz> <start> <end> [least queue=3]: what a deeper scheduler ring gives while requests wait, by replaying the recorded batches. *Estimates.*
The loop of the first stage (event_loop_pp_disagg_prefill, buffered hand-off): slot n does its host work, receives the result of launch n-D, then launches; D = stages - 1 + pp_async_batch_depth, 8 today. So
  launch(n) = max(launch(n-1) + host(n), done_on_last_stage(n-D) + r),   start on a stage = max(launch or input + hand-over, device free).
Service on every stage is as recorded. host(n) is seen only when the ring did not hold the launch; when it did, host(n) was at most the time up to the return. Its distribution comes from both (reverse Kaplan-Meier).
The replay with D = 8 is printed against the log first: time, share of launches the ring held, first-stage idle."""
import sys,re,io,contextlib,collections,gzip,bisect,random,os
LEAST=int(sys.argv[4]) if len(sys.argv)>4 else 3; sys.argv=sys.argv[:4]; src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'stagewait.py')).read()
with contextlib.redirect_stdout(io.StringIO()): exec(src)
import statistics as st
T=[x[0] for x in BL]; q=lambda t:(lambda i:BL[i][2] if i>=0 else 0)(bisect.bisect_right(T,t+1.0)-1)
d0,d7=ORDER[0],ORDER[7]; runs=[]; cur=[]
for k in R:
    ok=q(al[d0][k][0])>=LEAST
    if ok and cur and k==cur[-1]+1 and al[d0][k][0]-al[d0][k-1][0]<3: cur.append(k)
    else:
        if len(cur)>=24: runs.append(cur)
        cur=[k] if ok else []
if len(cur)>=24: runs.append(cur)
S={}; hop=[[] for _ in ORDER]; ret=[]; seen=[]; cens=[]; held=tot=0; idle=0.0
for ks in runs:
    for k in ks:
        S[k]=[]
        for i,d in enumerate(ORDER):
            L,c,z=al[d][k]; P=prev[d][k]; I=al[ORDER[i-1]][k][1] if i else 0; S[k].append(c-min(max(P,I,L),c))
            if i and I>P: hop[i].append(max(0,L-I))
    for k in ks[1:]:
        L,l=al[d0][k][0],al[d0][k-1][0]; e=al[d7][k-8][1] if k-8 in al[d7] else 0; tot+=1; idle+=max(0,L-prev[d0][k])
        if e>l and L-e<.05: held+=1; ret.append(L-e); cens.append(e-l)
        else: seen.append(L-max(l,0))
H=[0]+[st.mean(h) if h else 0 for h in hop[1:]]; r=st.median(ret)
# reverse Kaplan-Meier: largest value first; censored ones are known to lie below their bound
ev=sorted([(v,1) for v in seen]+[(v,0) for v in cens],reverse=True); n=len(ev); F=1.0; pts=[]
for i,(v,o) in enumerate(ev):
    if o: p=F/(n-i); pts.append((v,p)); F-=p
if F>1e-9: pts.append((min(seen+cens)*.5,F))
vals=[v for v,_ in pts]; w=[p for _,p in pts]; mean=sum(v*p for v,p in pts)
def play(D,rng,over=0.0):
    t=hold=n=0; idl=0.0
    for ks in runs:
        done=[0.0]*8; end=[]; L=0.0
        for j,k in enumerate(ks):
            h=rng.choices(vals,w)[0] if j else 0.0; a=L+max(0.0,h-over) if j else 0.0; b=end[j-D]+r if j>=D else 0.0
            if j: hold+=b>a; n+=1; idl+=max(0,max(a,b)-done[0])
            L=max(a,b); c=max(L,done[0])+S[k][0]; done[0]=c
            for i in range(1,8): c=max(c+H[i],done[i])+S[k][i]; done[i]=c
            end.append(c)
        t+=end[-1]
    return t,hold/n,idl/n
real=sum(al[d7][ks[-1]][1]-al[d0][ks[0]][0] for ks in runs); m=sum(map(len,runs))
def many(D,over=0.0):
    o=[play(D,random.Random(s),over) for s in range(12)]; return [st.mean(x[i] for x in o) for i in range(3)]
b=many(8); print(f'{len(runs)} stretches, {m} launches; host work of a slot (estimated) mean {1e3*mean:.0f} ms, median {1e3*sorted(random.Random(1).choices(vals,w,k=4001))[2000]:.0f}; launch after the return {1e3*r:.0f} ms; hand-over to an idle stage {" ".join("%.0f"%(1e3*x) for x in H[1:])} ms; mean service {1e3*st.mean(S[k][0] for k in S):.0f} ms')
print(f'check, eight in the ring: replay {b[0]:.0f} s, log {real:.0f} s ({b[0]/real-1:+.1%}); launches held by the ring {b[1]:.0%}, log {held/tot:.0%}; first stage idle a launch {1e3*b[2]:.0f} ms, log {1e3*idle/tot:.0f}')
print('| In the ring | launches a second against eight | held by the ring | first stage idle a launch |\n|---|---|---|---|')
for D in (8,9,10,11,12,14,16):
    x=many(D); print(f'| {D} | {b[0]/x[0]-1:+.1%} | {x[1]:.0%} | {1e3*x[2]:.0f} ms |')
