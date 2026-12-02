"""lockstep.py <prefill-batches.tsv> [t0_ms t1_ms]: fit tick = a + b*ctx with ctx = max context over the last W batches
(W=1 is the batch's own); lockstep loss = mean tick / mean(a + b*own ctx); then what a cost-sorted order within a
look-ahead of L batches would give under the same lockstep rule. Pure Python (no numpy on this VM)."""
import sys
rows=[l.rstrip('\n').split('\t') for l in open(sys.argv[1])]
rows=[r for r in rows if len(r)>2 and r[2]]
t=[float(r[0]) for r in rows]; ctx=[max(int(q.split(':')[0]) for q in r[2].split())/1e3 for r in rows]
if len(sys.argv)>3:
    a0,a1=float(sys.argv[2]),float(sys.argv[3]); k=[i for i,x in enumerate(t) if a0<=x<a1]; t=[t[i] for i in k]; ctx=[ctx[i] for i in k]
n=len(t)-1; dt=[t[i+1]-t[i] for i in range(n)]
ok=[i for i in range(n) if dt[i]<1500 and ctx[i]>1]   # drop idle gaps and 1-token probes
mean=lambda v: sum(v)/len(v)
y=[dt[i] for i in ok]
print('batches',len(t),'used',len(ok),'mean tick %.1f'%mean(y),'median %.1f'%sorted(y)[len(y)//2],'mean own ctx K %.1f'%mean([ctx[i] for i in ok]))
def fit(x,y):
    mx,my=mean(x),mean(y); sxx=sum((a-mx)**2 for a in x); sxy=sum((a-mx)*(b-my) for a,b in zip(x,y)); b=sxy/sxx; a=my-b*mx
    ss=sum((q-(a+b*p))**2 for p,q in zip(x,y)); st=sum((q-my)**2 for q in y); return a,b,1-ss/st
best=None
for W in (1,2,4,6,8,10,12,16):
    x=[max(ctx[max(0,i-W+1):i+1]) for i in ok]; a,b,r2=fit(x,y); print(f"W={W:2d}: tick = {a:6.1f} + {b:.3f}*maxctxK  R2={r2:.3f}")
    if best is None or r2>best[0]: best=(r2,W,a,b)
r2,W,a,b=best
own=[a+b*ctx[i] for i in ok]; print(f"best W={W}: mean cost with own ctx {mean(own):.1f} ms vs mean tick {mean(y):.1f} -> lockstep loss {mean(y)/mean(own):.2f}x (model-based)")
cs=[ctx[i] for i in ok]
sim=lambda x: mean([a+b*max(x[max(0,k-W+1):k+1]) for k in range(len(x))])
base=sim(cs); print(f"model tick as-run {base:.1f}")
for L in (8,16,32,64):
    x=[]
    for j,i in enumerate(range(0,len(cs),L)): x+=sorted(cs[i:i+L],reverse=bool(j%2))
    print(f"sorted within look-ahead {L:3d} (zig-zag): {sim(x):.1f} -> {base/sim(x):.2f}x")
