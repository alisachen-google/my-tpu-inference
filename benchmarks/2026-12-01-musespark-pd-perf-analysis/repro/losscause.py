"""losscause.py <name> ...: timed phase, prefill rank TP0: why tokens of a known prefix were computed again. window =
full KV was present past the point reuse could start from (no usable sliding window there); and the prefill time share of
all recomputation, each token costed at its own context (SP+EP pass model)."""
import gzip,re,sys
sys.path.insert(0,'perreq'); from reusepat import load
rx=re.compile(r'^\[\S+ (\d\d):(\d\d):(\d\d) TP0 EP0 PID\d+\] Recompute diag: rid=(\S+) isl=(\d+) waited=\S+ full_kv_hit=(\d+) swa_branch=(\S+) host_promised=(\d+) host_loaded=(\d+) prefix=(\d+) uncached=(\d+)')
a=2*13.70*7.75/8192; b=2*(28.55-13.70)*7.75/(8192*172e3)
cost=lambda x,y:a*(y-x)+b*(y*y-x*x)/2
for n in (sys.argv[1:] if __name__=="__main__" else []):
    w=re.findall(r'(\d\d):(\d\d):(\d\d)',open(f'stall/{n}.collect.txt').read().split('timed window')[1])[:2]; A,B=[int(h)*3600+int(m)*60+int(s) for h,m,s in w]
    seen=set(); W=[]
    for l in gzip.open(f'stall/{n}.prefill.gz','rt',errors='replace'):
        if 'Recompute diag' not in l: continue
        m=rx.match(l)
        if not m or m[4] in seen: continue
        seen.add(m[4]); t=int(m[1])*3600+int(m[2])*60+int(m[3])
        if A<=t<=B and int(m[6])-int(m[10])>1024: W.append((int(m[6])-int(m[10]),int(m[5]),m[7]))
    best={}; L=C=T=0
    for r in load(n):
        p=min(best.get(r['c'],0),r['L'])
        if r['ph']=='profiling':
            T+=cost(r['h'],r['L']); lost=max(0,p-r['h']); L+=lost; C+=cost(r['h'],r['h']+lost) if lost else 0
        best[r['c']]=max(best.get(r['c'],0),r['L'])
    x=sum(z[0] for z in W); print(f"{n}: lost {L/1e6:.2f}M tokens = {100*C/T:.0f}% of prefill compute time | window missing {x/1e6:.2f}M in {len(W)} requests ({100*x/L:.0f}% of the loss) | largest {[z[0] for z in sorted(W,reverse=True)[:6]]}")
