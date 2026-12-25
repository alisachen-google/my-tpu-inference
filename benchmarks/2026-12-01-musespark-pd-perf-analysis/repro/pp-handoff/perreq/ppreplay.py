"""ppreplay.py <name>:<prefill busy share> ...: replays a run's logged prefill passes through measured pass times of
the SP+EP prefill (as a check against the run's own device time) and of the PP8 stage. Pass time = a x padded rows +
b x padded rows x context. A cold prompt's later chunks log cached=0; their context is taken as the rows its earlier
consecutive chunks computed. PP is given three ways: every stage always busy (ideal), a tick as long as the slowest of
the 8 passes in flight (lockstep hand-off), and ideal with passes cut so that each costs at most one 8,192-row pass at
64K context (balanced; extra per-pass overhead included)."""
import gzip,re,sys,statistics as st
rb=re.compile(r"^\[\d+-\d+-\d+ (\d\d:\d\d:\d\d) TP0 EP0 PID\d+\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)")
sec=lambda t:sum(int(x)*k for x,k in zip(t.split(':'),(3600,60,1)))
PP=(92.7/8192,(301.4-92.7)/(8192*150e3),3.8)
S=62/8; SP=(2*13.70*S/8192,2*(28.55-13.70)*S/(8192*172e3),0.0)
cost=lambda m,p,c:m[0]*p+m[1]*p*c+m[2]
for arg in sys.argv[1:]:
    n,busy=arg.split(':'); busy=float(busy); txt=open(f'stall/{n}.collect.txt').read()
    A,B=map(sec,re.findall(r'\d\d:\d\d:\d\d',txt.split('timed window')[1])[:2]); rq=float(re.search(r'rps=([\d.]+)',txt)[1])
    R=[];cold=0
    for l in gzip.open(f'stall/{n}.prefill.gz','rt',errors='replace'):
        if 'Prefill batch' not in l: continue
        m=rb.match(l)
        if not m or not A<=sec(m[1])<=B: continue
        s,new,ca=map(int,m.groups()[1:])
        if ca==0 and new>=7000 and s==1: ctx=cold+new/2; cold+=new
        else: ctx=ca/max(s,1)+new/2/max(s,1); cold=cold if new>=7000 and s>1 else 0
        R.append((8192 if new>4096 else 4096,ctx))
    ours=busy*(B-A)*1e3/len(R); sp=st.mean(cost(SP,*r) for r in R); t=[cost(PP,*r) for r in R]
    lock=st.mean(max(t[i:i+8]) for i in range(len(t)-8)); lim=cost(PP,8192,64e3)
    import math
    bal=st.mean(x+(math.ceil(x/lim)-1)*PP[2] for x in t); cal=ours/sp
    print(f'{n}: mean context {st.mean(r[1] for r in R)/1e3:.0f}K | ours measured {ours:.0f} ms, model {sp:.0f} (x{cal:.2f}) | PP ideal {st.mean(t):.0f} ms, lockstep {lock:.0f}, balanced {bal:.0f} | speedup model-to-model: ideal {sp/st.mean(t):.2f}x, lockstep {sp/lock:.2f}x, balanced {sp/bal:.2f}x | ceiling requests/s: ours {rq/busy:.2f}, lockstep {rq/busy*sp/lock:.2f}, balanced {rq/busy*sp/bal:.2f}')
