"""condsim.py: closed-loop queue model of one prefill and one decode engine replaying a finished run, with short
follow-up turns optionally computed by the decode. Costs are measured ones:
 prefill forward ms = 223+1.15*ctxK (over 4,096 new tokens) or 140+0.58*ctxK (MAIN_PORT 2026-12-18 06:45);
 the prefill's cache moves per request (evict+load waits / requests, stage lines) times PHI, the one fitted number;
 decode extend: the same two programs (the aggregated TP8 engine: 386 ms p50 at 6,874 tokens, 63 us a token);
 decode output tok/s by running requests: median of the batch lines of h2c16a and h2c24l80."""
import sys,heapq,random,collections
sys.path.insert(0,'/mnt/disks/scratch/alisachen/ubench-muse/perreq')
from condval import load
SPD={1:457,2:829,3:1199,4:1429,5:1503,6:1665,7:1817,8:1977,9:2057,10:2137,11:2238,12:2317,13:2380,14:2420,15:2492,16:2538,18:2600,20:2660,22:2740,24:2807,28:2930,32:3050}
SF=0.92  # batch-line medians to the mean output rate
def spd(n): return SF*_spd(n)
def _spd(n):
    k=max(a for a in SPD if a<=n) if n else 1; h=min([a for a in SPD if a>=n] or [32]); return SPD[k] if h==k else SPD[k]+(SPD[h]-SPD[k])*(n-k)/(h-k)
def fwd(tok,ctx): return (223+1.15*ctx/1e3 if tok>4096 else 140+0.58*ctx/1e3)/1e3
MOVE={'h2c16a':0.132,'h2c16l72':0.24,'h2c24l80':0.243}; COMP={'h2c16a':29.7e6,'h2c16l72':32.5e6,'h2c24l80':34.8e6}
def lanes(n,seed=1):
    R=load(n); last={}
    for r in R:
        q=last.get(r['conv']); r['new']=r['p']-q['p'] if q and r['p']>=q['p'] else (2048 if q else r['p']); r['follow']=bool(q); last[r['conv']]=r
    T=[r for r in R if r['timed']]; rnd=random.Random(seed)
    # measured recompute above the new tokens, spread over follow-ups as whole losses
    extra=COMP.get(n,0)-sum(r['new'] for r in T); fl=[r for r in T if r['follow']]; rnd.shuffle(fl)
    for r in fl:
        if extra<=0: break
        r['new']=r['p']; r['lost']=True; extra-=r['p']
    roots=collections.defaultdict(list)
    for r in T: roots[r['root']].append(r)
    G=sorted(roots.values(),key=lambda g:g[0]['s']); L=[]
    for g in G:
        s=g[0]['s']; c=[l for l in L if max(x['e'] for x in l)<=s]
        (max(c,key=lambda l:max(x['e'] for x in l)) if c else (L.append([]) or L[-1])).extend(g)
    out=[]; t0=min(r['s'] for r in T)
    for l in L:
        l.sort(key=lambda r:r['s']); J=[]
        for i,r in enumerate(l):
            d=[(x['e'],j) for j,x in enumerate(l[:i]) if x['e']<=r['s']]
            dep=max(d)[1] if d else None; gap=r['s']-(l[dep]['e'] if d else t0)
            J.append(dict(r=r,dep=dep,gap=gap))
        out.append(J)
    return out
def sim(n,cap,phi,X=0,interval=1.0,back='recall',T=3000,warm=300,batchmax=8192,L=None,smalldiv=1.0,move=None):
    L=L or lanes(n); mv=(MOVE[n] if move is None else move)*phi; ev=[]; seq=0
    def push(t,k,a):
        nonlocal seq; seq+=1; heapq.heappush(ev,(t,seq,k,a))
    kids=[collections.defaultdict(list) for _ in L]
    for i,J in enumerate(L):
        for j,x in enumerate(J): kids[i][x['dep']].append(j)
    def start_epoch(i,e,t):
        for j in kids[i][None]: push(t+L[i][j]['gap'],'arr',(i,e,j))
    left={}
    for i,J in enumerate(L): start_epoch(i,0,0.0); left[i,0]=len(J)
    pq=[]; pbusy=False; dq=collections.deque(); run={}; lq=[]; dt=0.0; dver=0; stall=0.0; lastext=-9; debt=collections.Counter(); done=[]; st=collections.Counter()
    def adv(t):
        nonlocal dt
        if run and t>max(dt,stall):
            d=(t-max(dt,stall)); v=spd(len(run))/len(run)
            for k in run: run[k][0]-=v*d
        dt=max(dt,t)
    def resched(t):
        nonlocal dver; dver+=1
        if run:
            v=spd(len(run))/len(run); m=min(x[0] for x in run.values()); push(max(t,stall)+max(m,0)/v+1e-6,'dec',dver)
    def admit(t):
        while dq and len(run)<cap: k,o,ta,ctx=dq.popleft(); run[k]=[o,t,o,ta]
    def ext(t):
        """Decode-side extend: at a step boundary, at most one per interval."""
        nonlocal stall,lastext
        if not lq or t<stall: return
        if t<lastext+interval: push(lastext+interval,'ext',None); return
        room=cap-len(run)
        if room<=0: return
        b=[];tok=0
        while lq and len(b)<room and tok<batchmax:
            k,new,o,ta,ctx=lq[0]; take=min(new,batchmax-tok); tok+=take
            if take<new: lq[0]=(k,new-take,o,ta,ctx); break
            b.append(lq.pop(0)); 
        if not tok: return
        c=fwd(tok,max([x[4] for x in b] or [150e3]))*smalldiv; stall=t+c; lastext=t+c; st['ext']+=1; st['ext_s']+=c; st['ext_req']+=len(b)
        for k,new,o,ta,ctx in b: run[k]=[o,t+c,o,ta]
        push(stall,'ext',None)
    def pstart(t):
        nonlocal pbusy
        if pbusy or not pq: return
        pq.sort(key=lambda x:-x[4]); tok=0;b=[];fin=[];ctx=0;ov=0
        for x in list(pq):
            if tok>=batchmax: break
            take=min(x[1],batchmax-tok); tok+=take; x[1]-=take; ctx+=take*x[4]
            if not x[5]: x[5]=1; ov+=mv
            if x[1]<=0: fin.append(x); pq.remove(x)
        c=fwd(tok,ctx/max(tok,1))+ov; pbusy=True; st['pbusy']+=c; st['pass']+=1; push(t+c,'pdone',fin)
    def finish(k,t):
        i,e,j=k; left[i,e]-=1
        for c in kids[i][j]: push(t+L[i][c]['gap'],'arr',(i,e,c))
        if left[i,e]==0: left[i,e+1]=len(L[i]); start_epoch(i,e+1,t+1.0)
    while ev:
        t,_,kd,a=heapq.heappop(ev)
        if t>T: break
        if kd=='arr':
            i,e,j=a; r=L[i][j]['r']; new=max(r['new'],64); cv=(i,e,r['conv'])
            if X and r['follow'] and not r.get('lost') and new<=X:
                debt[cv]+=new; lq.append((a,new,max(r['o'],1),t,r['p'])); adv(t); ext(t); resched(t)
            else:
                if back=='compute': new+=debt[cv]
                debt[cv]=0; pq.append([a,new,max(r['o'],1),t,r['p'],0]); pstart(t)
        elif kd=='pdone':
            pbusy=False
            for x in a: push(t+0.35,'land',x)
            pstart(t)
        elif kd=='land': adv(t); dq.append((a[0],a[2],a[3],a[4])); admit(t); resched(t)
        elif kd=='ext': adv(t); ext(t); resched(t)
        elif kd=='dec':
            if a!=dver: continue
            adv(t); f=[k for k,x in run.items() if x[0]<=1e-3]
            for k in f:
                o,ts,oo,ta=run.pop(k); done.append((t,ts-ta,oo/max(t-ts,1e-6),oo,L[k[0]][k[2]]['r']['p'])); finish(k,t)
            admit(t); ext(t); resched(t)
    D=[d for d in done if d[0]>warm]; s=sorted(d[2] for d in D if d[3]>20); W=T-warm
    return dict(rps=len(D)/W,rpc=len(D)/W/8,tok=sum(d[3]+d[4] for d in D)/W/8,p90=s[len(s)//10],p50=s[len(s)//2],ttft=sum(d[1] for d in D)/len(D),pf=st['pbusy']/T,ext=st['ext_s']/T,ereq=st['ext_req']/max(1,st['ext']))
if __name__=='__main__':
    for phi in (0.0,0.5,0.8,1.0,1.3):
        for n,cap in (('h2c16a',16),('h2c24l80',24)):
            r=sim(n,cap,phi); print(phi,n,{k:round(v,3 if v<10 else 1) for k,v in r.items()})
