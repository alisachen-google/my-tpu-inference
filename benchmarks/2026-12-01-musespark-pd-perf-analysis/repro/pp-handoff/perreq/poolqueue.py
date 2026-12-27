"""poolqueue.py <name>[,<name>...]: a queueing model of the PP8 prefill with its KV pool and the two decodes behind it, driven by a run's own requests.
It answers one question: what do a larger KV pool and a shorter hold of finished requests do to requests/s at 80 lanes? Closed loop: a request starts
when the request before it in its conversation (as seen in the run) has ended, plus the client's own pause. Metric: requests finished between T0 and T.
A faster arm runs out of recorded turns near the end, which makes the gains over the whole phase too small and never too large. Compare arms; the levels are only as good as the calibration row says.
Model (numbers measured on our runs unless marked *):
  stage step      16.5 ms + 10.3 us x padded rows (1,024 steps) + 1.59e-7 ms x new x prefix tokens, the same on all 8 stages, FIFO
  in flight       at most 8 batches; a batch holds up to 8,192 new tokens and 16 sequences; 32 requests at a time
  queue           longest prompt first; a head that does not fit the pool blocks the rest; bypass: 3 smaller ones, 25% of the head's need
  pool            a request locks its whole prompt from admission until HOLD s after its result came back
  hand-over       the decode starts HAND s after the result came back; bootstrap 0.9 s before the queue
  (start it in the folder that holds <name>.jsonl; more lanes: poollanes.py)
  decode          2 engines, cap 16, conversation stays on its engine, tok/s a row by rows running (measured table)"""
import json,sys,heapq,collections,statistics as st
STEP=lambda rows,nxp: .0165+10.3e-6*rows+1.59e-10*nxp
RATE=[(1,352.),(2.5,344.),(6.5,249.),(10.5,185.),(14,158.),(16,150.)]
def rate(n):
    if n<=1: return RATE[0][1]
    for (a,x),(b,y) in zip(RATE,RATE[1:]):
        if n<=b: return x+(y-x)*(n-a)/(b-a)
    return RATE[-1][1]
def load(n):
    R=[]
    for l in open(f'{n}.jsonl'):
        try: r=json.loads(l)
        except ValueError: continue
        m,x=r['metadata'],r['metrics']; g=lambda k:(x.get(k) or {}).get('value') or 0
        if m['benchmark_phase']!='profiling' or m['was_cancelled']: continue
        p=int(g('usage_prompt_tokens') or g('input_sequence_length')); c=int(g('usage_prompt_cache_read_tokens')); o=max(int(g('output_sequence_length')),1)
        if p: R.append(dict(s=m['request_start_ns']/1e9,e=m['request_end_ns']/1e9,p=p,n=max(p-c,1),o=o,root=m['root_correlation_id'],conv=m['x_correlation_id'],up=m.get('parent_correlation_id')))
    R.sort(key=lambda r:r['s']); t0=R[0]['s']; ends=[]; roots=collections.defaultdict(list); convs=collections.defaultdict(list)
    for i,r in enumerate(R): r['i']=i; r['s']-=t0; r['e']-=t0; roots[r['root']].append(r); convs[r['conv']].append(r)
    subs=collections.defaultdict(list)
    for c,v in convs.items():
        if v[0]['up']: subs[v[0]['up']].append(v[-1])
    fin=sorted((max(q['e'] for q in v),v[0]['root']) for v in roots.values()); used=set()
    for i,r in enumerate(R):
        before=lambda v:[q for q in v if q['e']<=r['s'] and q is not r]
        own=before(convs[r['conv']]); c=[]
        if own:                                          # the turn before, and sub-agents that ended since then (the turn waits for them)
            b=max(own,key=lambda q:q['e']); c=[b]+[q for q in before(subs.get(r['conv'],[])) if q['e']>b['e']]
        elif r['up']: c=before(convs.get(r['up'],[])) or before(roots[r['root']])      # a sub-agent starts after a turn of its parent
        if c: b=max(c,key=lambda q:q['e']); r['pred']=b['i']; r['gap']=r['s']-b['e']; continue
        if r is roots[r['root']][0]:                     # a new conversation takes the place of one that ended
            f=[(e,k) for e,k in fin if e<=r['s'] and k not in used]
            if f: e,k=f[-1]; used.add(k); b=max(roots[k],key=lambda q:q['e']); r['pred']=b['i']; r['gap']=r['s']-e; continue
        r['pred']=None; r['gap']=r['s']
    return R
def sim(R,pool,hold,hand,byp=0,cap=16,ndec=2,boot=.9,T=600.,ov=.02,infl=8,T0=60.):
    kids=collections.defaultdict(list); ev=[]; k=0
    def push(t,kind,x):
        nonlocal k; k+=1; heapq.heappush(ev,(t,k,kind,x))
    for r in R:
        if r['pred'] is None: push(r['gap']+boot,'arr',r['i'])
        else: kids[r['pred']].append(r['i'])
    q=[]; run=None; locked=0; nrun=0; stage=[0.]*8; fl=[]; nxt=0.; home={}; dec=[dict(rows={},t=0.,wait=[],ver=0) for _ in range(ndec)]; load=[0]*ndec
    done=0; hot=[0.,0.]; lock_t=collections.Counter(); newt=nl=0; ttft=[]; skips=collections.Counter(); lastt=0.; rowsum=0.; qsum=0.; waiting_launch=False; capt=0.
    def dadv(d,t):
        n=len(d['rows'])
        if n:
            s=(t-d['t'])*rate(n)
            for i in d['rows']: d['rows'][i]-=s
        d['t']=t
    def dsched(j,t):
        d=dec[j]; d['ver']+=1
        if d['rows']: i=min(d['rows'],key=d['rows'].get); push(t+max(d['rows'][i],0)/rate(len(d['rows'])),'dend',(j,d['ver'],i))
    def form(t):
        nonlocal run,locked,nrun
        b=[]; left=8192; seqs=0
        if run is not None:
            i,rem=run; x=min(rem,left); b.append((i,x,R[i]['p']-rem,x==rem)); left-=x; seqs+=1; run=(i,rem-x) if x<rem else None
        if run is None and left>0:
            q.sort(key=lambda i:-R[i]['p']); blocked=None; passed=0; room=0; j=0
            while j<len(q) and left>0 and seqs<16 and nrun<32:
                i=q[j]; p=R[i]['p']
                if locked+p>pool and locked>0:
                    if blocked is None: blocked=i; room=.25*p
                    if not byp or skips[blocked]>=byp or j>=16: break
                    j+=1; continue
                if blocked is not None:
                    if p>room: j+=1; continue
                    room-=p; skips[blocked]+=1
                q.pop(j); locked+=p; nrun+=1; rem=R[i]['n']; x=min(rem,left); b.append((i,x,p-rem,x==rem)); left-=x; seqs+=1
                if x<rem: run=(i,rem-x); break
                if blocked is not None and skips[blocked]>=byp: break
        return b
    def try_launch(t):
        nonlocal nxt,newt,nl
        while len(fl)<infl and t>=nxt-1e-9:
            nq=len(q); lk=locked/pool; b=form(t)
            if not b: return
            nw=sum(x[1] for x in b); rows=min(8192,-(-nw//1024)*1024); s=STEP(rows,sum(x[1]*x[2] for x in b)); f=t
            for z in range(8): f=max(f,stage[z])+s; stage[z]=f
            fl.append(f); push(f,'ret',b); nxt=t+ov; push(nxt,'tick',None)
            if T0<=t<=T: newt+=nw; nl+=1
    while ev:
        t,_,kind,x=heapq.heappop(ev)
        if t>T: break
        a=max(lastt,T0)
        if t>a:
            if len(q)>=5: lock_t[min(int(10*locked/pool),9)]+=t-a
            hot[0]+=(t-a)*(len(q)>=5); rowsum+=(t-a)*sum(len(d['rows']) for d in dec); qsum+=(t-a)*len(q); capt+=(t-a)*sum(len(d['rows'])>=cap for d in dec)/ndec
        lastt=t
        if kind=='arr': R[x]['ta']=t-boot; q.append(x); try_launch(t)
        elif kind=='tick': try_launch(t)
        elif kind=='ret':
            fl.remove(min(fl))
            for i,_,_,last in x:
                if last: push(t+hold,'rel',i); push(t+hand,'dst',i)
            try_launch(t)
        elif kind=='rel': locked-=R[x]['p']; nrun-=1; try_launch(t)
        elif kind=='dst':
            c=R[x]['conv']
            if c not in home: j=min(range(ndec),key=lambda z:len(dec[z]['rows'])+len(dec[z]['wait'])); home[c]=j
            j=home[c]; d=dec[j]; dadv(d,t)
            if len(d['rows'])<cap: d['rows'][x]=R[x]['o']; ttft.append(t-R[x]['ta']) if t>=T0 else None; dsched(j,t)
            else: d['wait'].append(x)
        elif kind=='dend':
            j,v,i=x; d=dec[j]
            if v!=d['ver']: continue
            dadv(d,t); d['rows'].pop(i); done+=t>=T0
            for c in kids[i]: push(t+R[c]['gap']+boot,'arr',c)
            if d['wait']: w=d['wait'].pop(0); d['rows'][w]=R[w]['o']; ttft.append(t-R[w]['ta']) if t>=T0 else None
            dsched(j,t)
    W=T-T0
    return dict(rps=done/W,ttft=st.mean(ttft),q5=hot[0]/W,full=lock_t[9]/W,tok=newt/max(nl,1),rows=rowsum/W/ndec,queue=qsum/W,capped=capt/W)
if __name__=='__main__':
    names=sys.argv[1].split(','); D=[load(n) for n in names]
    ARMS=[('today, no bypass',dict(pool=2807040,hold=1.92,hand=2.2)),('today + bypass',dict(pool=2807040,hold=1.92,hand=2.2,byp=3)),
      ('+ pool 3.33M (share 0.93)',dict(pool=3330000,hold=1.92,hand=2.2,byp=3)),('+ pool 3.73M (draft weights dropped)',dict(pool=3730000,hold=1.92,hand=2.2,byp=3)),
      ('+ pool 4.15M (dropped, 0.92)',dict(pool=4150000,hold=1.92,hand=2.2,byp=3)),('+ pool 4.78M (dropped, 0.95)',dict(pool=4780000,hold=1.92,hand=2.2,byp=3)),
      ('+ pool without limit',dict(pool=10**9,hold=1.92,hand=2.2,byp=3)),('early close only',dict(pool=2807040,hold=1.92,hand=.4,byp=3)),
      ('early close + early vote',dict(pool=2807040,hold=.4,hand=.4,byp=3)),('early close, pool 4.15M',dict(pool=4150000,hold=1.92,hand=.4,byp=3)),
      ('early close + early vote, pool 4.15M',dict(pool=4150000,hold=.4,hand=.4,byp=3))]
    base=None; print('| arm | requests/s | against today + bypass | mean TTFT | 5 or more queued | of which pool over 90% locked | tokens a launch | rows a decode | decode at its cap |\n|'+'---|'*9)
    ref=[sim(R,**ARMS[1][1]) for R in D]
    for nm,kw in ARMS:
        o=[sim(R,**kw) for R in D]; g=[100*(a['rps']/b['rps']-1) for a,b in zip(o,ref)]; m=lambda k:st.mean(x[k] for x in o)
        se=st.stdev(g)/len(g)**.5 if len(g)>1 else 0
        print(f"| {nm} | {m('rps'):.2f} | {st.mean(g):+.1f}% (se {se:.1f}) | {m('ttft'):.1f} s | {m('q5'):.0%} | {m('full'):.0%} | {m('tok'):,.0f} | {m('rows'):.1f} | {m('capped'):.0%} |")
