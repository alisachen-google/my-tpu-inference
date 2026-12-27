"""ringsim.py <run>,<run>[,...] check|order|steps [lanes]: the PP8 prefill (1P:2D, cap 16) as the ring it is, driven by a run's own requests. *Estimates*.
Replaces the fixed times of poolqueue.py by the loop: the first stage has 9 slots; it launches into one slot, then waits for the result of the next one; decisions that need all
stages (hand-over, release) take a number of loop steps, so they are quick with little load and slow under load, as measured (holdlen.py: result to release 0.55 s against 2.45 s).
  stage      device time 16.5 ms + 10.3 us x padded tokens + 1.59e-7 ms x (new x prefix), plus an extra per batch on every stage: LIGHT ms with an
             empty ring, growing to EXTRA ms with a full one (host work, loads, waits between stages; both calibrated on b-ctl1..4, not explained by this model)
  step size  as sglang_tpu/pp_chunk_scheduler.py: outstanding tokens / (8 x SPREAD 2), whole 1,024s, at most 8,192; step target 182 ms; a cut chunk keeps a quarter step
  sharing    as PipelineChunkSharer: the chunk of a long prompt is cut (to 1,024 at least) for waiting requests that fit whole beside it. It does not look at the KV pool:
             with a full pool the chunk is cut and nobody joins ('fitcut' repairs that)
  pool       a request locks its prompt from admission to release; the first one in queue order that does not fit ends the admission of the pass
  arrival    BOOT loop steps until a request is in the queue (votes of all stages); a lane whose recorded turns are over goes on with a lane of another run
  order      lpf4k = longest prompt first, 4,096 tokens a later arrival (today); lpf = strict; fcfs; spf = fewest new tokens first minus a x tokens computed while waiting, room beside a
             long prompt only for requests that rank ahead of it (upstream), or with the pipeline's sharer ('sharer')
  decode     two engines, cap 16, tok/s a row by rows running (measured table of poolqueue.py)"""
import collections,heapq,math,statistics as st,sys
import poolqueue as pq
from poollanes import more
ATT=1.59e-7; LIN=lambda b:16.5+10.3e-3*b; BK=[1024*i for i in range(1,9)]; G=1024; PAGE=256
def ceilp(n): return -(-n//PAGE)*PAGE
def endless(A,B):
    """run A whose lanes go on with a lane of run B when their recorded turns are over, so that a faster arm does not run dry"""
    R=[dict(r) for r in A]; root={}; last={}
    for r in A:
        root[r['i']]=r['i'] if r['pred'] is None else root[r['pred']]; z=root[r['i']]
        if z not in last or r['e']>last[z]['e']: last[z]=r
    rb={}; ch={}
    for r in B: rb[r['i']]=r['i'] if r['pred'] is None else rb[r['pred']]; ch.setdefault(rb[r['i']],[]).append(r)
    ch=sorted((v for v in ch.values() if len(v)>4),key=lambda v:v[0]['s']); new={}
    for j,z in enumerate(last.values()):
        v=ch[j%len(ch)]; new={}
        for r in v:
            c=dict(r); c['i']=new[r['i']]=len(R); c['pred']=z['i'] if r['pred'] is None else new[r['pred']]; c['gap']=2. if r['pred'] is None else r['gap']; c['conv']=f"e{j}-"+c['conv']; R.append(c)
    return R
def chunk(prefix,rem,tok,pairs,limit,target,top=8192):                       # StepCostModel.chunk with a fixed target
    best=0; floor=top//4-tok
    for b in range(G,top+1,G):
        if b>limit: break
        room=b-tok
        if room<=0: continue
        spare=target-LIN(b)-ATT*pairs
        if spare<0: continue
        fit=min(rem,room)
        if ATT*(fit*prefix+fit*fit/2)>spare: fit=min(fit,int(-prefix+math.sqrt(prefix*prefix+2*spare/ATT)))
        if fit<rem: fit=min(max(fit,floor),rem,room)
        if fit<rem: t=tok+fit; fit=t-t%G-tok
        best=max(best,fit)
    return best
def sim(R,pool=2807040,extra=100.,light=20.,speed=1.,hand=(9,.1),rel=10,order='lpf4k',a=0.,share='sharer',fitcut=False,byp=0,match=0.,target=182.,ndec=2,cap=16,boot=4,spread=2.,top=8192,T=900.,raw=False,cuts=(60.,300.,900.),idle=.045,ov=.02,runmax=32,ring=9):
    kids=collections.defaultdict(list); ev=[]; k=0
    def push(t,kind,x):
        nonlocal k; k+=1; heapq.heappush(ev,(t,k,kind,x))
    for r in R:
        if r['pred'] is None: push(r['gap'],'arr',r['i'])
        else: kids[r['pred']].append(r['i'])
    q=[]; run=None; locked=0; nrun=0; proc=0; at={}; pa={}; sn={}; skips=collections.Counter(); arrivals=0
    stage=[0.]*8; slots=[None]*ring; due=collections.defaultdict(list); home={}; dec=[dict(rows={},t=0.,wait=[],ver=0) for _ in range(ndec)]
    L=[]; ttft=[]; fin=[]; trace=[]; holds=[]; launched={}; n=0; t=0.; busyloops=0
    def rank(i,left=None):
        if order=='lpf4k': return 4096*sn[i]-R[i]['p']
        if order=='lpf': return -R[i]['p']
        if order=='fcfs': return sn[i]
        return (R[i]['n'] if left is None else left)-a*(proc-pa[i])
    def dadv(d,t):
        m=len(d['rows'])
        if m:
            s=(t-d['t'])*pq.rate(m)
            for i in d['rows']: d['rows'][i]-=s
        d['t']=t
    def dsched(j,t):
        d=dec[j]; d['ver']+=1
        if d['rows']: i=min(d['rows'],key=d['rows'].get); push(t+max(d['rows'][i],0)/pq.rate(len(d['rows'])),'dend',(j,d['ver'],i))
    fits=lambda i: (locked+R[i]['p']<=pool or locked==0) and nrun<runmax
    def form():
        nonlocal run,locked,nrun
        q.sort(key=rank); pend=sum(R[i]['n'] for i in q)+(run[1] if run else 0)+sum(x[1] for s in slots if s for x in s[1])
        limit=top if pend>=8*top else min(top,max(1024,math.ceil(pend/(8*spread*G))*G)); b=[]; tok=0; pairs=0.; alone_cut=False
        if byp and q and run is None and not fits(q[0]):              # queue-head bypass
            h=q[0]
            if skips[h]<byp:
                for j in q[1:17]:
                    if fits(j) and R[j]['p']<=.25*R[h]['p']: q.remove(j); q.insert(0,j); skips[h]+=1; break
        def take(i,x):
            nonlocal locked,nrun,tok,pairs
            q.remove(i); locked+=R[i]['p']; nrun+=1; pre=R[i]['p']-R[i]['n']; b.append((i,x,pre,x==R[i]['n'])); tok+=x; pairs+=x*pre+x*x/2
        if run is not None:
            i,rem=run; pre=R[i]['p']-rem; alone=chunk(pre,rem,0,0.,limit,target,top) or min(rem,G); x=alone; join=[]
            if share=='sharer' and alone>G:
                def joined(c,cand):
                    tk,pr,room=c,c*pre+c*c/2,top-c; out=[]; lk,nr=locked,nrun
                    for j in cand:
                        w=R[j]['n']; ca=R[j]['p']-w
                        if ceilp(w)>room or chunk(ca,w,tk,pr,limit,target,top)<w: continue
                        if fitcut:
                            if lk+R[j]['p']>pool or nr>=runmax: break
                            lk+=R[j]['p']; nr+=1
                        out.append(j); room-=ceilp(w); tk+=w; pr+=w*ca+w*w/2
                    return out
                join=joined(G,[j for j in q[:128] if R[j]['n']<rem])
                if join:
                    for c in sorted({alone,*range(G,alone,G)},reverse=True):
                        if c==G or joined(c,join)==join: x=c; break
            elif share=='own':
                me=rank(i,rem); res=0
                for j in q:
                    c=ceilp(R[j]['n'])
                    if rank(j)>=me or res+c>top-PAGE: break
                    if not fits(j): break
                    res+=c; join.append(j)
                x=min(alone,(top-res)//PAGE*PAGE)
            b.append((i,x,pre,x>=rem)); tok=x; pairs=x*pre+x*x/2; run=(i,rem-x) if x<rem else None
            if run is not None:
                for j in join:
                    if not fits(j): break
                    if chunk(R[j]['p']-R[j]['n'],R[j]['n'],tok,pairs,limit,target,top)<R[j]['n']: break
                    take(j,R[j]['n'])
                return b,(len(b)==1 and x<alone)
        for i in list(q):
            if not fits(i) or len(b)>=16: break
            w=R[i]['n']; ca=R[i]['p']-w; c=chunk(ca,w,tok,pairs,limit,target,top)
            if c<=0:
                if b: break
                c=min(w,G)
            take(i,c)
            if c<w: run=(i,w-c); break
        return b,False
    def events(until):
        nonlocal nrun,locked,arrivals
        while ev and ev[0][0]<=until:
            t,_,kind,x=heapq.heappop(ev)
            if kind=='arr': at[x]=t; due[n+boot].append(('in',x))
            elif kind=='dst':
                c=R[x]['conv']
                if c not in home: home[c]=min(range(ndec),key=lambda z:len(dec[z]['rows'])+len(dec[z]['wait']))
                j=home[c]; d=dec[j]; dadv(d,t)
                if len(d['rows'])<cap: d['rows'][x]=R[x]['o']; dsched(j,t); ttft.append((t,t-at[x]))
                else: d['wait'].append(x)
            else:
                j,v,i=x; d=dec[j]
                if v!=d['ver']: continue
                dadv(d,t); d['rows'].pop(i); fin.append((t,R[i]['p']+R[i]['o']))
                for c in kids[i]: push(t+R[c]['gap'],'arr',c)
                if d['wait']: w=d['wait'].pop(0); d['rows'][w]=R[w]['o']; ttft.append((t,t-at[w]))
                dsched(j,t)
    while t<T:
        events(t)
        for kind,i in due.pop(n,()):
            if kind=='in': pa[i]=proc; sn[i]=arrivals; arrivals+=1; q.append(i)
            elif kind=='rel': locked-=R[i]['p']; nrun-=1; holds.append((t,t-launched[i]))
            else: push(t+hand[1],'dst',i)
        nq=len(q); lk=locked/pool; wasrun=run is not None; b,cut=form(); i=n%ring
        late=match*nq if (wasrun and share=='sharer') or order=='spf' and match else 0.
        if b:
            nw=sum(x[1] for x in b); proc+=nw; pad=-(-nw//G)*G; s=(speed*(LIN(pad)+ATT*sum(x[1]*x[2]+x[1]**2/2 for x in b))+light+(extra-light)*min(sum(z is not None for z in slots),7)/7)/1e3; f=t+late
            for z in range(8): f=max(f,stage[z])+max(s,late); stage[z]=f
            slots[i]=(f,b)
            for x in b:
                if x[3]: launched[x[0]]=t
        j=(n+1)%ring; t2=t+(ov if b else idle)+late
        if slots[j]:
            t2=max(t2,slots[j][0]); r=slots[j][1]; slots[j]=None
            for x in r:
                if x[3]: due[n+1+rel].append(('rel',x[0])); due[n+1+hand[0]].append(('dst',x[0]))
        trace.append((t,t2-t,nq,lk,sum(x[1] for x in b),len(b),wasrun,cut)); t=t2; n+=1
    if raw: return trace
    out={}
    for a0,b0 in [*zip(cuts,cuts[1:])]+([(cuts[0],cuts[-1])] if len(cuts)>2 else []):
        W=b0-a0; w=[x for x in trace if a0<=x[0]<b0]; l=[x for x in w if x[4]]; h=[x for x in l if x[2]>=5]; tt=sorted(d for s,d in ttft if a0<=s<b0); ho=[d for s,d in holds if a0<=s<b0] or [0]
        out[a0,b0]=dict(rps=sum(a0<=s<b0 for s,_ in fin)/W,tps=sum(p for s,p in fin if a0<=s<b0)/W,ttft=st.mean(tt),p90=tt[int(.9*(len(tt)-1))],mx=tt[-1],launches=len(l)/W,tok=st.mean(x[4] for x in l),
          seq=st.mean(x[5] for x in l),q=sum(x[1]*x[2] for x in w)/W,q5=sum(x[1] for x in w if x[2]>=5)/W,pool=sum(x[1]*x[3] for x in w)/W,gap=1e3*st.median([x[1] for x in h] or [0]),hold=st.median(ho),cut=sum(x[7] for x in h)/max(len(h),1),new=sum(x[4] for x in l)/W)
    return out
COL=[('requests/s','rps','{:.2f}',1),('tokens/s','tps','{:.0f}K',1e3),('new tokens/s','new','{:.1f}K',1e3),('TTFT mean','ttft','{:.1f}',1),('p90','p90','{:.0f}',1),('longest','mx','{:.0f} s',1),('launches/s','launches','{:.2f}',1),('tokens a launch','tok','{:,.0f}',1),
  ('sequences','seq','{:.2f}',1),('queue','q','{:.1f}',1),('5+ queued','q5','{:.0%}',1),('pool locked','pool','{:.0%}',1),('step with 5+ queued','gap','{:.0f} ms',1),('hold','hold','{:.1f} s',1),('cut, nobody joined','cut','{:.0%}',1)]
def line(nm,o,win): return f"| {nm} | "+' | '.join(f.format(st.mean(x[win][k] for x in o)/d) for _,k,f,d in COL)+' |'
NOW={}; EV=dict(hand=(1,.3),rel=2); BIG=dict(pool=4150000)
SPF=lambda a,**k: dict(order='spf',a=a,share='own',**k)
ORDERS=[('longest first, 4,096 a later arrival (today)',{}),('chunk cut only for requests that fit the pool',dict(fitcut=True)),('strict longest first',dict(order='lpf')),('first come',dict(order='fcfs')),
  ('shortest prefill first, a=0',SPF(0.)),('a=0.01',SPF(.01)),('a=0.02',SPF(.02)),('a=0.05',SPF(.05)),('a=0.1',SPF(.1)),('a=0.2',SPF(.2)),
  ('a=0.02, the sharer of the pipeline, fitting requests only',dict(order='spf',a=.02,fitcut=True)),('a=0.05, the same',dict(order='spf',a=.05,fitcut=True)),('a=0.02, bypass 3',SPF(.02,byp=3)),('today, bypass 3',dict(byp=3))]
STEPS=[('today',NOW),('chunk cut fixed',dict(fitcut=True)),('early close, early vote',EV),('pool 4.15M',BIG),('pool, early close, early vote',{**BIG,**EV}),('all, chunk cut fixed',{**BIG,**EV,'fitcut':True}),
  ('shortest first a=0.02',SPF(.02)),('all, shortest first a=0.02',{**BIG,**EV,**SPF(.02)}),('all, shortest first a=0.05',{**BIG,**EV,**SPF(.05)}),('half the extra time under load',dict(extra=60.)),('all, shortest first a=0.02, half the extra time',{**BIG,**EV,**SPF(.02),'extra':60.})]
SIZE=[('today: 8,192 tokens, 182 ms',{}),('8,192, target 300 ms',dict(target=300.)),('12,288, target 300 ms',dict(top=12288,target=300.)),('16,384, target 300 ms',dict(top=16384,target=300.)),('16,384, target 400 ms',dict(top=16384,target=400.)),
  ('all steps, 8,192, 182 ms',{**BIG,**EV,'fitcut':True}),('all steps, 8,192, 300 ms',{**BIG,**EV,'fitcut':True,'target':300.}),('all steps, 12,288, 300 ms',{**BIG,**EV,'fitcut':True,'top':12288,'target':300.}),('all steps, 16,384, 300 ms',{**BIG,**EV,'fitcut':True,'top':16384,'target':300.}),('all steps, 16,384, 400 ms',{**BIG,**EV,'fitcut':True,'top':16384,'target':400.})]
RL=dict(extra=76.); C={**RL,'fitcut':True}      # results passed on at once: relaysim.py has the measured batches launch 21 ms (7.4%) closer together, 24 ms less a batch and stage here
RELAYS=[('today',NOW),('results passed on at once',RL),('c: that and the chunk cut fixed',C),('mv: pool 4.15M, early close, early vote',{**BIG,**EV}),('mvc',{**BIG,**EV,**C}),('mvc, 10 slots',{**BIG,**EV,**C,'ring':10}),('mvc, 11 slots',{**BIG,**EV,**C,'ring':11}),('c, 10 slots',{**C,'ring':10}),('today, 10 slots',dict(ring=10))]
def main():
    names=sys.argv[1].split(','); D=[pq.load(n) for n in names]; what=sys.argv[2]; N=len(D)
    if what=='check':
        for win in ((60.,300.),(300.,900.)):
            print(f'\n**{win[0]:.0f} to {win[1]:.0f} s**\n\n| model | '+' | '.join(c[0] for c in COL)+' |\n|'+'---|'*(len(COL)+1))
            for e in ([tuple(float(y) for y in x.split('/')) for x in sys.argv[3].split(',')] if len(sys.argv)>3 else ((20.,100.),)): print(line(f'extra {e[0]:.0f} to {e[1]:.0f} ms',[sim(R,light=e[0],extra=e[1]) for R in D],win),flush=True)
        return
    if what=='known':                                                # experiments with a measured result, none used for the calibration
        print('| experiment | measured (four pairs each) | model, recorded lanes | model, endless lanes |\n|---|---|---|---|')
        for nm,m,ref,kw,k in (('chunk spread 1 instead of 2','-3.1% (se 2.0) requests/s',{},dict(spread=1.),1.),('9% fewer new tokens a request (recall time)','+3.1% (se 1.1)',{},{},.91),('queue bypass, 3 skips','+2.0%',{},dict(byp=3),1.)):
            c=[]
            for go in (lambda A,B:A,endless):
                E=[go(D[i],D[(i+1)%N]) for i in range(N)]; g=[]
                for R in E: a=sim(R,**ref)[60.,900.]; b=sim(R if k==1 else [{**r,'n':max(int(r['n']*k),1)} for r in R],**kw)[60.,900.]; g.append(100*(b['rps']/a['rps']-1))
                c.append(f'{st.mean(g):+.1f}% (se {st.stdev(g)/N**.5:.1f})')
            print(f'| {nm} | {m} | '+' | '.join(c)+' |',flush=True)
        return
    L=int(sys.argv[3]) if len(sys.argv)>3 else 80; arms={'order':ORDERS,'steps':STEPS,'size':SIZE,'relay':RELAYS}[what]; base=next((v for k,v in {'ev':EV,'big':BIG,'all':{**BIG,**EV}}.items() if k in sys.argv[4:]),NOW)
    go=(lambda A,B:A) if 'recorded' in sys.argv else endless; Rs=[go(more(D[i],D[(i+1)%N],L-80) if L>80 else D[i],D[(i+2)%N]) for i in range(N)]; D=[go(D[i],D[(i+2)%N]) for i in range(N)]; win=(60.,900.)
    print(f'{L} lanes, 60 to 900 s; gains against the first row'+(' at 80 lanes' if what!='order' else '')+f'\n\n| arm | requests/s | gain | tokens/s | gain | TTFT mean / p90 / longest | rows of steps: tokens, sequences | step with 5+ queued | hold | pool locked | queue |\n|'+'---|'*11); ref=None
    for nm,kw in arms:
        o=[sim(R,**{**base,**kw})[win] for R in Rs]
        if ref is None: ref=o if what=='order' or L==80 else [sim(R)[win] for R in D]
        g=lambda k:[100*(x[k]/y[k]-1) for x,y in zip(o,ref)]; m=lambda k:st.mean(x[k] for x in o); se=lambda k:st.stdev(g(k))/N**.5 if N>1 else 0
        print(f"| {nm} | {m('rps'):.2f} | {st.mean(g('rps')):+.1f}% (se {se('rps'):.1f}) | {m('tps')/1e3:.0f}K | {st.mean(g('tps')):+.1f}% (se {se('tps'):.1f}) | {m('ttft'):.1f} / {m('p90'):.0f} / {m('mx'):.0f} s | {m('tok'):,.0f}, {m('seq'):.2f} | {m('gap'):.0f} ms | {m('hold'):.1f} s | {m('pool'):.0%} | {m('q'):.1f} |",flush=True)
if __name__=='__main__': main()
