"""poollanes.py <run>,<run>[,...]: what more lanes, a larger KV pool and a shorter hold give the PP prefill (1P:2D, cap 16), with the queueing model of poolqueue.py.
Start it in the folder that holds <run>.jsonl (per-request files of runs at 80 lanes, at least two). *Estimates*: they rank changes, they do not promise sizes.
Extra lanes are whole chains of requests taken evenly from the next run in the list. More lanes find less in the cache, so the last columns repeat an arm with
15% and 30% more new tokens in every request. Every gain is against today's settings at 80 lanes of the same run, mean over the runs. Two stage times are used,
as measured (x1) and 10% shorter (x0.9), because the control lands 6% under the measured rate with the first and nearer to it with the second.
Windows: 60 to 600 s of the replay, and 0 to 900 s for the arms at 80 lanes (there the recorded turns run out, so a gain reads too small)."""
import copy,statistics as st,sys
import poolqueue as pq
TODAY=dict(pool=2807040,hold=1.92,hand=2.2)
ARMS=[('today',{}),('early close',dict(hand=.4)),('early close, early vote',dict(hand=.4,hold=.4)),('pool 4.15M',dict(pool=4150000)),('pool 4.15M, early close',dict(pool=4150000,hand=.4)),
      ('pool 4.15M, early close, early vote',dict(pool=4150000,hand=.4,hold=.4))]
def more(A,B,extra):
    """run A plus <extra> lanes of run B"""
    R=[copy.copy(r) for r in A]; root={}; ch={}
    for r in B: root[r['i']]=r['i'] if r['pred'] is None else root[r['pred']]; ch.setdefault(root[r['i']],[]).append(r)
    ch=list(ch.values()); new={}
    for v in (ch[int(i*len(ch)/extra)] for i in range(extra)):
        for r in v:
            q=copy.copy(r); q['i']=new[r['i']]=len(R); q['pred']=None if r['pred'] is None else new[r['pred']]; q['conv']='x'+q['conv']; R.append(q)
    return R
def heavier(R,k): return R if k==1 else [{**r,'n':min(int(r['n']*k),r['p'])} for r in R]
def main():
    names=sys.argv[1].split(','); D=[pq.load(n) for n in names]; N=len(D); step=pq.STEP
    if N<2: sys.exit('two runs or more: the extra lanes come from the next run')
    real=lambda a,b: st.mean(sum(a<=r['e']<=b for r in R)/(b-a) for R in D)
    print(f'measured requests/s: {real(60,600):.2f} (60 to 600 s), {real(0,900):.2f} (0 to 900 s)')
    def gain(L,ref,**kw): g=[100*(pq.sim(R,**{**TODAY,**kw})['rps']/b-1) for R,b in zip(L,ref)]; return f'{st.mean(g):+.1f}% (se {st.stdev(g)/N**.5:.1f})'
    for f in (1.,.9):
        pq.STEP=lambda rows,x,f=f: f*step(rows,x)
        ref=[pq.sim(R,**TODAY)['rps'] for R in D]; full=dict(T0=0.,T=900.); ref9=[pq.sim(R,**TODAY,**full)['rps'] for R in D]
        print(f'\nstage time x{f:g}; model of today: {st.mean(ref):.2f} and {st.mean(ref9):.2f} requests/s\n| arm | 80 lanes | 80 lanes, 0 to 900 s | 96 lanes | 96, +15% new tokens | 96, +30% | 120 lanes | 120, +30% |\n|'+'---|'*8)
        lanes={e:[more(D[i],D[(i+1)%N],e) for i in range(N)] for e in (16,40)}
        for nm,kw in ARMS:
            c=[gain(D,ref,**kw),gain(D,ref9,**kw,**full)]+[gain([heavier(R,k) for R in lanes[e]],ref,**kw) for e,k in ((16,1),(16,1.15),(16,1.3),(40,1),(40,1.3))]
            print(f'| {nm} | '+' | '.join(c)+' |',flush=True)
        print('| third decode | '+gain(D,ref,ndec=3)+' | '+gain(D,ref9,ndec=3,**full)+' | | | | | |',flush=True)
if __name__=='__main__': main()
