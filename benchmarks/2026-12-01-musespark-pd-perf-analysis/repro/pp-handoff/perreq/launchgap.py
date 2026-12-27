"""launchgap.py <run> [<run> ...]: is the PP8 prefill paced by its device or by its scheduler while the queue is long?
From the stage 0 log (stall/<run>.prefill.gz): every 'Prefill batch' line with the gap to the launch before it (its tokens / the logged input throughput), and the
device time one stage needs for the launch (16.5 ms + 10.3 us x padded tokens + 1.59e-7 ms x new x prefix tokens; the prefix comes from the 'Recompute diag' line of each
admission). In steady state a pipeline launches once a stage time. Launches are grouped by requests queued and by whether a prompt is being computed in chunks (the case in
which the chunk sharer matches every waiting request against the cache in that pass). The grouping by chunks is a guess from the log and not reliable; the gaps are."""
import gzip,re,sys,collections,statistics as st
S=lambda s:int(s[:2])*3600+int(s[3:5])*60+int(s[6:8])
B=re.compile(r'^\[\S+ (\d\d:\d\d:\d\d) PP0 .*Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), .*full token usage: ([\d.]+), .*#queue-req: (\d+), .*#inflight-req: (\d+), .*input throughput \(token/s\): ([\d.]+)')
D=re.compile(r'^\[\S+ (\d\d:\d\d:\d\d) PP0 .*Recompute diag: rid=(\S+) isl=(\d+) .*prefix=(\d+) uncached=(\d+)')
def rows(run):
    base='/mnt/disks/scratch/alisachen/ubench-muse/stall/'; a=re.search(r'timed (?:phase|window) (\S+) to (\S+)',open(base+run+'.collect.txt').read()); A=S(a[1]); out=[]; new=[]; cont=None
    for l in gzip.open(base+run+'.prefill.gz','rt',errors='ignore'):
        m=D.match(l)
        if m: new.append((int(m[4]),int(m[5]))); continue
        m=B.match(l)
        if not m: continue
        t=S(m[1])-A; seq,tok,cached,pool,q,inf,thr=int(m[2]),int(m[3]),int(m[4]),float(m[5]),int(m[6]),int(m[7]),float(m[8])
        gap=1e3*tok/thr if thr else None; left=tok; pairs=0.; was=cont is not None
        adm=new[-seq:] if seq else []; adm=[x for x in adm]; new=[]
        n_adm=len(adm); c=0
        if cont is not None:                                   # the continuing prompt takes what the admitted ones leave
            c=max(min(left-sum(min(u,left) for p,u in adm[:max(seq-1,0)]),cont[1]),0) if seq>1 or not adm else 0
            if seq==1: c=min(tok,cont[1])
            pairs+=c*cont[0]; cont=(cont[0]+c,cont[1]-c); left-=c
            if cont[1]<=0: cont=None
        for p,u in adm[:seq-(1 if was else 0)]:
            x=min(u,left); pairs+=x*p; left-=x
            if x<u: cont=(p+x,u-x)
        dev=16.5+10.3e-3*(-(-tok//1024)*1024)+1.59e-7*pairs
        out.append(dict(t=t,seq=seq,tok=tok,q=q,inf=inf,pool=pool,gap=gap,dev=dev,chunk=was,c=c))
    return out
if __name__=='__main__':
    A=[]
    for r in sys.argv[1:]: A+=[x for x in rows(r) if 60<=x['t']<=900]
    n=len(sys.argv)-1; W=840*n; med=lambda v:st.median(v) if v else 0
    print(f"{n} runs, {len(A)} launches, 60 to 900 s\n| queued | a prompt in chunks | launches | share of the time | tokens a launch | one sequence of 1,024 or fewer tokens | gap to the launch before, median / mean | device time of one stage, median / mean | gap over device time |\n|"+'---|'*9)
    for lo,hi in ((0,5),(5,15),(15,30),(30,45),(45,99)):
        for ch in (False,True):
            w=[x for x in A if lo<=x['q']<hi and x['chunk']==ch and x['gap'] and x['gap']<5000]
            if len(w)<20: continue
            g=[x['gap'] for x in w]; d=[x['dev'] for x in w]
            print(f"| {lo} to {hi-1} | {'yes' if ch else 'no'} | {len(w)} | {sum(g)/1e3/W:.0%} | {st.mean(x['tok'] for x in w):,.0f} | {sum(x['seq']==1 and x['tok']<=1024 for x in w)/len(w):.0%} | {med(g):.0f} / {st.mean(g):.0f} ms | {med(d):.0f} / {st.mean(d):.0f} ms | x{sum(g)/sum(d):.2f} |")
