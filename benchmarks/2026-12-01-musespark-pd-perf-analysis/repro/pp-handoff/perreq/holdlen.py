"""holdlen.py <run> [<run> ...]: how long the PP8 prefill's first stage keeps a request's KV, by prompt length (stage 0 log, timed phase).
Joins 'PP prefill row released' (launch->result, result->release) with 'Recompute diag' (prompt length) by request id. 'pool time' = prompt tokens x hold, the share of the
pool's token-seconds a group takes: what a shorter hold or a different order can free."""
import gzip,re,sys,statistics as st
S=lambda s:int(s[:2])*3600+int(s[3:5])*60+int(s[6:8])
def load(run):
    base='/mnt/disks/scratch/alisachen/ubench-muse/stall/'; a=re.search(r'timed phase (\S+) to (\S+)',open(base+run+'.collect.txt').read()); A,B=S(a[1]),S(a[2]); isl={}; out=[]
    for l in gzip.open(base+run+'.prefill.gz','rt',errors='ignore'):
        if ' PP0 ' not in l: continue
        m=re.search(r'Recompute diag: rid=(\S+) isl=(\d+) .*uncached=(\d+)',l)
        if m: isl[m[1]]=(int(m[2]),int(m[3]),S(l[12:20])-A); continue
        m=re.search(r'row released rid=(\S+) ok: launch->result ([\d.]+) ms, result->release ([\d.]+) ms, hold ([\d.]+)',l)
        if m and m[1] in isl:
            t=S(l[12:20])-A
            if 0<=t<=B-A: out.append((*isl[m[1]],float(m[2])/1e3,float(m[3])/1e3,float(m[4])/1e3,t))
    return out
if __name__=='__main__':
    A=[x for r in sys.argv[1:] for x in load(r)]; tot=sum(x[0]*x[5] for x in A)
    for lab,f in (('first 300 s (light load)',lambda x:x[6]<300),('from 300 s on',lambda x:x[6]>=300)):
        w=[x for x in A if f(x)]; W=300*(len(sys.argv)-1) if 'first' in lab else 1; print(f"\n{lab}: {len(w)} requests\n| prompt | requests | launch to result, median | result to release, median / p90 | hold, median / p90 | share of the pool time |\n|"+'---|'*6); T=sum(x[0]*x[5] for x in w)
        for a,b in ((0,50e3),(50e3,100e3),(100e3,200e3),(200e3,300e3),(300e3,500e3),(500e3,2e6)):
            v=[x for x in w if a<=x[0]<b]; q=lambda k,p: sorted(x[k] for x in v)[int(p*(len(v)-1))]
            if len(v)>4: print(f"| {a/1e3:.0f}K to {b/1e3:.0f}K | {len(v)} | {q(3,.5):.2f} s | {q(4,.5):.2f} / {q(4,.9):.2f} s | {q(5,.5):.2f} / {q(5,.9):.2f} s | {sum(x[0]*x[5] for x in v)/T:.0%} |")
        X=[(x[0]/1e5,x[4]) for x in w]; mx=st.mean(a for a,_ in X); my=st.mean(b for _,b in X); s=sum((a-mx)*(b-my) for a,b in X)/sum((a-mx)**2 for a,_ in X); print(f"result to release = {my-s*mx:.2f} s + {s:.2f} s x 100K tokens of prompt (least squares)")
