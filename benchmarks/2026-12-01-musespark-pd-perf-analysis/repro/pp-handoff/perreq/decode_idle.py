"""decode_idle.py <run> <decode|decode2> <start> <end>: idle time of the decode's first core (nothing queued on it) by length, by the program before and after, and by what surrounds it"""
import gzip,os,re,sys,collections
U=os.environ.get('UB','/mnt/disks/scratch/alisachen/ubench-muse')+'/'   # stall/<run>.<role>.gz: archived server logs, perreq/<run>.jsonl: client export
s=lambda x:int(x[:2])*3600+int(x[3:5])*60+int(x[6:8])
rx=re.compile(r'I\d{4} (\d\d:\d\d:\d\d)\.(\d{6})\s+\d+ \S+ \(0x0x0_TC0\)Executables(Start|Complete)(?:\(([^)]*)\))?: \S+ (\d+)')
def nm(p):
    m=re.match(r'unquant_L918_split(\d+)_fwd$',p)
    if m: return 'verify' if int(m[1])<25 else 'draft'
    for a,b in (('spec_ops_L839','sample'),('spec_ops_L267','spec267'),('dflash_L1386','dflash1386'),('dflash2_L193','dflash2'),('tt_jit_execute_force','strides'),('tt_jit_index_copy','index_copy'),('tt_jit_to_copy_as_strided','to_copy')):
        if p.startswith(a): return b
    return p
def load(run,role,a,b):
    E=[]
    for l in gzip.open(f'{U}stall/{run}.{role}.gz','rt',errors='ignore'):
        if '(0x0x0_TC0)Exec' not in l: continue
        m=rx.match(l)
        if m and a-5<=s(m[1])<b+5: E.append((s(m[1])+int(m[2])/1e6,m[3]=='Complete',m[4],int(m[5])))
    E.sort(key=lambda e:e[0]); X=[]; G=[]; pend=[]; empty=None; prev=None; wait=None
    for t,done,p,c in E:
        if not done:
            if c==1:
                pend=[t]
                if empty is not None and t>empty: wait=(empty,t,prev)
                empty=None
            else: pend.append(t)
        else:
            q=pend.pop(0) if pend else None; name=nm(p); X.append((q,t,name))
            if wait: G.append((wait[1]-wait[0],wait[0],wait[2],name)); wait=None
            prev=name
            if c==0: empty=t; pend=[]
    return X,G
if __name__=='__main__':
    run,role,t0,t1=sys.argv[1:5]; a,b=s(t0),s(t1); X,G=load(run,role,a,b); G=[g for g in G if a<=g[1]<b]; W=b-a
    tot=sum(g[0] for g in G); steps=sum(1 for x in X if x[2]=='verify' and a<=x[1]<b)
    print(f'{run} {role}: {steps} steps, idle {tot:.1f} s = {tot/W:.1%} of {W} s, {len(G)} gaps')
    B=[0,.0005,.001,.002,.005,.01,.02,.05,.1,.3,99]
    print('  by length ms: '+', '.join(f'{1e3*x:g}-{1e3*y:g}: {sum(1 for g in G if x<=g[0]<y)} = {sum(g[0] for g in G if x<=g[0]<y):.1f} s' for x,y in zip(B,B[1:])))
    c=collections.Counter(); n=collections.Counter()
    for g in G: c[g[2],g[3]]+=g[0]; n[g[2],g[3]]+=1
    for (p,q),v in c.most_common(10): print(f'  after {str(p):28s} before {q:28s} {v:6.1f} s, {n[p,q]:6d} gaps, mean {1e3*v/n[p,q]:.1f} ms')
