"""attr.py <pkl> <plane> <t0_ms> <t1_ms> [mode]: ops of one forward. mode=seq prints one layer's op sequence, mode=fam the family table."""
import pickle,re,collections,sys
d=pickle.load(open(sys.argv[1],'rb')); pl=d[sys.argv[2]]; t0,t1=float(sys.argv[3]),float(sys.argv[4]); mode=sys.argv[5] if len(sys.argv)>5 else 'fam'
ops=sorted((o/1e9,du/1e9,n) for n,o,du in pl[('XLA Ops',3)][1] if t0<=o/1e9<t1)
aops=sorted((o/1e9,du/1e9,n) for n,o,du in pl[('Async XLA Ops',4)][1] if t0<=o/1e9<t1)
if mode=='seq':
    # layer boundaries: gmm silu ops
    for a,du,n in ops:
        if du>=float(sys.argv[6]) if len(sys.argv)>6 else 0.05: print('%9.3f %7.3f %s'%(a-t0,du,n[:110]))
elif mode=='async':
    c=collections.Counter(); k=collections.Counter()
    for a,du,n in aops: f=re.sub(r'\d+','#',n)[:70]; c[f]+=du; k[f]+=1
    for f,v in c.most_common(15): print('%8.2f ms n=%4d %s'%(v,k[f],f))
    for a,du,n in sorted(aops,key=lambda x:-x[1])[:12]: print('   %9.3f %8.3f %s'%(a-t0,du,n[:100]))
else:
    c=collections.Counter(); k=collections.Counter()
    for a,du,n in ops: f=re.sub(r'\.\d+$','',n); c[f]+=du; k[f]+=1
    for f,v in c.most_common(60): print('%8.3f ms n=%4d %s'%(v,k[f],f[:100]))
