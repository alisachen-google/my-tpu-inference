"""seg.py <pkl> <plane> <t0_ms> <t1_ms>: per-layer segments of a PP prefill forward.
Segment A = after the expert gmm of the previous layer up to the attention kernel (combine, unpooler, norms, residual,
qkv projection, attention input prep); segment B = after the attention kernel up to the expert gmm (head norm, gate and
o projections, norms, residual, router, pooler, dispatch gather). Prints family means per layer."""
import pickle,re,collections,sys
d=pickle.load(open(sys.argv[1],'rb')); pl=d[sys.argv[2]]; t0,t1=float(sys.argv[3]),float(sys.argv[4])
ops=sorted((o/1e9,du/1e9,n) for n,o,du in pl[('XLA Ops',3)][1] if t0<=o/1e9<t1)
fam=lambda n: re.sub(r'(\.\d+)+(\.clone(d)?)?(\.\d+)*(\.call-done)?(\.\d+)*$','',n) if not n.startswith(('RPAm','gmm_v2')) else n.split('-')[0]
segs=collections.defaultdict(lambda: collections.defaultdict(list)); cur='A'; acc=collections.Counter(); big=collections.defaultdict(list)
layers=0
for a,du,n in ops:
    if n.startswith('RPAm'):
        for k,v in acc.items(): segs['A'][k].append(v)
        acc=collections.Counter(); cur='B'; segs['K']['RPA '+('swa' if 'sw2048' in n else 'global')].append(du); continue
    if n.startswith('gmm_v2'):
        if 'silu' in n:
            for k,v in acc.items(): segs['B'][k].append(v)
            acc=collections.Counter(); layers+=1
        cur='A'; segs['K']['gmm '+('silu' if 'silu' in n else 'none')].append(du); continue
    f=fam(n); acc[f]+=du
    if du>=0.1: big[(cur,f)].append(du)
print('layers',layers)
for s in 'ABK':
    tot=0
    print('segment',s)
    for k,v in sorted(segs[s].items(), key=lambda kv:-sum(kv[1])):
        print('   %-34s per tick %6.2f ms   per layer %5.3f (n=%d)'%(k,sum(v),sum(v)/layers,len(v))); tot+=sum(v)
    print('   total %.2f'%tot)
print('ops >= 0.1 ms, by segment and family: count, mean ms')
for (s,f),v in sorted(big.items(), key=lambda kv:-sum(kv[1])): print('   %s %-30s n=%3d mean %.3f sum %.2f'%(s,f,len(v),sum(v)/len(v),sum(v)))
