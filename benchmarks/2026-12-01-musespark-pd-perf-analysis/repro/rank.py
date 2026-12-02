import sys,pickle,collections,re
d=pickle.load(open(sys.argv[1],'rb')); tag=sys.argv[2]
def fam(n):
    n=re.sub(r'\.\d+$','',n)
    if n.startswith('RPAm'): return 'RPAm-global' if 'sw' not in n else 'RPAm-swa'
    if n.startswith('gmm_v2'): return 'gmm_v2'
    if 'collective-permute' in n: return 'collective-permute'
    return 'other'
for pl in ('/device:TPU:0','/device:TPU:1'):
    mods=ops=None
    for (ln,i),(ts,evs) in d[pl].items():
        if ln=='XLA Modules': mods=sorted((o/1e9,du/1e9,n) for n,o,du in evs)
        if ln=='XLA Ops': ops=sorted((o/1e9,du/1e9,n) for n,o,du in evs)
    if not mods: continue
    span=max(a+b for a,b,_ in mods)-mods[0][0]
    fwd=[m for m in mods if '_fwd' in m[2] or m[2].startswith('region')]; ck=[m for m in mods if 'custom_kernel' in m[2]]
    t=collections.Counter(); c=collections.Counter()
    for a,b,n in ops:
        if any(f[0]<=a<f[0]+f[1] for f in fwd): t[fam(n)]+=b; c[fam(n)]+=1
    nf=len(fwd)
    print(f"{tag} {pl[-5:]} span={span:7.0f} fwd n={nf} avg={sum(m[1] for m in fwd)/nf:6.1f} [{min(m[1] for m in fwd):.0f}..{max(m[1] for m in fwd):.0f}] handoff n={len(ck)} avg={sum(m[1] for m in ck)/max(1,len(ck)):6.1f} [{min([m[1] for m in ck] or [0]):.0f}..{max([m[1] for m in ck] or [0]):.0f}] idle={span-sum(m[1] for m in mods):6.0f} | per-fwd ms: "+' '.join(f"{k}={v/nf:.1f}(n={c[k]/nf:.0f})" for k,v in t.most_common()))
