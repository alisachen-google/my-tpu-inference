"""step_ops.py <pkl> <plane> <t0_ms> <t1_ms>: ops of one step on 'XLA Ops' (+Async) grouped by family; union coverage."""
import sys, pickle, collections, re
d = pickle.load(open(sys.argv[1], 'rb')); pl = d[sys.argv[2]]; t0, t1 = float(sys.argv[3]), float(sys.argv[4])
def fam(n):
    n = re.sub(r'\.\d+$', '', n)
    if n.startswith('RPAm'): return n
    if n.startswith('gmm_v2'): return 'gmm_v2(' + ('silu' if 'silu' in n else 'None') + ')'
    return re.sub(r'\d+', '#', n)[:40]
for (ln, i), (ts, evs) in pl.items():
    if ln not in ('XLA Ops', 'Async XLA Ops'): continue
    sel = sorted((o / 1e9, du / 1e9, n) for n, o, du in evs if t0 <= o / 1e9 < t1)
    tot = collections.Counter(); cnt = collections.Counter()
    for a, du, n in sel: tot[fam(n)] += du; cnt[fam(n)] += 1
    cov = 0; end = t0
    for a, du, n in sel:
        if a + du > end: cov += a + du - max(a, end); end = a + du
    print(f"LINE {ln}: n={len(sel)} sum={sum(tot.values()):.1f} ms union={cov:.1f} ms of {t1 - t0:.1f}")
    for k, v in tot.most_common(22): print(f"   {v:8.2f} ms n={cnt[k]:5d}  {k}")
    if ln == 'XLA Ops':
        g = [(a, du, n) for a, du, n in sel if n.startswith('RPAm')]
        for a, du, n in g: print(f"      {a:9.2f} {du:8.2f} {n}")
