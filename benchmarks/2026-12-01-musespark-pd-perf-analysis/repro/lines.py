"""lines.py <pkl>: list planes/lines with ts, first/last offset, event count."""
import sys, pickle
d = pickle.load(open(sys.argv[1], 'rb'))
for p, ls in d.items():
    print('PLANE', p)
    for (ln, i), (ts, evs) in ls.items():
        if not evs: continue
        a = min(o for _, o, _ in evs); z = max(o + du for _, o, du in evs)
        print(f"  [{i}] {ln!r} ts_ns={ts} n={len(evs)} first={a/1e9:.1f}ms last={z/1e9:.1f}ms")
