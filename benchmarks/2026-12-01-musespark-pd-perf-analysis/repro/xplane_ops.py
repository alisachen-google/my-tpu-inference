"""xops.py <xplane.pb> [plane]: XLA Modules (name, calls, ms per call) and XLA Ops (ms per captured call, by op) of one plane."""
import sys, collections
sys.path.insert(0, '/home/alisachen_google_com/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis')
from xplane import fields, parse_plane, parse_line
b = memoryview(open(sys.argv[1], 'rb').read()); want = sys.argv[2] if len(sys.argv) > 2 else '/device:TPU:0'
for f, w, v in fields(b):
    if f != 1: continue
    name, lines, meta = parse_plane(bytes(v))
    if name != want: continue
    for lb in lines:
        try: ln, ts, evs = parse_line(lb)
        except Exception: continue
        if ln == 'XLA Modules':
            c = collections.defaultdict(list)
            for m, o, du in evs: c[meta.get(m, str(m))].append(du / 1e9)
            for n, d in sorted(c.items(), key=lambda x: -sum(x[1])): print(f"MODULE {n[:70]}: calls {len(d)}, ms/call {sum(d)/len(d):.3f}")
        if ln == 'XLA Ops':
            c = collections.defaultdict(list)
            for m, o, du in evs: c[meta.get(m, str(m))].append(du / 1e9)
            tot = sum(sum(d) for d in c.values())
            for n, d in sorted(c.items(), key=lambda x: -sum(x[1]))[:14]: print(f"  OP {n[:72]}: n {len(d)}, ms each {sum(d)/len(d):.3f}, share {100*sum(d)/tot:.1f}%")
        if ln == 'Async XLA Ops':
            c = collections.defaultdict(list)
            for m, o, du in evs: c[meta.get(m, str(m))].append(du / 1e9)
            for n, d in sorted(c.items(), key=lambda x: -sum(x[1]))[:4]: print(f"  ASYNC {n[:72]}: n {len(d)}, ms each {sum(d)/len(d):.3f}")
