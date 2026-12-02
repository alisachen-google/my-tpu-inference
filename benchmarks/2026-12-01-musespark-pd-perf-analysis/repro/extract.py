"""extract.py <xplane.pb> <out.pkl>: parse the TPU:0/TPU:1/host planes (skip SparseCore TEC + counters lines) to a pickle
{plane: {(line_name, idx): (ts_ns, [(name, off_ps, dur_ps), ...])}}"""
import sys, pickle
sys.path.insert(0, '/home/alisachen_google_com/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis')
from xplane import fields, parse_plane, parse_line, varint
b = memoryview(open(sys.argv[1], 'rb').read()); out = {}
def line_name(lb):
    for f, w, v in fields(lb):
        if f in (2, 11) and w == 2 and len(v): return bytes(v).decode(errors='replace')
        if f == 4: break
    return ''
for f, w, v in fields(b):
    if f != 1: continue
    name, lines, meta = parse_plane(bytes(v))
    d = out.setdefault(name, {})
    for i, lb in enumerate(lines):
        ln0 = line_name(lb)
        if ln0.startswith('TEC') or 'counters' in ln0: continue
        ln, ts, evs = parse_line(lb)
        d[(ln, i)] = (ts, [(meta.get(m, str(m)), o, du) for m, o, du in evs])
    print(name, len(d), file=sys.stderr)
pickle.dump(out, open(sys.argv[2], 'wb'))
