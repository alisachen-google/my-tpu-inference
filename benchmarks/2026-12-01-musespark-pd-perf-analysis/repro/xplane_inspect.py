"""xinspect.py <xplane.pb> [name-substr]: every plane and line (name, events, time span), then per-event detail for events whose
name contains the substring: duration, gap to the previous one, stats attached to the event."""
import sys, collections
sys.path.insert(0, '/home/alisachen_google_com/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis')
from xplane import fields, parse_plane, parse_line
b = memoryview(open(sys.argv[1], 'rb').read()); sub = sys.argv[2] if len(sys.argv) > 2 else None
def line_name(lb):
    for f, w, v in fields(lb):
        if f in (2, 11) and w == 2 and len(v): return bytes(v).decode(errors='replace')
        if f == 4: break
    return ''
for f, w, v in fields(b):
    if f != 1: continue
    name, lines, meta = parse_plane(bytes(v))
    print(f"PLANE {name}: {len(lines)} lines, {len(meta)} event names")
    for i, lb in enumerate(lines):
        ln0 = line_name(lb)
        try:
            ln, ts, evs = parse_line(lb)
        except Exception as e:
            print(f"   line {i} {ln0!r}: parse error {e!r} ({len(lb)} bytes)"); continue
        if not evs: print(f"   line {i} {ln!r}: 0 events"); continue
        durs = [du for _, _, du in evs]; span = (max(o + du for _, o, du in evs) - min(o for _, o, _ in evs)) / 1e9
        c = collections.Counter(meta.get(m, str(m)) for m, _, _ in evs)
        print(f"   line {i} {ln!r}: {len(evs)} events, {len(c)} names, sum {sum(durs)/1e9:.3f} ms, span {span:.3f} ms; top: " + "; ".join(f"{n[:60]} x{k}" for n, k in c.most_common(4)))
        if sub:
            sel = sorted((o, du, meta.get(m, str(m))) for m, o, du in evs if sub in meta.get(m, str(m)))
            prev = None
            for o, du, n in sel[:12]:
                gap = '' if prev is None else f" gap {(o - prev)/1e9:.3f} ms"
                print(f"        {n[:70]} dur {du/1e9:.3f} ms{gap}"); prev = o + du
