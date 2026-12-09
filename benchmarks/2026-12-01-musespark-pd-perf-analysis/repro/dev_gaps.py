"""gaps.py <exe one-device file> <iter_big.txt> [WIN]: what the scheduler thread (rank 0) is doing while its device is idle.
Device idle gaps come from the per-device Executables log (FIFO pairing of Start/Complete); scheduler spans from SCHEDITER
lines (top-level spans in order, ending at end_ms; sub-span totals after '|')."""
import sys, collections, re, bisect
WIN = int(sys.argv[3]) if len(sys.argv) > 3 else 3600
_day = [0, None]
def tsec(s):
    """Seconds from the log's time of day; a jump back of more than 12 h is midnight (the log has no date)."""
    h, m, r = s.split(":"); t = int(h) * 3600 + int(m) * 60 + float(r)
    if _day[1] is not None and t < _day[1] - 43200: _day[0] += 86400
    _day[1] = t
    return t + _day[0]
starts = collections.deque(); prev = None; ev = []
for line in open(sys.argv[1], errors="ignore"):
    p = line.split()
    if len(p) < 2: continue
    try: t = tsec(p[0])
    except ValueError: continue
    if p[1] == "Start": starts.append(t)
    elif p[1] == "Complete" and starts:
        s = starts.popleft(); beg = max(s, prev) if prev is not None else s
        ev.append((beg, t, p[2] if len(p) > 2 else "?")); prev = t
fw = [e for e in ev if e[2].startswith("unquant_") and e[1] - e[0] > 0.05]
t1 = fw[-1][1] - 30; t0 = t1 - WIN
ev = [e for e in ev if t0 <= e[1] <= t1]
gaps = []
for a, b in zip(ev, ev[1:]):
    g = b[0] - a[1]
    if g >= 0.02: gaps.append((a[1], b[0]))
busy = sum(e[1] - e[0] for e in ev)
print(f"window {WIN} s: device busy {100 * busy / WIN:.1f}%, idle gaps of 20 ms or more: {len(gaps)}, {sum(b - a for a, b in gaps):.0f} s ({100 * sum(b - a for a, b in gaps) / WIN:.1f}%)")
# scheduler spans
spans = []  # (start, end, name)
subs = []   # (iter_start, iter_end, {sub: us})
for line in open(sys.argv[2], errors="ignore"):
    m = re.search(r"end_ms=([\d.]+) (.*)", line)
    if not m: continue
    end = float(m[1]) / 1e3 % 86400
    top, _, sub = m[2].partition("|")
    items = [(k, int(v)) for k, v in (x.split(":") for x in top.split())]
    t = end - sum(v for _, v in items) / 1e6
    it0 = t
    for k, v in items:
        if v >= 5000: spans.append((t, t + v / 1e6, k))
        t += v / 1e6
    subs.append((it0, end, {k: int(v) for k, v in (x.split(":") for x in sub.split()) if "#" not in k}))
spans.sort()
st = [s[0] for s in spans]
att = collections.Counter(); tot_gap = 0.0
for g0, g1 in gaps:
    tot_gap += g1 - g0
    i = bisect.bisect_left(st, g0) - 1
    cov = 0.0
    j = max(i, 0)
    while j < len(spans) and spans[j][0] < g1:
        s0, s1, k = spans[j]
        o = min(g1, s1) - max(g0, s0)
        if o > 0: att[k] += o; cov += o
        j += 1
    att["(short iterations / not in a long span)"] += (g1 - g0) - cov
print("device idle time by the scheduler span it falls in:")
for k, v in att.most_common(): print(f"  {k:42s} {v:8.1f} s  {100 * v / tot_gap:5.1f}% of idle, {100 * v / WIN:5.1f}% of window")
# sub-span composition of long iterations (totals over the window), and per-span totals
tot = collections.Counter(); n = 0
for a, b, d in subs:
    if t0 <= b <= t1: tot.update(d); n += 1
print(f"sub-span totals over {n} long iterations (s, share of window):")
for k, v in tot.most_common(14): print(f"  {k:10s} {v / 1e6:8.1f} s {100 * v / 1e6 / WIN:5.1f}%")
top = collections.Counter()
for s0, s1, k in spans:
    if t0 <= s1 <= t1: top[k] += s1 - s0
print("top-level spans of 5 ms or more (s, share of window):", ", ".join(f"{k} {v:.0f} s {100 * v / WIN:.1f}%" for k, v in top.most_common()))
# idle inside 'next' split by whether a forward was in flight is impossible here; instead: overlap of forwards with next spans
fo = collections.Counter()
fst = [f[0] for f in fw]
for s0, s1, k in spans:
    if not (t0 <= s1 <= t1): continue
    i = max(bisect.bisect_left(fst, s0) - 1, 0)
    while i < len(fw) and fw[i][0] < s1:
        o = min(s1, fw[i][1]) - max(s0, fw[i][0])
        if o > 0: fo[k] += o
        i += 1
print("time a forward is executing on the device during each span:", ", ".join(f"{k} {v:.0f} s ({100 * v / max(top[k], 1e-9):.0f}% of the span)" for k, v in fo.most_common()))
