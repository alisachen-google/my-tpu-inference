"""slotkinds.py <diag-decode.txt.gz> <HH:MM:SS start> <HH:MM:SS end> <cap> <transfer limit> [long transfer limit]: for a decode whose
transfer limit counts short and long transfers apart (log field #long-transfer-req). Time with requests waiting for
pre-allocation while the decode runs below its cap, split by which kind's slots were all held; and the running
slots left empty in that time. On a log without the field every transfer counts as long (the old single limit).
From fea0f99a9f the log also has #outlasted-transfer-req (transfers that gave their short slot back and hold none);
before it (60cfb40a8e) those are inside the long count. "Sum of both limits" is the cap on all transfers together."""
import gzip, re, sys
f, a, b, cap, lim = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
long_lim = int(sys.argv[6]) if len(sys.argv) > 6 else lim
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
A, B = sec(a), sec(b)
rx = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)[^\]]*\] Decode batch, #running-req: (\d+).*?#prealloc-req: (\d+), #transfer-req: (\d+)(?:, #long-transfer-req: (\d+))?(?:, #outlasted-transfer-req: (\d+))?')
by = {}
for line in gzip.open(f, 'rt', errors='replace'):
    m = rx.match(line)
    if not m: continue
    t = sec(m.group(1))
    if A <= t <= B:
        x = int(m.group(4)); lg = int(m.group(5)) if m.group(5) is not None else x
        by.setdefault(t, []).append((int(m.group(2)), int(m.group(3)), x, lg, int(m.group(6) or 0)))
tot = 0; empty_all = 0.0; sums = {"run": 0.0, "pre": 0.0, "xfer": 0.0, "long": 0.0, "out": 0.0}
cases = {"long slots full, short free": [0, 0.0], "short slots full, long free": [0, 0.0], "both full": [0, 0.0],
         "sum of both limits reached": [0, 0.0], "neither full": [0, 0.0]}
last = None; last_t = None
for t in range(A, B + 1):
    if t in by:
        v = by[t]; n = len(v)
        last = (sum(q[0] for q in v) / n, max(q[1] for q in v), max(q[2] for q in v), max(q[3] for q in v), max(q[4] for q in v)); last_t = t
    if last is None: continue
    r, p, x, lg, out = last
    if t - last_t > 5: r = 0
    tot += 1; empty_all += cap - min(r, cap)
    sums["run"] += min(r, cap); sums["pre"] += p; sums["xfer"] += x; sums["long"] += lg; sums["out"] += out
    if p > 0 and r < cap:
        lf, sf = lg >= long_lim, (x - lg - out) >= lim
        capped = long_lim != lim and x >= lim + long_lim
        k = "both full" if lf and sf else "sum of both limits reached" if capped else "long slots full, short free" if lf else "short slots full, long free" if sf else "neither full"
        cases[k][0] += 1; cases[k][1] += cap - r
print(f"window {tot} s; decode running mean {sums['run']/tot:.1f} of {cap}; waiting for pre-allocation mean {sums['pre']/tot:.1f}; "
      f"in transfer mean {sums['xfer']/tot:.1f} (long {sums['long']/tot:.1f}, outlasted {sums['out']/tot:.1f}, short {(sums['xfer']-sums['long']-sums['out'])/tot:.1f})")
print("| Requests waiting and decode below cap, with | Seconds | Share of the phase | Decode capacity empty in that time | Share of all empty running slots |")
print("|---|---|---|---|---|")
for k, (n, e) in cases.items():
    print(f"| {k} | {n} | {n/tot*100:.1f}% | {e/(cap*tot)*100:.1f}% | {e/max(empty_all,1)*100:.0f}% |")
n = sum(c[0] for c in cases.values()); e = sum(c[1] for c in cases.values())
print(f"| all | {n} | {n/tot*100:.1f}% | {e/(cap*tot)*100:.1f}% | {e/max(empty_all,1)*100:.0f}% |")
