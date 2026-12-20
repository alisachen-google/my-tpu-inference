#!/usr/bin/env python3
"""pushdead.py <run> <start> <end>: pushes the decode refused that the prefill still counts in flight.

At each prefill sample (`push started= stored= declined=`, first rank) take the decode's latest `landing` sample at
or before it: dead = decode refusals - prefill declined (refused by the decode, its registration not yet drained on
the prefill); live = started - stored - declined - dead. The mean of each is the mean number in flight; a refused
push's mean hold time is dead-seconds over the refusals in the window.
"""
import gzip, re, sys, os, bisect
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stall")
run, lo, hi = sys.argv[1], sys.argv[2], sys.argv[3]
def sec(t): h, m, s = map(int, t.split(":")); return h * 3600 + m * 60 + s
def series(path, word):
    out = []
    with gzip.open(path, "rt", errors="replace") as f:
        for l in f:
            if "[dram-offload] " + word + " " not in l or " TP0 " not in l: continue
            m = re.match(r"\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)", l)
            if not m: continue
            out.append((sec(m.group(1)), {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)\b", l.split("[dram-offload]")[1])}))
    return out
P = series(os.path.join(S, run + ".prefill.gz"), "push"); D = series(os.path.join(S, run + ".decode.gz"), "landing")
dt = [t for t, _ in D]; REF = ("no_room", "prefix_missing", "no_host_room", "dropped")
rows = []
for t, p in P:
    if not (sec(lo) <= t <= sec(hi)): continue
    i = bisect.bisect_right(dt, t) - 1
    if i < 0: continue
    d = D[i][1]; refused = sum(d.get(k, 0) for k in REF)
    infl = p["started"] - p.get("stored", 0) - p.get("declined", 0); dead = max(0, refused - p.get("declined", 0))
    rows.append((t, infl, min(dead, infl), p["started"], p.get("declined", 0), p.get("stored", 0)))
if len(rows) < 3: sys.exit("too few samples")
n = len(rows); span = rows[-1][0] - rows[0][0]
mi = sum(r[1] for r in rows) / n; md = sum(r[2] for r in rows) / n
started = rows[-1][3] - rows[0][3]; declined = rows[-1][4] - rows[0][4]; stored = rows[-1][5] - rows[0][5]
full = sum(1 for r in rows if r[1] >= 4); alldead = sum(1 for r in rows if r[2] >= 4); dead3 = sum(1 for r in rows if r[2] >= 3)
print(f"{run}: {n} samples over {span} s; pushes started {started}, stored {stored}, declined {declined}")
print("| Measure | Value |"); print("|---|---|")
print(f"| pushes in flight on the prefill, mean (of 4) | {mi:.2f} |")
print(f"| of them refused by the decode and not yet drained, mean | {md:.2f} |")
print(f"| of them live, mean | {mi - md:.2f} |")
print(f"| time a refused push holds its place, mean (s) | {md * span / max(declined, 1):.0f} |")
print(f"| time a stored push takes, mean (s) | {(mi - md) * span / max(stored, 1):.2f} |")
print(f"| samples with all 4 places taken | {full} of {n} ({100 * full / n:.0f}%) |")
print(f"| samples with 3 or 4 places held by refused pushes | {dead3} of {n} ({100 * dead3 / n:.0f}%) |")
print(f"| samples with all 4 places held by refused pushes | {alldead} of {n} ({100 * alldead / n:.0f}%) |")
