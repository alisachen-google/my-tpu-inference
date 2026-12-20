"""stepvar.py <diag-decode.txt.gz> <HH:MM:SS start> <HH:MM:SS end> [device=0x0x0_TC0] [prefix=unquant]: the device time of
each compiled variant of a program (the megakernel step by default; one variant per request count), taken as the gap
from the previous completion on that device to its own: launches, mean, p10, p50, p90 in ms."""
import gzip, re, sys, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
dev = sys.argv[4] if len(sys.argv) > 4 else "0x0x0_TC0"; pre = sys.argv[5] if len(sys.argv) > 5 else "unquant"
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
A, B = sec(a), sec(b)
rx = re.compile(r'^I\d{4} (\d\d:\d\d:\d\d)\.(\d{6})\s+\d+ tpu_pjrt_client\.cc:\d+\] \(' + re.escape(dev) + r'\)Executables(Start|Complete)(?:\(([^)]*)\))?: [+-]{2}in_flight_computations_count_: (\d+)')
T = collections.defaultdict(list); prev = None
for line in gzip.open(f, 'rt', errors='replace'):
    if 'in_flight_computations_count_' not in line: continue
    m = rx.match(line)
    if not m: continue
    s = sec(m.group(1))
    if s < A or s > B: continue
    t = s + int(m.group(2)) / 1e6
    if m.group(3) == "Start":
        if int(m.group(5)) == 1: prev = t
        continue
    n = m.group(4) or "?"
    if prev is not None and n.startswith(pre): T[n].append(t - prev)
    prev = t
tot = sum(len(v) for v in T.values())
print("| Program variant | Launches | Share of launches | Mean (ms) | p10 | p50 | p90 |"); print("|---|---|---|---|---|---|---|")
for n, v in sorted(T.items(), key=lambda kv: int(re.search(r'split(\d+)', kv[0]).group(1)) if re.search(r'split(\d+)', kv[0]) else 0):
    v.sort(); k = len(v)
    if k < 50: continue
    print(f"| `{n}` | {k:,} | {100 * k / tot:.1f}% | {1000 * sum(v) / k:.2f} | {1000 * v[k // 10]:.2f} | {1000 * v[k // 2]:.2f} | {1000 * v[9 * k // 10]:.2f} |")
