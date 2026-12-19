"""recompute.py <diag-prefill.txt.gz> <HH:MM:SS start> [bound=16384] [rank tag=TP0 EP0]: the prefill's "Recompute
diag" lines (one per admitted request above the diag threshold) from a start time. Per two minutes: requests whose
computed tokens exceed the bound (count, tokens, mean wait in the prefill's queue), those under it, and the largest
number of long requests that were in the prefill's waiting queue at the same moment (from each line's wait)."""
import gzip, re, sys, collections
f, a = sys.argv[1], sys.argv[2]; bound = int(sys.argv[3]) if len(sys.argv) > 3 else 16384
tag = sys.argv[4] if len(sys.argv) > 4 else "TP0 EP0"
A = int(a[:2]) * 3600 + int(a[3:5]) * 60 + int(a[6:8])
rx = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d):(\d\d):(\d\d) ' + re.escape(tag) + r'[^\]]*\] Recompute diag: rid=(\S+) isl=(\d+) waited=([\d.]+)s full_kv_hit=(\d+) .*?host_promised=(\d+) host_loaded=(\d+) prefix=(\d+) uncached=(\d+)')
rows = []
for line in gzip.open(f, 'rt', errors='replace'):
    m = rx.match(line)
    if not m: continue
    t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) - A
    if t < 0: continue
    rows.append((t, float(m.group(6)), int(m.group(5)), int(m.group(11)), int(m.group(7)), int(m.group(8)), int(m.group(9)), int(m.group(10))))
if not rows: sys.exit("no lines")
step = 120; end = max(r[0] for r in rows)
print("| Minutes | Long: requests | Long: tokens to compute (K) | Long: mean wait in the prefill queue (s) | Long waiting at once (max) | Short (logged): requests | Short: mean wait (s) | Lost prefix: requests |")
print("|---|---|---|---|---|---|---|---|")
for lo in range(0, end + 1, step):
    w = [r for r in rows if lo <= r[0] < lo + step]
    L = [r for r in w if r[3] > bound]; S = [r for r in w if r[3] <= bound]
    # long requests waiting in the queue at each second of the interval
    peak = 0
    for s in range(lo, lo + step):
        peak = max(peak, sum(1 for r in rows if r[3] > bound and r[0] - r[1] <= s < r[0]))
    lost = sum(1 for r in L if r[6] < 0.5 * r[2] and r[2] > 2 * bound)   # computes over half of a long prompt
    print(f"| {lo//60}-{(lo+step)//60} | {len(L)} | {sum(r[3] for r in L)/1e3:.0f} | {sum(r[1] for r in L)/max(len(L),1):.1f} | {peak} | {len(S)} | {sum(r[1] for r in S)/max(len(S),1):.1f} | {lost} |")
L = [r for r in rows if r[3] > bound]
print(f"all: long {len(L)} requests, {sum(r[3] for r in L)/1e6:.1f}M tokens to compute, mean wait {sum(r[1] for r in L)/max(len(L),1):.1f}s; smallest logged uncached {min(r[3] for r in rows)}")
