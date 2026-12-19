"""pfwait.py <diag-prefill.txt.gz> <HH:MM:SS start> <HH:MM:SS end> <lanes>: from the prefill's admission lines
(Recompute diag: isl, waited, uncached, queue), how long requests waited in the prefill queue by uncached size."""
import gzip, re, sys
f, a, b, lanes = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
A, B = sec(a), sec(b)
rx = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)[^\]]*\] Recompute diag: rid=(\S+) isl=(\d+) waited=([0-9.]+)s .*?uncached=(\d+) running=(\d+) queue=(\d+)')
seen = {}
for line in gzip.open(f, 'rt', errors='replace'):
    m = rx.match(line)
    if not m or not A <= sec(m.group(1)) <= B: continue
    rid = m.group(2)
    if rid in seen: continue   # first admission of a request only (later chunks repeat the line)
    seen[rid] = (int(m.group(3)), float(m.group(4)), int(m.group(5)), int(m.group(7)))
rows = list(seen.values()); n = len(rows); win = B - A
print(f"{n} requests admitted in {win} s; lane-seconds in the window {lanes*win}")
print("| Uncached tokens at admission | Requests | Share | Wait in the prefill queue: mean | p50 | p90 | Total lane-seconds | Share of all lane time |")
print("|---|---|---|---|---|---|---|---|")
tot = 0
for lo, hi, name in [(0, 1024, "up to 1,024"), (1024, 4096, "1,025 to 4,096"), (4096, 7168, "4,097 to 7,168"), (7168, 16384, "7,169 to 16,384"), (16384, 10**9, "above 16,384 (cold or mostly cold)")]:
    w = sorted(r[1] for r in rows if lo < r[2] <= hi or (lo == 0 and r[2] == 0))
    if not w: continue
    s = sum(w); tot += s
    print(f"| {name} | {len(w)} | {len(w)/n*100:.0f}% | {s/len(w):.1f} s | {w[len(w)//2]:.1f} | {w[int(len(w)*0.9)]:.1f} | {s:,.0f} | {s/(lanes*win)*100:.1f}% |")
print(f"all: total wait {tot:,.0f} lane-seconds = {tot/(lanes*win)*100:.1f}% of lane time; uncached tokens total {sum(r[2] for r in rows)/1e6:.1f}M, of which in requests above 16,384: {sum(r[2] for r in rows if r[2]>16384)/1e6:.1f}M ({sum(1 for r in rows if r[2]>16384)} requests)")
