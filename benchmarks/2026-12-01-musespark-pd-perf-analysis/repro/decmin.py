"""decmin.py <diag-decode.txt.gz> <HH:MM:SS start> [minutes per row=2]: per interval of a decode log, the mean of the
`Decode batch` line fields (running requests, waiting for pre-allocation, in transfer, long transfers, pre-allocated
pool usage, output tok/s) and the number of lines, to see how a run develops while it is still going."""
import gzip, re, sys
f, a = sys.argv[1], sys.argv[2]; step = int(sys.argv[3]) * 60 if len(sys.argv) > 3 else 120
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
A = sec(a)
rx = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)[^\]]*\] Decode batch, #running-req: (\d+).*?pre-allocated usage: ([\d.]+), #prealloc-req: (\d+), #transfer-req: (\d+)(?:, #long-transfer-req: (\d+))?(?:, #outlasted-transfer-req: (\d+))?.*?gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)')
rows = {}
for line in gzip.open(f, 'rt', errors='replace'):
    m = rx.match(line)
    if not m: continue
    t = sec(m.group(1))
    if t < A: continue
    k = (t - A) // step
    x = int(m.group(5)); lg = int(m.group(6)) if m.group(6) is not None else x
    rows.setdefault(k, []).append((int(m.group(2)), float(m.group(3)), int(m.group(4)), x, lg, float(m.group(8)), int(m.group(9)), int(m.group(7) or 0)))
print("| Minutes | Lines | Running | Waiting for pre-allocation | In transfer (long, outlasted, short) | Pre-allocated usage | Output tok/s | Decode queue |")
print("|---|---|---|---|---|---|---|---|")
for k in sorted(rows):
    v = rows[k]; n = len(v); m = lambda i: sum(q[i] for q in v) / n
    print(f"| {k*step//60}-{(k+1)*step//60} | {n} | {m(0):.1f} | {m(2):.1f} | {m(3):.1f} ({m(4):.1f}, {m(7):.1f}, {m(3)-m(4)-m(7):.1f}) | {m(1):.2f} | {m(5):.0f} | {m(6):.1f} |")
