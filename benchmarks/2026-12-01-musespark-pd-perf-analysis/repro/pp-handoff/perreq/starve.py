"""starve.py <diag-prefill.txt.gz> <diag-decode.txt.gz> <HH:MM:SS start> <HH:MM:SS end> [cap]: over the window,
(1) the prefill's multi-chunk runs (consecutive single-sequence batches of a full chunk) and the queue behind them,
(2) the decode's running count per second, inside and outside those runs."""
import gzip, re, sys, collections
pf, df, a, b = sys.argv[1:5]; cap = int(sys.argv[5]) if len(sys.argv) > 5 else 16
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
A, B = sec(a), sec(b)
rp = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)[^\]]*\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+).*?#queue-req: (\d+)')
rd = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)[^\]]*\] Decode batch, #running-req: (\d+)')
pb = []
for line in gzip.open(pf, 'rt', errors='replace'):
    m = rp.match(line)
    if m and A <= sec(m.group(1)) <= B: pb.append((sec(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))))
run = collections.defaultdict(list)
for line in gzip.open(df, 'rt', errors='replace'):
    m = rd.match(line)
    if m and A <= sec(m.group(1)) <= B: run[sec(m.group(1))].append(int(m.group(2)))
# multi-chunk runs: >= 3 consecutive batches with one sequence and a full chunk
runs = []; cur = []
for t, nseq, new, cached, q in pb:
    if nseq == 1 and new >= 8000: cur.append((t, q))
    else:
        if len(cur) >= 3: runs.append(cur)
        cur = []
if len(cur) >= 3: runs.append(cur)
mono = set()
for r in runs:
    for t in range(r[0][0], r[-1][0] + 1): mono.add(t)
tot = B - A + 1
def stats(secs):
    secs = list(secs); n = len(secs)
    if not n: return "none"
    vals = [(sum(run[t]) / len(run[t])) if run.get(t) else 0.0 for t in secs]
    idle = sum(1 for t in secs if not run.get(t))
    return f"{n} s ({n/tot*100:.1f}% of the window): decode running mean {sum(vals)/n:.1f} of {cap}, seconds with no decode step {idle} ({idle/n*100:.0f}%), seconds at 4 or fewer running {sum(1 for v in vals if v <= 4)/n*100:.0f}%"
print(f"window {a} to {b}: {tot} s, {len(pb)} prefill batches")
print(f"multi-chunk runs: {len(runs)}; chunks each: {sorted((len(r) for r in runs), reverse=True)[:12]}; seconds each: {sorted((r[-1][0]-r[0][0]+1 for r in runs), reverse=True)[:12]}")
print(f"queue behind them, mean: {sum(q for r in runs for _, q in r)/max(1,sum(len(r) for r in runs)):.1f}")
print("inside multi-chunk runs: ", stats(sorted(mono)))
print("outside:                 ", stats(t for t in range(A, B + 1) if t not in mono))
allv = [(sum(run[t]) / len(run[t])) if run.get(t) else 0.0 for t in range(A, B + 1)]
out = [(sum(run[t]) / len(run[t])) if run.get(t) else 0.0 for t in range(A, B + 1) if t not in mono]
ins = [(sum(run[t]) / len(run[t])) if run.get(t) else 0.0 for t in sorted(mono)]
if out and ins:
    lost = sum((sum(out) / len(out)) - v for v in ins)
    print(f"decode sequence-seconds below the outside mean during the runs: {lost:.0f} = {lost/sum(allv)*100:.1f}% of the window's total")
