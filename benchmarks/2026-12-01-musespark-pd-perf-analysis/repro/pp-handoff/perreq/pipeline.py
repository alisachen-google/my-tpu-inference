"""pipeline.py <diag-prefill.txt.gz> <diag-decode.txt.gz> <HH:MM:SS start> <HH:MM:SS end> <cap>: where the requests
the decode is waiting for are, per decode state: in the prefill's bootstrap queue, in its waiting queue, in a
prefill batch, or prefilled with their KV in transfer (the prefill's #inflight-req)."""
import gzip, re, sys, collections
pf, df, a, b, cap = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
A, B = sec(a), sec(b)
rp = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)\S* TP0[^\]]*\] Prefill batch, #new-seq: (\d+),.*?#queue-req: (\d+),.*?#bootstrap-req: (\d+), #inflight-req: (\d+)')
rd = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)\S* TP0[^\]]*\] Decode batch, #running-req: (\d+).*?#prealloc-req: (\d+), #transfer-req: (\d+)')
P = {}; D = {}
for line in gzip.open(pf, 'rt', errors='replace'):
    m = rp.match(line)
    if m and A <= sec(m.group(1)) <= B: P.setdefault(sec(m.group(1)), []).append(tuple(int(m.group(i)) for i in (2, 3, 4, 5)))
for line in gzip.open(df, 'rt', errors='replace'):
    m = rd.match(line)
    if m and A <= sec(m.group(1)) <= B: D.setdefault(sec(m.group(1)), []).append(tuple(int(m.group(i)) for i in (2, 3, 4)))
S = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0, 0.0, 0]); lastd = None; ld = None; lastp = None; lp = None
for t in range(A, B + 1):
    if t in D: v = D[t]; n = len(v); lastd = (sum(q[0] for q in v) / n, max(q[1] for q in v), sum(q[2] for q in v) / n); ld = t
    if t in P: v = P[t]; n = len(v); lastp = tuple(sum(q[i] for q in v) / n for i in range(4)); lp = t
    if lastd is None: continue
    r, p, x = lastd
    if t - ld > 5: r = 0
    k = "at cap" if r >= cap - 0.5 else "below cap, requests waiting for pre-allocation" if p > 0 else "below cap, transfers in flight, none waiting" if x > 0 else "below cap, nothing on the way"
    s = S[k]; s[0] += 1; s[1] += x
    if lastp is not None and t - lp <= 5:
        s[6] += 1; s[2] += lastp[0]; s[3] += lastp[1]; s[4] += lastp[2]; s[5] += lastp[3]
tot = sum(s[0] for s in S.values())
print("| Decode state | Share of the phase | Decode: transfers in flight | Prefill: in the batch | in its waiting queue | in its bootstrap queue | prefilled, KV in transfer | Seconds with a prefill batch in the last 5 s |"); print("|---|---|---|---|---|---|---|---|")
for k, s in sorted(S.items()):
    n = max(s[6], 1); print(f"| {k} | {s[0]/tot*100:.1f}% | {s[1]/s[0]:.1f} | {s[2]/n:.2f} | {s[3]/n:.2f} | {s[4]/n:.2f} | {s[5]/n:.2f} | {s[6]/s[0]*100:.0f}% |")
