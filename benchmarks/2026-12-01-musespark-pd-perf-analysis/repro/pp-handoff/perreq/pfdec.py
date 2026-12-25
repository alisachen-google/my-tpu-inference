"""pfdec.py <diag-prefill.txt.gz> <diag-decode.txt.gz> <HH:MM:SS start> <HH:MM:SS end> <cap>: what the prefill is doing
in each state of the decode. For device busy time use devbusy.py: the batch line's input rate includes the idle
time between batches."""
import gzip, re, sys, collections
pf, df, a, b, cap = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
A, B = sec(a), sec(b)
rp = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)[^\]]*\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+).*?#queue-req: (\d+), #pending-token: (\d+), #bootstrap-req: (\d+), #inflight-req: (\d+).*?input throughput \(token/s\): ([\d.]+)')
rd = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)[^\]]*\] Decode batch, #running-req: (\d+).*?#prealloc-req: (\d+), #transfer-req: (\d+).*?#queue-req: (\d+)')
P = collections.defaultdict(lambda: [0.0, 0, 0, 0, 0, 0, 0, 0])  # busy, batches, seqs, newtok, single full chunks, queue max, bootstrap max, inflight max
for line in gzip.open(pf, 'rt', errors='replace'):
    m = rp.match(line)
    if not m: continue
    t = sec(m.group(1))
    if not (A <= t <= B): continue
    nseq, new, cached, q, pend, boot, infl, rate = int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6)), int(m.group(7)), int(m.group(8)), float(m.group(9))
    v = P[t]; v[0] += new / rate if rate > 0 else 0; v[1] += 1; v[2] += nseq; v[3] += new; v[4] += (nseq == 1 and new >= 8000)
    v[5] = max(v[5], q); v[6] = max(v[6], boot); v[7] = max(v[7], infl)
D = {}
for line in gzip.open(df, 'rt', errors='replace'):
    m = rd.match(line)
    if m and A <= sec(m.group(1)) <= B: D.setdefault(sec(m.group(1)), []).append(tuple(int(m.group(i)) for i in (2, 3, 4, 5)))
S = collections.defaultdict(lambda: [0, 0.0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0])  # secs, busy, batches, seqs, newtok, single, q, boot, infl, transfer
last = None; last_t = None
for t in range(A, B + 1):
    if t in D:
        v = D[t]; n = len(v); last = (sum(q[0] for q in v) / n, max(q[1] for q in v), max(q[2] for q in v), max(q[3] for q in v)); last_t = t
    if last is None: continue
    r, p, x, q = last
    if t - last_t > 5: r = 0
    if r >= cap - 0.5: k = "at cap"
    elif p > 0: k = "below cap, requests waiting for pre-allocation"
    elif x > 0: k = "below cap, transfers in flight, none waiting"
    else: k = "below cap, nothing on the way"
    s = S[k]; s[0] += 1; s[9] += x
    if t in P:
        v = P[t]; s[1] += min(v[0], 1.0); s[2] += v[1]; s[3] += v[2]; s[4] += v[3]; s[5] += v[4]; s[6] += v[5]; s[7] += v[6]; s[8] += v[7]
tot = sum(s[0] for s in S.values())
print("| Decode state | Share of the phase | Prefill batches per second | Sequences per batch | New tokens per batch | Batches that are one full chunk of one prompt | Prefill queue (mean of per-second max) | Prefill bootstrap queue | Decode transfers in flight |")
print("|---|---|---|---|---|---|---|---|---|")
for k, s in S.items():
    n = s[0]; bt = max(s[2], 1)
    print(f"| {k} | {n/tot*100:.1f}% | {s[2]/n:.2f} | {s[3]/bt:.2f} | {s[4]/bt:.0f} | {s[5]/bt*100:.0f}% | {s[6]/n:.1f} | {s[7]/n:.1f} | {s[9]/n:.1f} |")
print("device busy time: devbusy.py (the batch line's input rate includes the idle time between batches, so it gives no busy time)")
