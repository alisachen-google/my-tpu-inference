"""decout.py <diag-decode.txt.gz> <HH:MM:SS start> <HH:MM:SS end> <cap>: the decode's output rate (its log's
generation rate, per second) in each of its states, and what the phase would gain if a state ran at the at-cap rate."""
import gzip, re, sys
f, a, b, cap = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
A, B = sec(a), sec(b)
rx = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)\S* TP0[^\]]*\] Decode batch, #running-req: (\d+).*?#prealloc-req: (\d+), #transfer-req: (\d+).*?gen throughput \(token/s\): ([\d.]+)')
per = {}
for line in gzip.open(f, 'rt', errors='replace'):
    m = rx.match(line)
    if m and A <= sec(m.group(1)) <= B: per.setdefault(sec(m.group(1)), []).append((int(m.group(2)), int(m.group(3)), int(m.group(4)), float(m.group(5))))
S = {}; last = None; lt = None; tot = 0; out = 0.0
for t in range(A, B + 1):
    if t in per:
        v = per[t]; n = len(v); last = (sum(x[0] for x in v) / n, max(x[1] for x in v), max(x[2] for x in v), sum(x[3] for x in v) / n); lt = t
    if last is None: continue
    r, p, x, g = last
    if t - lt > 5: r, g = 0, 0.0
    k = "at cap" if r >= cap - 0.5 else "below cap, requests waiting for pre-allocation" if p > 0 else "below cap, transfers in flight, none waiting" if x > 0 else "below cap, nothing on the way"
    S.setdefault(k, [0, 0.0]); S[k][0] += 1; S[k][1] += g; tot += 1; out += g
cap_rate = S["at cap"][1] / S["at cap"][0]
print(f"window {tot} s; decode output mean {out/tot:.0f} tok/s; at cap {cap_rate:.0f} tok/s")
print("| Decode state | Share of the phase | Output rate in it | Gain of the phase's output if it ran at the at-cap rate |"); print("|---|---|---|---|")
for k, (n, g) in sorted(S.items()):
    print(f"| {k} | {n/tot*100:.1f}% | {g/n:.0f} tok/s | {'' if k == 'at cap' else '+%.1f%%' % ((cap_rate * n - g) / out * 100)} |")
