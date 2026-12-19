"""devbusy.py <diag-(prefill|decode).txt.gz> <diag-decode.txt.gz> <HH:MM:SS start> <HH:MM:SS end> <cap> [device=0x0x0_TC0]:
device busy time of an engine from its execution events (busy = computations in flight on that device), over the
window and in each state of the decode. A second counts by its busy fraction."""
import gzip, re, sys, collections
ef, df, a, b, cap = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
dev = sys.argv[6] if len(sys.argv) > 6 else "0x0x0_TC0"
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
A, B = sec(a), sec(b)
rx = re.compile(r'^I\d{4} (\d\d:\d\d:\d\d)\.(\d{6})\s+\d+ tpu_pjrt_client\.cc:\d+\] \(' + re.escape(dev) + r'\)Executables(?:Start|Complete)[^:]*: [+-]{2}in_flight_computations_count_: (\d+)')
busy = collections.defaultdict(float); prev_t = None; prev_c = 0
for line in gzip.open(ef, 'rt', errors='replace'):
    if 'in_flight_computations_count_' not in line: continue
    m = rx.match(line)
    if not m: continue
    t = sec(m.group(1)) + int(m.group(2)) / 1e6; c = int(m.group(3))
    if prev_t is not None and prev_c > 0 and t > prev_t:
        # spread the busy interval over the seconds it covers
        x = prev_t
        while x < t:
            nx = min(t, int(x) + 1.0); busy[int(x)] += nx - x; x = nx
    prev_t, prev_c = t, c
rd = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)[^\]]*\] Decode batch, #running-req: (\d+).*?#prealloc-req: (\d+), #transfer-req: (\d+)')
D = {}
for line in gzip.open(df, 'rt', errors='replace'):
    m = rd.match(line)
    if m and A <= sec(m.group(1)) <= B: D.setdefault(sec(m.group(1)), []).append(tuple(int(m.group(i)) for i in (2, 3, 4)))
S = collections.defaultdict(lambda: [0, 0.0]); last = None; last_t = None
for t in range(A, B + 1):
    if t in D:
        v = D[t]; n = len(v); last = (sum(q[0] for q in v) / n, max(q[1] for q in v), max(q[2] for q in v)); last_t = t
    if last is None: continue
    r, p, x = last
    if t - last_t > 5: r = 0
    k = "at cap" if r >= cap - 0.5 else "below cap, requests waiting for pre-allocation" if p > 0 else "below cap, transfers in flight, none waiting" if x > 0 else "below cap, nothing on the way"
    S[k][0] += 1; S[k][1] += min(busy.get(t, 0.0), 1.0)
tot = sum(s[0] for s in S.values()); tb = sum(s[1] for s in S.values())
print(f"device {dev}: busy {tb/tot*100:.1f}% of {tot} s")
print("| Decode state | Share of the phase | Device busy in it |"); print("|---|---|---|")
for k, (n, bz) in sorted(S.items()): print(f"| {k} | {n/tot*100:.1f}% | {bz/n*100:.1f}% |")
