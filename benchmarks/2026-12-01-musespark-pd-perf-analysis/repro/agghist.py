"""agghist.py T0 T1 < aggregated diag: per-program duration histograms on device 0x0x0_TC0, and what follows each Prefill batch line."""
import re, sys, collections
t0, t1 = float(sys.argv[1]), float(sys.argv[2]); WIN = t1 - t0
S = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesStart')
D = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesComplete\(([^)]*)\)')
BINS = (0, .002, .005, .01, .02, .05, .1, .2, .5, 1, 2, 99)
starts = collections.deque(); prev = None
hist = collections.defaultdict(lambda: [[0, 0.0] for _ in BINS]); tot = collections.Counter()
seq = []  # (start, dur, short name) of programs >= 50 ms, to inspect
for l in sys.stdin:
    if l[0] != 'I': continue
    m = S.match(l)
    if m: starts.append(int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])); continue
    m = D.match(l)
    if m and starts:
        t = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]); s = starts.popleft()
        a = s if prev is None else max(s, prev); prev = t
        if t < t0 or a > t1: continue
        d = min(t, t1) - max(a, t0); name = re.sub(r'\d+', '#', m[4])
        short = 'get_logits' if 'get_logits' in name else ('as_strided' if 'as_strided' in name else ('draft_kv' if 'draft' in name else name[:40]))
        for i in range(len(BINS) - 1):
            if BINS[i] <= d < BINS[i + 1]: hist[short][i][0] += 1; hist[short][i][1] += d; break
        tot[short] += d
        if d >= 0.05: seq.append((a, d, short))
for name, v in tot.most_common(5):
    print(f"{name}: {v:.0f} s = {100*v/WIN:.1f}%")
    for i in range(len(BINS) - 1):
        n, s = hist[name][i]
        if n: print(f"   {BINS[i]*1e3:6.0f}-{BINS[i+1]*1e3:6.0f} ms: n={n:7d} total {s:7.0f} s = {100*s/WIN:5.1f}%")
long_ = [x for x in seq]
print(f"programs >= 50 ms: n={len(long_)} total {sum(x[1] for x in long_):.0f} s; by name:", collections.Counter(x[2] for x in long_).most_common(4))
