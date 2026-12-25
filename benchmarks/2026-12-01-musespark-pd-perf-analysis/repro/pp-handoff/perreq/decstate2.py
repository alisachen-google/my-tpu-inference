"""decstate2.py <diag-decode.txt.gz> <HH:MM:SS start> <HH:MM:SS end> <lanes> <requests a second>: time-weighted mean number of
requests in each state the decode reports (every second takes the mean of its lines, or the last line seen), and the seconds
a request spends in it (mean number / requests a second). "In transfer" starts when the decode has pre-allocated the request,
so it holds the prefill's queue and compute as well as the copy. What is left of the lanes is outside the decode's count."""
import gzip, re, sys
f, a, b, L, rps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8]); A, B = sec(a), sec(b)
rx = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)[^\]]*\] Decode batch, #running-req: (\d+).*?#prealloc-req: (\d+), #transfer-req: (\d+).*?#queue-req: (\d+)')
by = {}
for line in gzip.open(f, 'rt', errors='replace'):
    m = rx.match(line)
    if m and A <= sec(m.group(1)) <= B: by.setdefault(sec(m.group(1)), []).append([int(m.group(i)) for i in (2, 3, 4, 5)])
S = [0.0] * 4; n = 0; last = None
for t in range(A, B + 1):
    if t in by: v = by[t]; last = [sum(q[i] for q in v) / len(v) for i in range(4)]
    if last is None: continue
    n += 1
    for i in range(4): S[i] += last[i]
names = ['running on a row', 'waiting for pre-allocation', 'pre-allocated, KV not there yet (prefill + copy)', 'KV there, waiting for a row']
print('%s: %d s, %d lanes, %.3f requests/s' % (f.split('/')[-1], n, L, rps))
for i in (1, 2, 3, 0): print('  %-50s mean %5.1f requests  %5.1f s a request' % (names[i], S[i] / n, S[i] / n / rps))
tot = sum(S) / n; print('  %-50s mean %5.1f requests  %5.1f s a request' % ('all four', tot, tot / rps)); print('  %-50s mean %5.1f requests  %5.1f s a request' % ('outside the decode count (client, router)', L - tot, (L - tot) / rps))
