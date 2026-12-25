"""steplong.py <engine log gz> <HH:MM:SS start> <HH:MM:SS end> [n=6]: the n longest full-batch step periods on the first TC0
device, with the host's own log lines (not device events) of that engine inside each of them."""
import sys, re, gzip, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 6
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b)
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
tx = re.compile(r'(\d\d:\d\d:\d\d[.,]\d+)')
Q = collections.deque(); last = None; seq = []; first = None; host = []
for l in gzip.open(f, 'rt', errors='ignore'):
    m = rx.match(l) if l[:1] == 'I' and 'Executables' in l else None
    if m:
        d = m.group(2)
        if first is None and 'TC0' in d: first = d
        if d != first: continue
        t = sec(m.group(1))
        if t > B: break
        if m.group(3) == 'Start': Q.append(t)
        elif Q:
            s = Q.popleft(); n = (m.group(4) or '?').replace('tt_jit_', '')
            if t >= A: seq.append((n, s, t, last))
            last = t
    elif 'tpu_pjrt' not in l and 'pjrt_stream' not in l:
        m2 = tx.search(l[:60])
        if m2:
            t = sec(m2.group(1).replace(',', '.'))
            if A <= t <= B: host.append((t, l.rstrip()[:260]))
big = collections.Counter(n for n, s, t, p in seq if 'unquant' in n and p and t - max(s, p) > 0.012); tgt = big.most_common(1)[0][0]
idx = [i for i, x in enumerate(seq) if x[0] == tgt]; per = []
for i, j in zip(idx, idx[1:]):
    if any('unquant' in seq[k][0] and seq[k][2] - max(seq[k][1], seq[k][3] or 0) > 0.004 for k in range(i + 1, j)): continue
    per.append((seq[j][2] - seq[i][2], seq[i][2], seq[j][2], i, j))
fmt = lambda t: '%02d:%02d:%06.3f' % (t // 3600, t % 3600 // 60, t % 60)
for p, t0, t1, i, j in sorted(per, reverse=True)[:N]:
    print('=== step of %.0f ms, %s to %s' % (1000 * p, fmt(t0), fmt(t1)))
    for k in range(i + 1, j + 1):
        n, s, t, pr = seq[k]
        if t - max(s, pr or s) > 0.003 or (pr and s - pr > 0.003): print('   device: %-44s issued %s (%.1f ms after the device was free), ran %.1f ms' % (n[:44], fmt(s), 1000 * (s - pr) if pr else 0, 1000 * (t - max(s, pr or s))))
    hs = [h for h in host if t0 - 0.05 <= h[0] <= t1 + 0.05]
    kinds = collections.Counter(re.sub(r'[0-9a-f]{8,}|\d+', '#', h[1][24:110]) for h in hs)
    print('   host lines in it: %d' % len(hs))
    for k, v in kinds.most_common(7): print('     %4d x %s' % (v, k[:150]))
