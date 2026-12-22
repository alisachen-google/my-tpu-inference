"""steptail.py <engine log gz> <HH:MM:SS start> <HH:MM:SS end> [device substring]: the decode's full-batch step period on one
device (target launch end to the next target launch end, consecutive full-batch steps only), as a histogram with each bin's share
of the stepping time, and for the steps over 1.5x the median: where the extra time sat (device idle waiting for an issue, by the
program that was issued late; or a program that ran long)."""
import sys, re, gzip, collections, statistics
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]; dev = sys.argv[4] if len(sys.argv) > 4 else 'TC0'
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b)
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
Q = collections.deque(); last = None; seq = []; first = None
for l in gzip.open(f, 'rt', errors='ignore'):
    if l[:1] != 'I' or 'Executables' not in l: continue
    m = rx.match(l)
    if not m: continue
    d = m.group(2)
    if first is None and dev in d: first = d
    if d != first: continue
    t = sec(m.group(1))
    if t > B: break
    if m.group(3) == 'Start': Q.append(t)
    elif Q:
        s = Q.popleft(); n = (m.group(4) or '?').replace('tt_jit_', '')
        if t >= A: seq.append((n, s, t, last))
        last = t
big = collections.Counter(n for n, s, t, p in seq if 'unquant' in n and p and t - max(s, p) > 0.012)
tgt = big.most_common(1)[0][0]
idx = [i for i, x in enumerate(seq) if x[0] == tgt]
per = []; detail = []
for i, j in zip(idx, idx[1:]):
    # consecutive full-batch steps only: no other target-sized program between
    if any('unquant' in seq[k][0] and seq[k][2] - max(seq[k][1], seq[k][3] or 0) > 0.004 for k in range(i + 1, j)): continue
    p = seq[j][2] - seq[i][2]; per.append(p)
    idle = collections.Counter(); run = collections.Counter()
    for k in range(i + 1, j + 1):
        n, s, t, pr = seq[k]
        if pr is not None and s > pr: idle[n] += s - pr
        run[n] += t - max(s, pr or s)
    detail.append((p, idle, run))
med = statistics.median(per); tot = sum(per)
print(f'{f.split("/")[-1]} {first}: {len(per)} consecutive full-batch steps, period median {1000*med:.2f} ms, mean {1000*tot/len(per):.2f} ms, p90 {1000*sorted(per)[int(len(per)*.9)]:.2f}, p99 {1000*sorted(per)[int(len(per)*.99)]:.2f}, max {1000*max(per):.0f}')
edges = [1.1, 1.5, 3, 10, 50, 1e9]; lo = 0
print('| Step period (x median) | Steps | Share of steps | Share of stepping time | Time above the median, share of stepping time |')
print('|---|---|---|---|---|')
for e in edges:
    sel = [p for p in per if lo * med <= p < e * med]
    print('| %s to %s | %d | %.2f%% | %.1f%% | %.1f%% |' % (lo, e if e < 1e9 else 'more', len(sel), 100 * len(sel) / len(per), 100 * sum(sel) / tot, 100 * sum(p - med for p in sel) / tot)); lo = e
print('excess over the median in all steps: %.1f%% of stepping time' % (100 * sum(p - med for p in per) / tot))
I = collections.Counter(); R = collections.Counter(); n = 0; ex = 0.0
base = collections.Counter(); nb = 0
for p, idle, run in detail:
    if p < 1.1 * med:
        nb += 1
        for k, v in run.items(): base[k] += v
for p, idle, run in detail:
    if p >= 1.5 * med:
        n += 1; ex += p - med
        for k, v in idle.items(): I[k] += v
        for k, v in run.items(): R[k] += v - base[k] / max(1, nb)
print(f'steps at 1.5x the median or more: {n}; their excess {ex:.1f} s. Where it sat:')
for k, v in I.most_common(5): print('  device idle before the issue of %-44s %6.1f s (%.0f%%)' % (k[:44], v, 100 * v / ex))
for k, v in R.most_common(5): print('  longer run of                      %-44s %6.1f s (%.0f%%)' % (k[:44], v, 100 * v / ex))
