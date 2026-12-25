"""landexcess.py <engine log gz> <HH:MM:SS start> <HH:MM:SS end>: does the decode's step stall when KV lands? (read-only)
Between consecutive "Decode batch" lines of rank 0 (about 2 s apart): the stepping time above the median full-batch step on the
first TC0 device, against what landed in the interval, read from the line fields: transfers that left "in transfer"
(a lower bound: grants in the same interval hide some) and the fall of the reserved (pre-allocated) share of the chip pool,
in tokens. Prints the excess by landed-token bin and by transfers finished."""
import sys, re, gzip, collections, bisect
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b)
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
bx = re.compile(r' (\d\d:\d\d:\d\d) TP0 .*Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([\d.]+),.*pre-allocated usage: ([\d.]+), #prealloc-req: (\d+), #transfer-req: (\d+)')
Q = collections.deque(); last = None; seq = []; ref = None; batch = []
for l in gzip.open(f, 'rt', errors='ignore'):
    if l[:1] == 'I' and 'Executables' in l:
        m = rx.match(l)
        if not m: continue
        d = m.group(2)
        if ref is None and d.endswith('TC0'): ref = d
        if d != ref: continue
        t = sec(m.group(1))
        if t > B + 3: break
        if m.group(3) == 'Start': Q.append(t)
        elif Q:
            s = Q.popleft()
            if t >= A: seq.append(((m.group(4) or '?').replace('tt_jit_', ''), s, t, last))
            last = t
    elif 'Decode batch' in l and ' TP0 ' in l[:60]:
        m = bx.search(l)
        if m and A <= sec(m.group(1)) <= B:
            use = float(m.group(4)); tok = int(m.group(3)); pool = tok / use if use > 0 else 0
            batch.append((sec(m.group(1)), int(m.group(2)), use, float(m.group(5)), int(m.group(6)), int(m.group(7)), pool))
big = collections.Counter(n for n, s, t, p in seq if 'unquant' in n and p and t - max(s, p) > 0.012); tgt = big.most_common(1)[0][0]
idx = [i for i, x in enumerate(seq) if x[0] == tgt]; per = []
for i, j in zip(idx, idx[1:]):
    if any('unquant' in seq[k][0] and seq[k][2] - max(seq[k][1], seq[k][3] or 0) > 0.004 for k in range(i + 1, j)): continue
    per.append((seq[j][2], seq[j][2] - seq[i][2]))
med = sorted(p[1] for p in per)[len(per) // 2]; ends = [p[0] for p in per]
pool = max(x[6] for x in batch)
# the batch lines carry whole seconds: an interval is [t_i, t_{i+1}) in those seconds, steps assigned by their end
rows = []
for x, y in zip(batch, batch[1:]):
    lo = bisect.bisect_left(ends, x[0]); hi = bisect.bisect_left(ends, y[0])
    ex = sum(max(0.0, per[k][1] - med) for k in range(lo, hi)); st = sum(per[k][1] for k in range(lo, hi))
    big_ex = sum(per[k][1] - med for k in range(lo, hi) if per[k][1] >= 10 * med)
    rows.append((ex, st, big_ex, max(0, x[5] - y[5]), max(0.0, x[3] - y[3]) * pool, max(0.0, y[2] - x[2]) * pool, y[0] - x[0]))
tot_ex = sum(r[0] for r in rows); tot_st = sum(r[1] for r in rows); tot_big = sum(r[2] for r in rows)
print('%s %s: median step %.2f ms; %d intervals; stepping %.0f s; above the median %.1f s (%.1f%%), of it in steps of 10x or more %.1f s; pool %.2fM tokens' % (f.split('/')[-1], ref, 1000 * med, len(rows), tot_st, tot_ex, 100 * tot_ex / tot_st, tot_big, pool / 1e6))
def table(title, key, bins):
    print('| %s | Intervals | Share of intervals | Stepping time | Above the median | Share of all time above | Above the median, of the stepping time | In steps of 10x or more |' % title); print('|---|---|---|---|---|---|---|---|')
    for name, lo, hi in bins:
        sel = [r for r in rows if lo <= key(r) < hi]
        if not sel: continue
        ex = sum(r[0] for r in sel); st = sum(r[1] for r in sel)
        print('| %s | %d | %.0f%% | %.0f s | %.1f s | %.0f%% | %.1f%% | %.1f s |' % (name, len(sel), 100 * len(sel) / len(rows), st, ex, 100 * ex / max(tot_ex, 1e-9), 100 * ex / max(st, 1e-9), sum(r[2] for r in sel)))
table('Reserved share that became real in the interval (tokens, lower bound)', lambda r: r[4], [('none', 0, 1), ('under 100K', 1, 1e5), ('100K to 500K', 1e5, 5e5), ('500K and more', 5e5, 1e12)])
table('Transfers that left "in transfer" (lower bound)', lambda r: r[3], [('0', 0, 1), ('1', 1, 2), ('2 to 3', 2, 4), ('4 and more', 4, 99)])
