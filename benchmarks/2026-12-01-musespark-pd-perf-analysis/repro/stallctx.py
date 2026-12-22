"""stallctx.py <engine log gz> <HH:MM:SS start> <HH:MM:SS end> [n=30]: context of the n longest full-batch step periods of the
decode (read-only). Per long step: whether the host issued late or a program waited after its issue, the quiet gap on every chip
(which chip resumes last), and what the decode host logged around it: Decode batch fields of rank 0 before and after
(pre-allocated share, requests waiting for a pre-allocation, in transfer, chip pool use), store pushes and offers in the 2 s before."""
import sys, re, gzip, collections, bisect
from array import array
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 30
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b)
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
bx = re.compile(r' (\d\d:\d\d:\d\d) TP0 .*Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([\d.]+),.*pre-allocated usage: ([\d.]+), #prealloc-req: (\d+), #transfer-req: (\d+)')
px = re.compile(r' (\d\d:\d\d:\d\d) TP0 .*ev=store_push .*len=(\d+) result=(\w+).*new_pages=(\d+)')
ox = re.compile(r' (\d\d:\d\d:\d\d) TP0 .*ev=store_offer .*offered_pages=(\d+)')
T = collections.defaultdict(lambda: array('d')); Q = collections.deque(); last = None; seq = []; ref = None
batch = []; push = []; offer = []
for l in gzip.open(f, 'rt', errors='ignore'):
    if l[:1] == 'I' and 'Executables' in l:
        m = rx.match(l)
        if not m: continue
        t = sec(m.group(1))
        if t < A - 3 or t > B + 3: continue
        d = m.group(2); T[d].append(t)
        if ref is None and d.endswith('TC0'): ref = d
        if d == ref:
            if m.group(3) == 'Start': Q.append(t)
            elif Q:
                s = Q.popleft(); seq.append(((m.group(4) or '?').replace('tt_jit_', ''), s, t, last)); last = t
    elif ' TP0 ' in l[:60]:
        m = bx.search(l)
        if m: batch.append((sec(m.group(1)), int(m.group(2)), float(m.group(4)), float(m.group(5)), int(m.group(6)), int(m.group(7)))); continue
        m = px.search(l)
        if m: push.append((sec(m.group(1)), int(m.group(2)), int(m.group(4)))); continue
        m = ox.search(l)
        if m: offer.append((sec(m.group(1)), int(m.group(2))))
seq = [x for x in seq if A <= x[2] <= B]
big = collections.Counter(n for n, s, t, p in seq if 'unquant' in n and p and t - max(s, p) > 0.012); tgt = big.most_common(1)[0][0]
idx = [i for i, x in enumerate(seq) if x[0] == tgt]; per = []
for i, j in zip(idx, idx[1:]):
    if any('unquant' in seq[k][0] and seq[k][2] - max(seq[k][1], seq[k][3] or 0) > 0.004 for k in range(i + 1, j)): continue
    idle = 0.0; wait = 0.0; who = ''
    for k in range(i + 1, j + 1):
        n, s, t, pr = seq[k]
        if pr is not None and s > pr: idle += s - pr
        r = t - max(s, pr or s)
        if 'unquant' not in n and r > wait: wait = r; who = n
    per.append((seq[j][2] - seq[i][2], seq[i][2], seq[j][2], idle, wait, who))
med = sorted(p[0] for p in per)[len(per) // 2]
bt = [x[0] for x in batch]
fmt = lambda t: '%02d:%02d:%06.3f' % (t // 3600, t % 3600 // 60, t % 60)
C = collections.Counter(); lagc = collections.Counter(); rows = []
for p, t0, t1, idle, wait, who in sorted(per, reverse=True)[:N]:
    gaps = {}
    for d, arr in T.items():
        lo = bisect.bisect_left(arr, t0 - 0.02); hi = bisect.bisect_right(arr, t1 + 0.02); g = 0.0; ge = t0
        for k in range(lo + 1, hi):
            if arr[k] - arr[k - 1] > g: g = arr[k] - arr[k - 1]; ge = arr[k]
        gaps[d] = (g, ge)
    lag = max(gaps, key=lambda d: gaps[d][1]); chip = lag.split('_')[0]
    # the chip whose ranks stayed quiet longest: sum of the gaps of its two cores against the mean of the others
    by_chip = collections.defaultdict(float)
    for d, (g, ge) in gaps.items(): by_chip[d.split('_')[0]] += g / 2
    slow = max(by_chip, key=by_chip.get); spread = by_chip[slow] - min(by_chip.values())
    i0 = bisect.bisect_right(bt, t0) - 1; i1 = bisect.bisect_left(bt, t1)
    b0 = batch[i0] if i0 >= 0 else None; b1 = batch[i1] if i1 < len(batch) else None
    pt = sum(x[1] for x in push if t0 - 2 <= x[0] <= t1); pn = sum(1 for x in push if t0 - 2 <= x[0] <= t1)
    on = sum(1 for x in offer if t0 - 2 <= x[0] <= t1)
    kind = 'host issued late' if idle > 0.5 * (p - med) else ('program waited' if wait > 0.5 * (p - med) else 'mixed')
    C[kind] += 1
    dtr = (b1[5] - b0[5]) if b0 and b1 else 0; dpre = (b1[3] - b0[3]) if b0 and b1 else 0.0; duse = (b1[2] - b0[2]) if b0 and b1 else 0.0
    if dtr < 0 or dpre < -0.02: C['a transfer finished around it (in transfer fell or reserved share fell 0.02+)'] += 1
    if dtr > 0 or dpre > 0.02: C['a pre-allocation was granted around it (in transfer rose or reserved share rose 0.02+)'] += 1
    if duse < -0.005: C['chip pool use fell 0.005+ (pages evicted or freed)'] += 1
    if pt >= 50000: C['store pushes of 50K+ tokens landed in the 2 s before'] += 1
    if pn == 0: C['no store push in the 2 s before'] += 1
    if on: C['a store offer in the 2 s before'] += 1
    if b0 and b0[4] > 0: C['requests were waiting for a pre-allocation'] += 1
    if b0 and b0[2] >= 0.97: C['chip pool at 0.97+ before'] += 1
    if spread > 0.3 * p: C['one chip quiet 30%+ of the step longer than the least quiet'] += 1; lagc[slow] += 1
    rows.append((p, t0, kind, who[:22], slow, spread, b0, b1, pt, pn, on))
print('%s %s: median full-batch step %.2f ms; the %d longest: %.0f to %.0f ms, %.1f s in all' % (f.split('/')[-1], ref, 1000 * med, len(rows), 1000 * rows[-1][0], 1000 * rows[0][0], sum(r[0] for r in rows)))
print('| What held in the long step | Count of %d |' % len(rows)); print('|---|---|')
for k, v in C.most_common(): print('| %s | %d |' % (k, v))
print('chip quiet longest, when one stood out:', dict(lagc))
print('first 12 (ms, start, kind, waiting program, slowest chip (+ms over least), before -> after: pool use / reserved share / waiting / in transfer, pushes tokens (n), offers):')
for p, t0, kind, who, slow, spread, b0, b1, pt, pn, on in rows[:12]:
    s0 = '%.2f/%.2f/%d/%d' % (b0[2], b0[3], b0[4], b0[5]) if b0 else '-'; s1 = '%.2f/%.2f/%d/%d' % (b1[2], b1[3], b1[4], b1[5]) if b1 else '-'
    print('  %5.0f %s %-17s %-22s %s +%4.0f  %s -> %s  %7d (%d) %d' % (1000 * p, fmt(t0), kind, who, slow, 1000 * spread, s0, s1, pt, pn, on))
