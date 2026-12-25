"""preallocexcess.py <engine log gz> <HH:MM:SS start> <HH:MM:SS end> [n=30]: do the decode's stalls follow large pre-allocations? (read-only)
Two-second buckets of the timed window. Per bucket: stepping time above the median full-batch step on the first TC0 device (steps
assigned by their end), and the prompts the decode pre-allocated in this bucket and the one before (ev=store_offer lines of rank 0,
one per pre-allocation behind a pipeline prefill, with the prompt length). Prints the dose-response by the largest single prompt and
by the sum, then for the n longest steps how many had each condition against the share of all buckets that have it."""
import sys, re, gzip, collections, bisect
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 30
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b); W = 2.0
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
bx = re.compile(r' (\d\d:\d\d:\d\d) TP0 .*Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([\d.]+),.*pre-allocated usage: ([\d.]+), #prealloc-req: (\d+), #transfer-req: (\d+)')
ox = re.compile(r' (\d\d:\d\d:\d\d) TP0 .*ev=store_offer .*prompt=(\d+) offered_pages=(\d+)')
px = re.compile(r' (\d\d:\d\d:\d\d) TP0 .*ev=store_push .*len=(\d+) result=(\w+).*new_pages=(\d+)')
Q = collections.deque(); last = None; seq = []; ref = None; batch = []; offers = []; pushes = []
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
    elif ' TP0 ' in l[:60]:
        m = bx.search(l)
        if m: batch.append((sec(m.group(1)), int(m.group(3)), float(m.group(4)), float(m.group(5)), int(m.group(6)), int(m.group(7)))); continue
        m = ox.search(l)
        if m: offers.append((sec(m.group(1)), int(m.group(2)), int(m.group(3)))); continue
        m = px.search(l)
        if m: pushes.append((sec(m.group(1)), int(m.group(4))))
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
    per.append((seq[j][2], seq[j][2] - seq[i][2], seq[i][2], idle, wait, who))
med = sorted(p[1] for p in per)[len(per) // 2]
bk = lambda t: int((t - A) // W); nb = bk(B)
ex = [0.0] * (nb + 2); st = [0.0] * (nb + 2); bg = [0.0] * (nb + 2); mx = [0] * (nb + 2); sm = [0] * (nb + 2); no = [0] * (nb + 2); pg = [0] * (nb + 2)
tr = [None] * (nb + 2); rs = [None] * (nb + 2)
for e, p, s0, idle, wait, who in per:
    k = bk(e)
    if 0 <= k <= nb: st[k] += p; ex[k] += max(0.0, p - med); bg[k] += (p - med) if p >= 10 * med else 0.0
for t, pr, op in offers:
    k = bk(t)
    if 0 <= k <= nb: mx[k] = max(mx[k], pr); sm[k] += pr; no[k] += 1
for t, npg in pushes:
    k = bk(t)
    if 0 <= k <= nb: pg[k] += npg
for x in batch:
    k = bk(x[0])
    if 0 <= k <= nb: tr[k] = x[5]; rs[k] = x[3]
M2 = [max(mx[k], mx[k - 1] if k else 0) for k in range(nb + 1)]; S2 = [sm[k] + (sm[k - 1] if k else 0) for k in range(nb + 1)]
P2 = [pg[k] + (pg[k - 1] if k else 0) for k in range(nb + 1)]
def fell(k):
    c = [tr[j] for j in (k - 2, k - 1, k) if j >= 0 and tr[j] is not None]
    return len(c) >= 2 and min(c[1:]) < c[0] or (len(c) == 3 and c[2] < c[1])
F2 = [fell(k) for k in range(nb + 1)]
TE = sum(ex[:nb + 1]); TS = sum(st[:nb + 1]); TB = sum(bg[:nb + 1])
print('%s %s: median step %.2f ms; %d buckets of %.0f s; stepping %.0f s; above the median %.1f s (%.1f%%); in steps of 10x or more %.1f s; %d pre-allocations, median prompt %dK, largest %dK' % (
    f.split('/')[-1], ref, 1000 * med, nb + 1, W, TS, TE, 100 * TE / TS, TB, len(offers), sorted(o[1] for o in offers)[len(offers) // 2] // 1000 if offers else 0, max([o[1] for o in offers] or [0]) // 1000))
def table(title, vals, bins):
    print('| %s | Buckets | Share of buckets | Above the median, of the stepping time | Time in steps of 10x or more | Share of that time | That time per bucket |' % title); print('|---|---|---|---|---|---|---|')
    for name, lo, hi in bins:
        ks = [k for k in range(nb + 1) if lo <= vals[k] < hi and st[k] > 0]
        if not ks: continue
        e = sum(ex[k] for k in ks); s = sum(st[k] for k in ks); g = sum(bg[k] for k in ks)
        print('| %s | %d | %.0f%% | %.1f%% | %.1f s | %.0f%% | %.0f ms |' % (name, len(ks), 100 * len(ks) / (nb + 1), 100 * e / s, g, 100 * g / max(TB, 1e-9), 1000 * g / len(ks)))
table('Largest prompt pre-allocated in the bucket or the one before', M2, [('none', 0, 1), ('under 100K', 1, 1e5), ('100K to 200K', 1e5, 2e5), ('200K to 400K', 2e5, 4e5), ('400K and more', 4e5, 1e12)])
table('Sum of the prompts pre-allocated in the bucket or the one before', S2, [('none', 0, 1), ('under 200K', 1, 2e5), ('200K to 500K', 2e5, 5e5), ('500K to 1M', 5e5, 1e6), ('1M and more', 1e6, 1e12)])
table('New pages pushed into the stage store in the bucket or the one before', P2, [('none', 0, 1), ('under 500', 1, 500), ('500 and more', 500, 1e12)])
top = sorted(per, key=lambda p: -p[1])[:N]
conds = [('a prompt of 200K or more pre-allocated in the bucket or the one before', lambda k: M2[k] >= 2e5), ('a prompt of 400K or more', lambda k: M2[k] >= 4e5),
         ('any pre-allocation', lambda k: S2[k] > 0), ('1M tokens or more pre-allocated', lambda k: S2[k] >= 1e6), ('requests in transfer fell (a landing finished) over the three buckets to it', lambda k: F2[k]),
         ('500 or more new pages pushed into the stage store', lambda k: P2[k] >= 500)]
print('| Condition | Of the %d longest steps (%.0f to %.0f ms) | Of all buckets |' % (len(top), 1000 * top[-1][1], 1000 * top[0][1])); print('|---|---|---|')
for name, fn in conds:
    c = sum(1 for p in top if 0 <= bk(p[0]) <= nb and fn(bk(p[0]))); base = sum(1 for k in range(nb + 1) if fn(k))
    print('| %s | %d | %.0f%% |' % (name, c, 100 * base / (nb + 1)))
kinds = collections.Counter(); whoc = collections.Counter()
for e, p, s0, idle, wait, who in top:
    kinds['host issued late' if idle > 0.5 * (p - med) else ('a program waited' if wait > 0.5 * (p - med) else 'mixed')] += 1; whoc[who.split('_L')[0]] += 1
print('kind:', dict(kinds), ' longest-waiting program in it:', dict(whoc))
