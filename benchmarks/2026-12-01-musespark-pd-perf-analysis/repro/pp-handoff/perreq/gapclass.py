"""gapclass.py <decode log gz> <start> <end>: gaps of 40 ms or more between two forwards on one device, by what is inside:
a new row's draft-state program (spec_ops_L102: a request joins the batch), a pool write (index_copy) that ran 16 ms or more."""
import sys, re, gzip, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:]); A, B = sec(a), sec(b)
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
dev = None; runs = []; prevc = None; q = collections.deque()
for l in gzip.open(f, 'rt', errors='ignore'):
    if l[:1] != 'I' or 'Executables' not in l: continue
    m = rx.match(l)
    if not m: continue
    t = sec(m.group(1))
    if t < A or t > B: continue
    if dev is None: dev = m.group(2)
    if m.group(2) != dev: continue
    if m.group(3) == 'Start': q.append(t)
    elif q:
        s = q.popleft(); beg = max(s, prevc) if prevc else s; runs.append((beg, t, m.group(4) or '')); prevc = t
def isf(n):
    m = re.match(r'unquant_L918_split(\d+)_fwd', n); return bool(m) and int(m.group(1)) <= 27
fw = [i for i, r in enumerate(runs) if isf(r[2])]; C = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0]); adm = 0
for x in range(len(fw) - 1):
    i, j = fw[x], fw[x + 1]; inner = runs[i + 1:j]
    newrow = any(n.startswith('spec_ops_L102') for _, _, n in inner); adm += newrow
    gap = runs[j][0] - runs[i][1]
    if gap < 0.040: continue
    ic = sum(en - be for be, en, n in inner if 'index_copy' in n and en - be >= 0.016)
    pe = runs[i][1]; idle = 0.0
    for be, en, n in inner:
        if be > pe: idle += be - pe
        pe = en
    if runs[j][0] > pe: idle += runs[j][0] - pe
    k = ('a request joins the batch' if newrow else 'no request joins') + (', long pool write' if ic > 0 else ', no long pool write')
    c = C[k]; c[0] += 1; c[1] += gap; c[2] += idle; c[3] += ic
T = B - A; print('%s %s: steps where a request joins the batch %d; gaps of 40 ms or more:' % (f.split('/')[-1], dev, adm))
for k, (n, g, idl, ic) in sorted(C.items(), key=lambda kv: -kv[1][1]): print('  %-52s %5d gaps %6.1f s (%4.1f%% of the phase), mean %4.0f ms; no program %6.1f s; long pool writes %5.1f s' % (k, n, g, g / T * 100, g / n * 1000, idl, ic))
