"""gapacct.py <decode log gz> <HH:MM:SS start> <HH:MM:SS end>: one device, exact runs (a program runs from max(its launch, the
end of the program before) to its end). Splits the phase into forward programs, and what sits between two forwards: other
programs by name and time with no program running. Then the same for the long gaps only (40 ms or more between forwards)."""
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
def kind(n):
    m = re.match(r'unquant_L918_split(\d+)_fwd', n)
    if m: return 'forward' if int(m.group(1)) <= 27 else 'post-step (unquant split28-40)'
    if 'index_copy' in n: return 'index_copy (pool write)'
    if n.startswith('spec_ops_L102'): return 'spec_ops_L102 (draft state at admission)'
    if n.startswith('spec_ops') or n.startswith('dflash'): return 'draft / verify step programs'
    if 'strided_inverse' in n: return 'strided_inverse'
    return 'other programs'
T = B - A; tot = collections.Counter(); idle = 0.0; prev_end = None
fw = [i for i, r in enumerate(runs) if kind(r[2]) == 'forward']
for be, en, n in runs:
    tot[kind(n)] += en - be
    if prev_end is not None and be > prev_end: idle += be - prev_end
    prev_end = en
print('%s %s: %.0f s, forwards %d' % (f.split('/')[-1], dev, T, len(fw)))
for k, v in tot.most_common(): print('  %-44s %7.1f s  %5.1f%%' % (k, v, v / T * 100))
print('  %-44s %7.1f s  %5.1f%%' % ('no program running', idle, idle / T * 100))
# long gaps
G = collections.Counter(); ng = 0; gs = 0.0; hist = collections.Counter(); hsum = collections.Counter()
for x in range(len(fw) - 1):
    i, j = fw[x], fw[x + 1]; gap = runs[j][0] - runs[i][1]
    if gap < 0.040: continue
    ng += 1; gs += gap; pe = runs[i][1]; b_ = '40-100' if gap < .1 else '100-300' if gap < .3 else '300-600' if gap < .6 else '600-1000' if gap < 1 else '1000+'; hist[b_] += 1; hsum[b_] += gap
    for k in range(i + 1, j):
        be, en, n = runs[k]; G[kind(n)] += en - be
        if be > pe: G['no program running'] += be - pe
        pe = en
    if runs[j][0] > pe: G['no program running'] += runs[j][0] - pe
print('gaps of 40 ms or more between two forwards: %d, %.1f s (%.1f%% of the phase); by length: %s' % (ng, gs, gs / T * 100, ', '.join('%s ms: %d (%.0f s)' % (k, hist[k], hsum[k]) for k in ('40-100', '100-300', '300-600', '600-1000', '1000+') if hist[k])))
for k, v in G.most_common(): print('  in them: %-36s %7.1f s  %5.1f%% of the phase' % (k, v, v / T * 100))
