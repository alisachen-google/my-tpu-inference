"""ppstep_hostdiag.py <log gz> <start> <end>: sum the 60 s 'Cache wait diag' lines per PP rank over the window:
host loop stage times and cache waits (count / ms)."""
import sys, re, gzip, collections
f, a, b = sys.argv[1:4]
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b)
st = collections.defaultdict(collections.Counter); w = collections.defaultdict(collections.Counter); wc = collections.defaultdict(collections.Counter); nl = collections.Counter()
for l in gzip.open(f, 'rt', errors='ignore'):
    if 'Cache wait diag over' not in l: continue
    m = re.match(r'\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) PP(\d)', l)
    if not m: continue
    t = sec(m.group(1)); r = int(m.group(2))
    if not (A + 30 <= t <= B + 30): continue
    nl[r] += 1
    body = re.split(r'diag over \d+s:', l)[1]
    parts = body.split('; ')
    for k, c, ms in re.findall(r'(\w+) (\d+) / (\d+) ms', parts[0]): w[r][k] += int(ms); wc[r][k] += int(c)
    for p in parts:
        if p.startswith('stages ms:'):
            for k, ms in re.findall(r'(\w+) (\d+)', p[len('stages ms:'):]): st[r][k] += int(ms)
for r in sorted(nl):
    tot = sum(st[r].values())
    print('PP%d: %d lines (%d s); host loop stages %% of loop time: %s' % (r, nl[r], 60 * nl[r], ', '.join('%s %.1f%%' % (k, 100 * v / tot) for k, v in st[r].most_common())))
r = 0
print('PP0 cache waits over %d s (count / total ms): %s' % (60 * nl[r], ', '.join('%s %d / %d' % (k, wc[r][k], v) for k, v in w[r].most_common(12))))
r = 7
print('PP7 cache waits over %d s (count / total ms): %s' % (60 * nl[r], ', '.join('%s %d / %d' % (k, wc[r][k], v) for k, v in w[r].most_common(8))))
