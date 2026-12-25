import sys, gzip, re, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b)
pat = re.compile(r'#running-req: (\d+),.*?#transfer-req: (\d+).*?gen throughput \(token/s\): ([\d.]+)')
R = collections.defaultdict(list)
for l in gzip.open(f, 'rt', errors='ignore'):
    if 'Decode batch' not in l or ' TP0 ' not in l[:60]: continue
    t = sec(l[12:20])
    if not (A <= t <= B): continue
    m = pat.search(l)
    if m: R[int(m.group(1))].append((float(m.group(3)), int(m.group(2))))
n = sum(len(v) for v in R.values())
print(f.split('/')[-1], 'lines', n)
for lo, hi in ((1, 4), (5, 8), (9, 12), (13, 15), (16, 16)):
    v = [x for k in R if lo <= k <= hi for x in R[k]]; rows = [k for k in R if lo <= k <= hi for _ in R[k]]
    if v: print(f'  rows {lo}-{hi}: {100 * len(v) / n:.0f}% of lines, tok/s a row {sum(x[0] for x in v) / sum(rows):.1f}, in transfer {sum(x[1] for x in v) / len(v):.1f}')
