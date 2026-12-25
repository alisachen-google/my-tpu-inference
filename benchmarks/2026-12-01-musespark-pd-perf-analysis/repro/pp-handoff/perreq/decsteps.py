"""Decode step times from the device-program lines of one device, and what ran in the long steps.
usage: decsteps.py <name> <t0> <t1> [cap] [device]"""
import sys, gzip, re, collections, statistics
name, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
cap = int(sys.argv[4]) if len(sys.argv) > 4 else 16
dev = sys.argv[5] if len(sys.argv) > 5 else '(0x1x0_TC0)'
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b)
ev = []          # (t, program)
rows = {}        # second -> (rows, waiting, transfers)
key = dev + 'ExecutablesComplete('
tsre = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)')
pat = re.compile(r'#running-req: (\d+),.*?#prealloc-req: (\d+), #transfer-req: (\d+)')
for l in gzip.open('stall/%s.decode.gz' % name, 'rt', errors='ignore'):
    if key in l:
        m = tsre.search(l)
        if not m: continue
        t = sec(m.group(1))
        if A <= t <= B:
            i = l.index(key) + len(key); j = l.find(')', i)
            if j > 0: ev.append((t, l[i:j]))
    elif 'Decode batch' in l and ' TP0 ' in l[:60]:
        t = sec(l[12:20])
        if A <= t <= B:
            m = pat.search(l)
            if m: rows[int(t)] = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
cnt = collections.Counter(p for _, p in ev)
marker = max((p for p in cnt if p.startswith('spec_ops')), key=lambda p: cnt[p])
per_step = {p for p in cnt if cnt[p] > 0.8 * cnt[marker]}
ev.sort()
steps = []       # (t_end, dt, extras Counter)
last = None; extra = collections.Counter()
for t, p in ev:
    if p == marker:
        if last is not None: steps.append((t, t - last, extra))
        last = t; extra = collections.Counter()
    elif p not in per_step: extra[p] += 1
def at(t):
    for k in (int(t), int(t) - 1, int(t) + 1):
        if k in rows: return rows[k]
    return (-1, 0, 0)
full = [s for s in steps if at(s[0])[0] == cap and s[1] < 30]
d = sorted(s[1] for s in full); q = lambda x: d[int(len(d) * x)] * 1000
tot = sum(d); med = d[len(d) // 2]
print('%s: marker %s; %d steps at %d rows over %.0f s; step ms p10 %.1f p50 %.1f p90 %.1f p99 %.1f mean %.1f' % (name, marker, len(full), cap, tot, q(.1), q(.5), q(.9), q(.99), 1000 * tot / len(full)))
def short(p): return re.sub(r'_L\d+_split\d+', '', p)
groups = collections.OrderedDict()
for s in full:
    k = '+'.join(sorted({short(p) for p in s[2]})) or 'forward programs only'
    g = groups.setdefault(k, [0, 0.0, 0]); g[0] += 1; g[1] += s[1]; g[2] += sum(s[2].values())
print('  | Other programs in the step | Steps | Share of steps | Share of time | Mean step ms | Extra ms over a plain step, summed, share of time | Programs a step |')
base = None
for k, g in sorted(groups.items(), key=lambda kv: -kv[1][1]):
    if k == 'forward programs only': base = g[1] / g[0]
for k, g in sorted(groups.items(), key=lambda kv: -kv[1][1])[:9]:
    ex = (g[1] - g[0] * base) / tot * 100 if base else 0
    print('  | %s | %d | %.1f%% | %.1f%% | %.1f | %.1f%% | %.1f |' % (k[:70], g[0], 100 * g[0] / len(full), 100 * g[1] / tot, 1000 * g[1] / g[0], ex, g[2] / g[0]))
if base: print('  plain step %.1f ms; if every step were plain: %.1f%% more steps a second' % (1000 * base, 100 * (tot / len(full) / base - 1)))
for lab, lo, hi in (('no request waiting', 0, 0), ('1 or more waiting', 1, 999)):
    v = [s[1] for s in full if lo <= at(s[0])[1] <= hi]
    if v: print('  %s: %d steps, mean %.1f ms' % (lab, len(v), 1000 * sum(v) / len(v)))
