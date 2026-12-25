"""Decode step rate at a full batch: spread, and what coincides with the slow seconds.
usage: decslow.py <name> <t0> <t1> [cap]"""
import sys, gzip, re, collections, statistics, os
name, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
cap = int(sys.argv[4]) if len(sys.argv) > 4 else 16
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b)
pat = re.compile(r'#running-req: (\d+),.*?pre-allocated usage: ([0-9.]+), #prealloc-req: (\d+), #transfer-req: (\d+), #long-transfer-req: (\d+).*?gen throughput \(token/s\): ([\d.]+)')
rows = []
for l in gzip.open('stall/%s.decode.gz' % name, 'rt', errors='ignore'):
    if 'Decode batch' not in l or ' TP0 ' not in l[:60]: continue
    t = sec(l[12:20])
    if not (A <= t <= B): continue
    m = pat.search(l)
    if m: rows.append((t, int(m.group(1)), float(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)), float(m.group(6))))
push = collections.Counter(); offer = collections.Counter(); pull = collections.Counter()
p = 'stall/%s.d.live.txt' % name
if os.path.exists(p):
    for l in open(p, errors='ignore'):
        t = int(sec(l[12:20]))
        if 'ev=store_push' in l:
            m = re.search(r'new_pages=(\d+)', l); push[t] += int(m.group(1)) if m else 0
        elif 'ev=store_offer' in l and 'reason=- ' in l: offer[t] += 1
full = [r for r in rows if r[1] == cap]
if not full: print(name, 'no full-batch lines'); sys.exit()
g = sorted(r[6] for r in full); q = lambda x: g[int(len(g) * x)]
med = q(0.5)
print('%s: %d lines at %d rows; tok/s of the batch p10 %.0f p50 %.0f p90 %.0f mean %.0f; a row at p50 %.1f' % (name, len(full), cap, q(0.1), med, q(0.9), statistics.mean(g), med / cap))
slow = [r for r in full if r[6] < 0.8 * med]; fast = [r for r in full if r[6] >= 0.95 * med]
print('  lines under 0.8 of the median: %d (%.0f%%), their mean %.0f tok/s' % (len(slow), 100 * len(slow) / len(full), statistics.mean(r[6] for r in slow) if slow else 0))
def near(c, t, w=2): return sum(c[int(t) - k] for k in range(0, w + 1))
for label, grp in (('slow', slow), ('fast', fast)):
    if not grp: continue
    print('  %s lines: pre-allocated share %.2f, waiting for pre-allocation %.1f, in transfer %.1f (long %.1f), store pages landed in the 3 s before %.0f, offers %.2f' % (
        label, statistics.mean(r[2] for r in grp), statistics.mean(r[3] for r in grp), statistics.mean(r[4] for r in grp), statistics.mean(r[5] for r in grp),
        statistics.mean(near(push, r[0]) for r in grp), statistics.mean(near(offer, r[0]) for r in grp)))
# by number in transfer
print('  batch tok/s at %d rows by transfers in flight:' % cap, ', '.join('%s: %.0f (%d)' % (k, statistics.mean(v), len(v)) for k, v in sorted(
    {lab: [r[6] for r in full if lo <= r[4] <= hi] for lab, lo, hi in (('0-3', 0, 3), ('4-7', 4, 7), ('8-11', 8, 11), ('12-15', 12, 15), ('16+', 16, 99))}.items()) if v))
print('  by store pages landed in the 3 s before:', ', '.join('%s: %.0f (%d)' % (lab, statistics.mean(v), len(v)) for lab, v in (
    (lab, [r[6] for r in full if lo <= near(push, r[0]) <= hi]) for lab, lo, hi in (('0', 0, 0), ('1-300', 1, 300), ('301-900', 301, 900), ('901+', 901, 10**9))) if v))
print('  by requests waiting for pre-allocation:', ', '.join('%s: %.0f (%d)' % (lab, statistics.mean(v), len(v)) for lab, v in (
    (lab, [r[6] for r in full if lo <= r[3] <= hi]) for lab, lo, hi in (('0', 0, 0), ('1-9', 1, 9), ('10-19', 10, 19), ('20-29', 20, 29), ('30+', 30, 999))) if v))
