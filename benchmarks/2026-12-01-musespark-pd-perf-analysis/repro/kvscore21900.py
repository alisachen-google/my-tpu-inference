#!/usr/bin/env python3
"""kvscore21900.py <bench log>: score the KVVAL rounds of a 24x21900 forced-recall check (right, wrong, missing a round)."""
import re, random, json, sys
PAIRS = 21900; ASK = [7, PAIRS // 6, PAIRS // 3, PAIRS // 2, 2 * PAIRS // 3, PAIRS - 3]
def truth(i):
    rng = random.Random(1000 + i); v = [rng.randrange(100000) for _ in range(PAIRS)]; return {k: v[k] for k in ASK}
rows = {}
for l in open(sys.argv[1], errors='replace'):
    m = re.match(r'KVVAL (round\d) (\d+) prompt_tokens=(\S+) cached=(\S+) secs=([0-9.]+) out=(.*)$', l.strip())
    if m:
        try: text = json.loads(m.group(6))
        except Exception: text = m.group(6)
        rows[(m.group(1), int(m.group(2)))] = (m.group(4), float(m.group(5)), text)
tot = [0, 0, 0]
for rnd in sorted({k[0] for k in rows}):
    R = W = M = n = 0; secs = []
    for i in range(24):
        r = rows.get((rnd, i))
        if not r: continue
        got = {int(a): int(b) for a, b in re.findall(r'item(\d+)\s*=\s*(\d+)', r[2])}; t = truth(i)
        R += sum(got.get(k) == t[k] for k in ASK); W += sum(k in got and got[k] != t[k] for k in ASK); M += sum(k not in got for k in ASK); n += 1; secs.append(r[1])
    tot[0] += R; tot[1] += W; tot[2] += M
    print('%s n=%d right %.1f%% wrong %d missing %d secs a prompt %.1f' % (rnd, n, 100 * R / (6 * n), W, M, sum(secs) / n))
print('all right %.1f%% wrong of stated %.1f%%' % (100 * tot[0] / max(1, sum(tot)), 100 * tot[1] / max(1, tot[0] + tot[1])))
