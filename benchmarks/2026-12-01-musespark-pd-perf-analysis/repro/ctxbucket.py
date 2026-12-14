#!/usr/bin/env python3
"""ctxbucket.py [WIN=3600] < prefill diag: prefill forward time on chip 0 by the context the batch reads.

Each "Prefill batch" line (rank 0, 1 s resolution) is matched in order to the next prefill forward (a program of
40 ms or more) that starts at or after its second. Program size: 8,192 rows if the batch has more than 4,096 new
tokens, else 4,096. Context of a batch = #cached-token + #new-token (all requests in the batch together: the KV the
forward's attention reads). Prints mean / p50 / p90 forward ms per context bucket and row size, over the timed hour
(the last WIN s of batch lines, less 15 s)."""
import re, sys, bisect, collections
WIN = float(sys.argv[1]) if len(sys.argv) > 1 else 3600.0
S = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesStart')
D = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesComplete\(')
P = re.compile(r' (\d\d):(\d\d):(\d\d) TP0[ \]].*Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)')
day = [0, None]
def t(h, m, s):
    x = int(h) * 3600 + int(m) * 60 + float(s)
    if day[1] is not None and x < day[1] - 43200: day[0] += 86400
    day[1] = x; return x + day[0]
starts = collections.deque(); prev = None; fw = []; pb = []
for l in sys.stdin:
    if l[0] == 'I':
        m = S.match(l)
        if m: starts.append(t(*m.groups())); continue
        m = D.match(l)
        if m and starts:
            e = t(*m.groups()); s = starts.popleft(); a = s if prev is None else max(s, prev); prev = e
            if e - a >= 0.040: fw.append((a, e - a))
        continue
    m = P.search(l)
    if m: pb.append((t(m[1], m[2], m[3]), int(m[4]), int(m[5]), int(m[6])))
t1 = pb[-1][0] - 15; t0 = t1 - WIN
fa = [f[0] for f in fw]; j = 0; rows = []
for ts, seq, new, cached in pb:
    i = bisect.bisect_left(fa, ts, lo=j)
    if i >= len(fw) or fw[i][0] - ts > 3: continue
    j = i + 1
    if t0 <= ts <= t1 and new >= 1024: rows.append((8192 if new > 4096 else 4096, cached + new, fw[i][1] * 1000, seq))
B = [(0, 32768, '0-32K'), (32768, 131072, '32K-128K'), (131072, 262144, '128K-256K'), (262144, 1 << 40, '256K+')]
def st(v):
    v = sorted(v); n = len(v)
    return '%6.1f / %6.1f / %6.1f  n=%4d' % (sum(v) / n, v[n // 2], v[min(n - 1, 9 * n // 10)], n) if n else '-'
print('matched forwards in the hour: %d of %d batch lines' % (len(rows), sum(1 for p in pb if t0 <= p[0] <= t1)))
for r in (8192, 4096):
    al = [x[2] for x in rows if x[0] == r]; print('%d-row all: %s' % (r, st(al)))
    for lo, hi, name in B:
        v = [x[2] for x in rows if x[0] == r and lo <= x[1] < hi]
        print('  %-10s %s' % (name, st(v)))
ctx = sorted(x[1] for x in rows if x[0] == 8192)
if ctx: print('8192-row context per batch: p10 %dK p50 %dK p90 %dK; requests per batch mean %.1f' % (ctx[len(ctx)//10]//1024, ctx[len(ctx)//2]//1024, ctx[9*len(ctx)//10]//1024, sum(x[3] for x in rows if x[0]==8192)/len(ctx)))
