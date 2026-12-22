"""fencesum.py <engine log gz> <HH:MM:SS start> <HH:MM:SS end> [rank tag=TP0]: totals of the "KV free fence over Ns" lines of one
rank over the phase: pages freed (idle / past write horizon), device-to-host copies (DMA reads) by how they were issued, device
syncs and their time, forwards formed and how many were formed after the previous one had finished (a stalled pipeline)."""
import sys, re, gzip
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]; tag = sys.argv[4] if len(sys.argv) > 4 else 'TP0'
rx = re.compile(r' (\d\d:\d\d:\d\d) ' + tag + r' .*KV free fence over (\d+)s: pages held (\d+), freed idle (\d+), freed past write horizon (\d+), borrowed (\d+), held now \d+; non-forward pool allocations (\d+), device syncs (\d+) \([0-9.]+ per allocation, ([0-9.]+) ms\), longest ([0-9.]+) ms; \d+ forwards in flight; DMA reads deferred (\d+), immediate (\d+), past write horizon (\d+); forwards formed (\d+), (\d+) after')
S = [0.0] * 14; n = 0; longest = 0.0
for l in gzip.open(f, 'rt', errors='ignore'):
    if 'KV free fence over' not in l: continue
    m = rx.search(l)
    if not m or not (a <= m.group(1) <= b): continue
    v = [float(x) for x in m.groups()[1:]]; n += 1; longest = max(longest, v[8])
    for i, x in enumerate(v): S[i] += x
if not n: print('no fence lines'); sys.exit()
T = S[0]
print('%s %s: %d lines over %.0f s' % (f.split('/')[-1], tag, n, T))
print('| Per minute | |\n|---|---|')
for name, i in (('pages freed, idle', 2), ('pages freed, past write horizon', 3), ('pages held behind a forward', 1), ('non-forward pool allocations', 5), ('device syncs', 6), ('device sync time (ms)', 7), ('device-to-host copies deferred behind a forward', 9), ('device-to-host copies issued at once', 10), ('device-to-host copies past write horizon', 11), ('forwards formed', 12), ('forwards formed after the previous one had finished', 13)):
    print('| %s | %.1f |' % (name, S[i] * 60 / T))
print('longest device sync %.1f ms' % longest)
