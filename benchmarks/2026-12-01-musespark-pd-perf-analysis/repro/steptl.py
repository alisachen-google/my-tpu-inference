"""steptl.py <engine log gz> <HH:MM:SS start> <HH:MM:SS end> [device substring]: timeline of the decode's full-batch step on one
device. For every launch: when the host issued it against the previous program's end (queued = issued before the previous one
ended), and how long it took once the device was free. Prints, per program of the 16-row step, launches, the share issued while
the device was busy, the mean wait of the device before the issue (idle gap), and the mean run time from max(issue, device free)."""
import sys, re, gzip, collections, statistics
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]; dev = sys.argv[4] if len(sys.argv) > 4 else 'TC0'
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b)
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
Q = collections.deque(); last = None; seq = []; first = None
for l in gzip.open(f, 'rt', errors='ignore'):
    if l[:1] != 'I' or 'Executables' not in l: continue
    m = rx.match(l)
    if not m: continue
    d = m.group(2)
    if first is None and dev in d: first = d
    if d != first: continue
    t = sec(m.group(1))
    if t < A - 5: 
        if m.group(3) == 'Start': Q.append(t)
        elif Q: Q.popleft(); last = t
        continue
    if t > B: break
    if m.group(3) == 'Start': Q.append(t)
    elif Q:
        s = Q.popleft(); n = (m.group(4) or '?').replace('tt_jit_', '')
        seq.append((n, s, t, last)); last = t
print(f'{f.split("/")[-1]} device {first}: {len(seq)} launches in the phase')
# steps: a launch of the 16-row target (the most launched unquant program over 10 ms) starts a step
big = collections.Counter(n for n, s, t, p in seq if 'unquant' in n and t - max(s, p or s) > 0.012)
tgt = big.most_common(1)[0][0]
S = collections.defaultdict(lambda: [0, 0, [], [], []]); order = collections.Counter(); steps = 0; i = 0
while i < len(seq):
    if seq[i][0] != tgt: i += 1; continue
    j = i + 1
    while j < len(seq) and seq[j][0] != tgt and not ('unquant' in seq[j][0] and seq[j][2] - max(seq[j][1], seq[j][3] or 0) > 0.004): j += 1
    if j < len(seq) and seq[j][0] == tgt:
        steps += 1
        for k in range(i, j):
            n, s, t, p = seq[k]; r = S[n]; r[0] += 1
            if p is not None:
                if s < p: r[1] += 1; r[3].append(0.0); r[2].append(p - s)
                else: r[3].append(s - p)
                r[4].append(t - max(s, p))
            order[(k - i, n)] += 1
        S['(step, target start to next target start)'][0] += 1; S['(step, target start to next target start)'][4].append(seq[j][1] - seq[i][1] if seq[j][1] > seq[i][2] else seq[j][2] - seq[i][2])
    i = j
print(f'full-batch target program {tgt}; consecutive full-batch steps {steps}')
print('| Program | Launches a step | Issued while the device was busy | Issued ahead by (mean, when early) | Device idle before the issue (mean) | Run time once free (mean / p90) |')
print('|---|---|---|---|---|---|')
for n, r in sorted(S.items(), key=lambda x: -sum(x[1][4])):
    if r[0] < steps * 0.02: continue
    run = sorted(r[4]); 
    if not run: continue
    print('| %s | %.2f | %s | %s | %s | %.2f / %.2f ms |' % (n[:44], r[0] / max(1, steps), ('%.0f%%' % (100 * r[1] / r[0])) if r[3] else '', ('%.2f ms' % (1000 * statistics.mean(r[2]))) if r[2] else '', ('%.2f ms' % (1000 * statistics.mean(r[3]))) if r[3] else '', 1000 * statistics.mean(run), 1000 * run[int(len(run) * .9)]))
