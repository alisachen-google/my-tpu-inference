"""pfgaps.py <diag-prefill.txt.gz> <HH:MM:SS start> <HH:MM:SS end> [lanes=64]: the prefill's first chip over the
timed phase, forward by forward, from its launch events and the rank-0 batch lines (no scheduler timers needed).
A gap is the time between the end of one forward's programs and the launch of the next forward. Each gap is
classed by (a) whether a request was known to wait: the queue was not empty after the previous batch formed, or
that batch filled its chunk (its request continues); (b) whether the batch that ends the gap loads KV from host;
(c) whether the time passed before run_batch (marked by the five small input programs it starts) or inside it.
Requests x seconds = gap x (queue left after the batch + sequences in it): the wait that falls in the gaps.
The last line is the whole waiting queue, time-weighted: what a prefill with no queue wait at all could return."""
import sys, re, gzip, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]; lanes = int(sys.argv[4]) if len(sys.argv) > 4 else 64
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b)
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \(0x0x0_TC0\)Executables(Start|Complete)(?:\(([^)]*)\))?')
P = []; q = collections.deque(); BL = []
for l in gzip.open(f, 'rt', errors='ignore'):
    if l[:1] == 'I':
        if '(0x0x0_TC0)Executables' not in l: continue
        m = rx.match(l)
        if not m: continue
        t = sec(m.group(1))
        if m.group(2) == 'Start': P.append([t, None, None]); q.append(len(P) - 1)
        elif q: i = q.popleft(); P[i][1] = t; P[i][2] = re.sub(r'\d+', '#', m.group(3) or '').replace('tt_jit_', '')
    elif 'Prefill batch' in l and ' TP0 EP0 ' in l[:60]:
        g = lambda k: float(re.search(re.escape(k) + r': ([\d.]+)', l).group(1))
        BL.append(dict(seq=g('#new-seq'), new=g('#new-token'), host=g('#host-hit-token'), q=g('#queue-req'), boot=g('#bootstrap-req')))
P = [p for p in P if p[1] is not None]
F = []
for i, p in enumerate(P):
    if not p[2].startswith('unquant'): continue
    j = i
    while j + 1 < len(P) and P[j + 1][0] - p[0] < 0.015 and not P[j + 1][2].startswith('unquant'): j += 1
    prep = p[0]; k = i - 1
    while k >= 1 and not P[k][2].startswith('unquant') and p[0] - P[k][0] < 30:
        if P[k][2] == 'clamp' and P[k - 1][2] == 'sub': prep = P[k - 1][0]; break
        k -= 1
    F.append(dict(L=p[0], E=max(x[1] for x in P[i:j + 1]), prep=prep))
n = min(len(F), len(BL)); F = F[-n:]; BL = BL[-n:]          # the k-th batch line is the k-th forward
T = B - A; fw = 0.0; G = collections.defaultdict(float); RS = collections.defaultdict(float); qls = boot = 0.0
for k in range(1, n):
    o, p, bl, pb = F[k], F[k - 1], BL[k], BL[k - 1]
    if not (A <= o['L'] <= B): continue
    start = max(o['L'], p['E']); fw += o['E'] - start
    if k + 1 < n: dt = F[k + 1]['L'] - o['L']; qls += bl['q'] * dt; boot += bl['boot'] * dt
    queued = pb['q'] > 0 or pb['new'] >= 8100
    pre = max(0.0, min(o['prep'], o['L']) - p['E']); run = max(0.0, o['L'] - max(o['prep'], p['E']))
    for part, v in (('before run_batch', pre), ('inside run_batch', run)):
        key = ('a request known waiting' if queued else 'nothing known waiting', 'loads from host' if bl['host'] > 0 else 'no host load', part)
        G[key] += v; RS[key] += v * (bl['q'] + bl['seq'])
gap = sum(G.values())
print('first chip over %.0f s: forward %.0f s (%.1f%%), gap %.0f s (%.1f%%)' % (T, fw, 100 * fw / T, gap, 100 * gap / T))
print('| Requests | Batch ending the gap | Where | Gap s | Share of phase | Device bound | Requests x s | Share of lane-seconds |')
print('|---|---|---|---|---|---|---|---|')
for key in sorted(G):
    print('| %s | %s | %s | %.0f | %.1f%% | %+.1f%% | %.0f | %.2f%% |' % (key + (G[key], 100 * G[key] / T, 100 * G[key] / fw, RS[key], 100 * RS[key] / (lanes * T))))
print('all gaps: %.0f requests x s = %.2f%% of lane-seconds' % (sum(RS.values()), 100 * sum(RS.values()) / (lanes * T)))
print('waiting queue, time-weighted: %.2f requests (bootstrap %.2f) = %.1f%% of lane-seconds; no queue wait at all would be %+.1f%% requests' % (qls / T, boot / T, 100 * qls / (lanes * T), 100 * qls / (lanes * T - qls)))
