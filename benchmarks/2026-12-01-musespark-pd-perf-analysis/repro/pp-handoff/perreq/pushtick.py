#!/usr/bin/env python3
"""pushtick.py <prefill log gz> <t0> <t1>: do pipeline steps run longer while a push to the stage store (or a pull, or a host load) is in flight?"""
import sys, re, gzip, collections, statistics as st, bisect
f, a, b = sys.argv[1:4]
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b)
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
py = re.compile(r'^\[(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)')
ev = re.compile(r'ev=(\w+)(.*)')
Q = collections.deque(); starts = []; evs = collections.defaultdict(list); batch = []
for l in gzip.open(f, 'rt', errors='ignore'):
    if l[:1] == 'I':
        if 'Executables' not in l: continue
        m = rx.match(l)
        if not m or m.group(2) != '0x0x0_TC0': continue
        t = sec(m.group(1))
        if m.group(3) == 'Start': Q.append(t); continue
        if not Q: continue
        s0 = Q.popleft(); n = m.group(4) or ''
        if A - 5 <= s0 <= B + 5 and (n.startswith('unquant') or n.startswith('muse_spark')): starts.append(s0)
        continue
    if ' PP0 ' not in l[:60]: continue
    m = py.match(l)
    if not m: continue
    t = sec(m.group(2))
    if not (A - 5 <= t <= B + 5): continue
    if 'dram-offload-trace' in l:
        e = ev.search(l)
        if e:
            kv = dict(x.split('=', 1) for x in e.group(2).split() if '=' in x)
            evs[e.group(1)].append((t, kv))
    elif 'Prefill batch' in l:
        h = re.search(r'#host-hit-token: (\d+)', l); batch.append((t, int(h.group(1)) if h else 0))
starts.sort()
ticks = [(starts[i], starts[i + 1] - starts[i]) for i in range(len(starts) - 1) if A <= starts[i] <= B]
med = st.median(d for _, d in ticks)
print('ticks %d median %.0f ms; events: %s' % (len(ticks), med * 1e3, ', '.join('%s %d' % (k, len(v)) for k, v in sorted(evs.items()))))
# intervals a push / pull was in flight: the log has 1 s resolution, so [t - secs - 1, t + 1]
def spans(name):
    out = []
    for t, kv in evs.get(name, []):
        try: s = float(kv.get('secs', '0'))
        except ValueError: s = 0.0
        out.append((t - s - 0.5, t + 1.0, s))
    return sorted(out)
for name in ('push_done', 'pull_done', 'recall_done', 'pull', 'recall'):
    sp = spans(name)
    if not sp: continue
    tot = sum(s for _, _, s in sp)
    inn = []; outt = []
    lo = [x[0] for x in sp]
    for t0, d in ticks:
        i = bisect.bisect_right(lo, t0 + d) - 1; hit = False
        while i >= 0 and sp[i][0] > t0 - 30:
            if sp[i][1] > t0 and sp[i][0] < t0 + d: hit = True; break
            i -= 1
        (inn if hit else outt).append(d)
    print('%s: %d events, their secs sum %.0f s (mean %.2f, p90 %.2f)' % (name, len(sp), tot, tot / len(sp), sorted(s for _, _, s in sp)[int(.9 * len(sp))]))
    print('   ticks overlapping one: %d, sum %.0f s, mean %.0f ms, excess over the median %.0f s | other ticks: %d, mean %.0f ms, excess %.0f s' % (
        len(inn), sum(inn), 1e3 * sum(inn) / max(1, len(inn)), sum(max(0, d - med) for d in inn), len(outt), 1e3 * sum(outt) / max(1, len(outt)), sum(max(0, d - med) for d in outt)))
for name in sorted(evs):
    ks = collections.Counter()
    for _, kv in evs[name][:200]: ks.update(kv.keys())
    print('  ev=%s keys: %s' % (name, ' '.join(k for k, _ in ks.most_common(12))))
