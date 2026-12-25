#!/usr/bin/env python3
"""pullrace.py <name>: for every pull of the run, the other requests of the same session around it and what they found."""
import sys, re, collections
name = sys.argv[1]
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
rx = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) (\w+) PID\d+\] \[dram-offload-trace\] ev=(\w+) (.*)')
def load(path, tag):
    out = []
    for l in open(path, errors='ignore'):
        m = rx.match(l)
        if m and m.group(2) == tag:
            out.append((sec(m.group(1)), m.group(3), dict(x.split('=', 1) for x in m.group(4).split() if '=' in x)))
    return out
P = load('stall/%s.p.live.txt' % name, 'PP0'); D = load('stall/%s.d.live.txt' % name, 'TP0')
I = lambda kv, k: int(float(kv.get(k, 0) or 0))
ev = {kv['room']: (t, kv) for t, e, kv in P if e == 'recall_eval'}
dec = {kv['room']: (t, kv) for t, e, kv in P if e == 'recall_decision'}
don = {kv['room']: (t, kv) for t, e, kv in P if e == 'recall_done'}
adm = collections.defaultdict(list); boot = collections.defaultdict(list)
for t, e, kv in P:
    if e == 'admit': adm[kv['sid']].append((t, kv))
    if e == 'bootstrap': boot[kv['sid']].append((t, kv))
so = {}
for t, e, kv in D:
    if e == 'store_offer': so.setdefault(kv['room'], (t, kv))
n = lost = 0; losttok = 0; own_wait = []
for r, (td, kv) in sorted(dec.items(), key=lambda x: x[1][0]):
    if kv.get('decision') != 'pull' or r not in ev: continue
    sid = ev[r][1]['sid']; off = I(ev[r][1], 'offered'); t1 = don.get(r, (td + 5, {}))[0]
    n += 1
    mine = [(t, k) for t, k in adm[sid] if k['room'] == r]
    if mine: own_wait.append(mine[0][0] - t1)
    for t, k in adm[sid]:
        if k['room'] == r or not (td - 3 <= t <= t1 + 3): continue
        found = I(k, 'device') + I(k, 'host'); miss = min(off, I(k, 'prompt')) - found
        if miss > 50000:
            lost += 1; losttok += miss
            o = so.get(k['room'], (0, {}))[1]
            print('  pull for room %s (sid %s, %dK offered) decided %s done +%.0f s; sibling room %s admitted +%.0f s with %dK of %dK found; store told it: %s stored_pages=%s' % (
                r[-6:], sid, off // 1000, '%02d:%02d:%02d' % (td // 3600, td % 3600 // 60, td % 60), t1 - td, k['room'][-6:], t - td, found // 1000, I(k, 'prompt') // 1000, o.get('reason'), o.get('stored_pages')))
print('%s: pulls decided %d; siblings admitted during a pull without the prefix: %d, recomputing %.2fM tokens' % (name, n, lost, losttok / 1e6))
if own_wait:
    own_wait.sort(); print('  the pulling request itself: seconds from landing to admission p50 %.0f, p90 %.0f' % (own_wait[len(own_wait) // 2], own_wait[int(.9 * len(own_wait))]))
# bursts: how many requests of a session arrive within 5 s of another request of that session
tot = b = 0
for sid, xs in boot.items():
    ts = sorted(t for t, _ in xs)
    for i, t in enumerate(ts):
        tot += 1
        if (i > 0 and t - ts[i - 1] <= 5) or (i + 1 < len(ts) and ts[i + 1] - t <= 5): b += 1
print('  bootstraps with another request of the same session within 5 s: %d of %d (%.0f%%)' % (b, tot, 100.0 * b / max(1, tot)))
