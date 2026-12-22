#!/usr/bin/env python3
"""decpool.py <name> <HH:MM:SS start> <HH:MM:SS end> [cap]: the decode's chip pool in the timed phase, from stall/<name>.decode.gz
(rank-0 'Decode batch' lines, time-weighted by the gap to the next line): how full it is, what holds it, and how often requests
wait for pre-allocation while rows are free."""
import gzip, re, sys, collections
n, t0, t1 = sys.argv[1:4]; cap = int(sys.argv[4]) if len(sys.argv) > 4 else None
S = '/mnt/disks/scratch/alisachen/ubench-muse/stall/'
pat = re.compile(r'\[\d+-\d+-\d+ (\d+):(\d+):(\d+) TP0 [^\]]*\] Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([\d.]+),.*?pre-allocated usage: ([\d.]+), #prealloc-req: (\d+), #transfer-req: (\d+), #long-transfer-req: (\d+), #outlasted-transfer-req: (\d+).*?#queue-req: (\d+)')
def sec(h, m, s): return int(h) * 3600 + int(m) * 60 + int(s)
a, b = sec(*t0.split(':')), sec(*t1.split(':')); rows = []; maxtok = None
for l in gzip.open(S + n + '.decode.gz', 'rt', errors='replace'):
    if maxtok is None and 'max_total_num_tokens=' in l:
        maxtok = int(re.search(r'max_total_num_tokens=(\d+)', l).group(1)); cap = cap or int(re.search(r'max_running_requests=(\d+)', l).group(1))
    m = pat.search(l)
    if not m: continue
    t = sec(*m.group(1, 2, 3))
    if a <= t <= b: rows.append((t,) + tuple(float(x) if '.' in x else int(x) for x in m.groups()[3:]))
rows.sort(); W = 0.0; acc = collections.Counter(); st = collections.Counter()
# Lines carry whole seconds: the lines of one second share the time to the next second that has a line (5 s at most).
secs = sorted(set(r[0] for r in rows)); nxt = {s: min(secs[i + 1] - s, 5) for i, s in enumerate(secs[:-1])}; cnt = collections.Counter(r[0] for r in rows)
for i in range(len(rows) - 1):
    t, run, tok, use, pre, nq, ntr, nlong, nout, q = rows[i]
    if t not in nxt: continue
    w = nxt[t] / cnt[t]; W += w
    acc['run'] += w * run; acc['use'] += w * use; acc['pre'] += w * pre; acc['prealloc_wait'] += w * nq; acc['transfer'] += w * ntr; acc['long'] += w * nlong; acc['queue'] += w * q
    full = use >= 0.95
    k = ('at cap' if run >= cap else 'below cap') + ', ' + ('pool >= 95%' if full else 'pool < 95%') + ', ' + ('requests waiting for pre-allocation' if nq > 0 else 'none waiting')
    st[k] += w; st[k + '|run'] += w * run; st[k + '|use'] += w * use; st[k + '|pre'] += w * pre; st[k + '|nq'] += w * nq; st[k + '|tr'] += w * ntr
print(f'{n}: pool {maxtok:,} tokens, cap {cap}, {len(rows)} lines, {W:.0f} s weighted')
print(f'mean: running {acc["run"]/W:.1f}, pool used {100*acc["use"]/W:.1f}%, pre-allocated share {100*acc["pre"]/W:.1f}%, waiting for pre-allocation {acc["prealloc_wait"]/W:.2f}, in transfer {acc["transfer"]/W:.1f} (long {acc["long"]/W:.1f}), decode queue {acc["queue"]/W:.1f}')
print('| State | Share of phase | Running | Pool used | Pre-allocated share | Waiting for pre-allocation | In transfer |'); print('|---|---|---|---|---|---|---|')
for k in sorted((k for k in st if '|' not in k), key=lambda k: -st[k]):
    w = st[k]; print(f'| {k} | {100*w/W:.1f}% | {st[k+"|run"]/w:.1f} | {100*st[k+"|use"]/w:.0f}% | {100*st[k+"|pre"]/w:.0f}% | {st[k+"|nq"]/w:.1f} | {st[k+"|tr"]/w:.1f} |')
