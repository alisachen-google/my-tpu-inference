"""enghour.py T0 T1 [rank=TP0] < one engine's diag log: its timed window from device 0x0x0_TC0's launch log and one
rank's batch lines. T0/T1 are seconds of the day (UTC, as the log prints them); T1 < T0 means the window crossed 00:00.
Works for an aggregated engine, a P/D prefill and a P/D decode. Like agghour.py, but with an explicit window.
Prints one summary block; the last line is a JSON object with the same numbers."""
import collections, json, re, sys
t0, t1 = float(sys.argv[1]), float(sys.argv[2]); rank = sys.argv[3] if len(sys.argv) > 3 else 'TP0'
if t1 < t0: t1 += 86400
WIN = t1 - t0
S = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesStart')
D = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesComplete\(([^)]*)\)')
P = re.compile(r' (\d\d):(\d\d):(\d\d) %s[ \]].*Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), #hbm-hit-token: (\d+), #host-hit-token: (\d+).*?#running-req: (\d+), #queue-req: (\d+)' % rank)
B = re.compile(r' (\d\d):(\d\d):(\d\d) %s[ \]].*Decode batch, #running-req: (\d+),.*?accept len: ([\d.]+).*?gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)' % rank)
def day(t, last=[None, 0.0]):
    # the log has no date: a jump back of more than 12 h is midnight
    if last[0] is not None and t < last[0] - 43200: last[1] += 86400
    last[0] = t; return t + last[1]
starts = collections.deque(); prev = None; runs = []; pb = []; db = []
dayp = [None, 0.0]; dayb = [None, 0.0]; dayd = [None, 0.0]
for l in sys.stdin:
    if l[:1] == 'I':
        m = S.match(l)
        if m: starts.append(day(int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]), dayd)); continue
        m = D.match(l)
        if m and starts:
            t = day(int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]), dayd); s = starts.popleft()
            a = s if prev is None else max(s, prev); prev = t
            if t >= t0 and a <= t1: runs.append((a, t, re.sub(r'\d+', '#', m[4])))
        continue
    if 'batch, #' not in l: continue
    m = P.search(l)
    if m:
        t = day(int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]), dayp)
        if t0 <= t <= t1: pb.append((t,) + tuple(int(x) for x in m.groups()[3:]))
        continue
    m = B.search(l)
    if m:
        t = day(int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]), dayb)
        if t0 <= t <= t1: db.append((t, int(m[4]), float(m[5]), float(m[6]), int(m[7])))
fam = collections.Counter(); cnt = collections.Counter(); busy = 0.0; gaps = []; pe = None; names = collections.Counter()
for a, b, name in runs:
    a2, b2 = max(a, t0), min(b, t1); d = max(b2 - a2, 0.0)
    if 'draft' in name: k = 'draft'
    elif d >= 0.04: k = 'forward >= 40 ms'
    elif d >= 0.004: k = 'forward 4-40 ms'
    else: k = 'small < 4 ms'
    fam[k] += d; cnt[k] += 1; busy += d; names[name] += d
    if pe is not None and a2 > pe: gaps.append(a2 - pe)
    pe = b2
out = {'window_s': round(WIN), 'busy_s': round(busy, 1), 'busy_pct': round(100 * busy / WIN, 2)}
print(f"window {WIN:.0f} s; DEVICE busy {100*busy/WIN:.1f}% ({busy:.0f} s), idle {WIN-busy:.0f} s")
for k, v in fam.most_common():
    print(f"  {k:18s} {v:7.0f} s = {100*v/WIN:5.1f}%  n={cnt[k]:8d}  {1e3*v/max(cnt[k],1):8.2f} ms each")
    out['fam ' + k] = [round(v, 1), cnt[k]]
for nm, v in names.most_common(4): print(f"    by name: {v:7.0f} s  {nm[:100]}")
g = [x for x in gaps if x > 1e-3]
out['idle_gaps_s'] = {'>1ms': round(sum(g), 1), '>20ms': round(sum(x for x in g if x > .02), 1), '>100ms': round(sum(x for x in g if x > .1), 1), '>1s': round(sum(x for x in g if x > 1), 1)}
print(f"  idle gaps >1 ms {sum(g):.0f} s; >20 ms {out['idle_gaps_s']['>20ms']:.0f} s; >100 ms {out['idle_gaps_s']['>100ms']:.0f} s; >1 s {out['idle_gaps_s']['>1s']:.0f} s")
if pb:
    nb = len(pb); new = sum(p[2] for p in pb); cached = sum(p[3] for p in pb); hbm = sum(p[4] for p in pb); host = sum(p[5] for p in pb)
    q = sorted(p[7] for p in pb)
    out['prefill'] = {'batches': nb, 'new_seqs': sum(p[1] for p in pb), 'new_tokens': new, 'cached_tokens': cached, 'host_hit_tokens': host, 'hbm_hit_tokens': hbm,
                      'queue_mean': round(sum(q) / nb, 2), 'queue0_pct': round(100 * sum(1 for x in q if x == 0) / nb, 1)}
    print(f"PREFILL batches {nb} ({nb/WIN:.2f}/s), new seqs {out['prefill']['new_seqs']}, new tokens {new} ({new/WIN:.0f}/s, {new/nb:.0f}/batch), hit {100*cached/max(cached+new,1):.2f}%, from host {100*host/max(host+hbm,1):.1f}% of hits; queue mean {sum(q)/nb:.2f} p90 {q[int(.9*nb)]}, empty {out['prefill']['queue0_pct']}%")
if db:
    nd = len(db); r = sorted(x[1] for x in db); hist = collections.Counter(x[1] for x in db)
    out['decode'] = {'lines': nd, 'running_mean': round(sum(r) / nd, 2), 'running_p50': r[nd // 2], 'running_p90': r[int(.9 * nd)], 'accept_len': round(sum(x[2] for x in db) / nd, 3),
                     'gen_tok_s_mean': round(sum(x[3] for x in db) / nd, 1), 'queue_mean': round(sum(x[4] for x in db) / nd, 2),
                     'running_hist_pct': {str(k): round(100 * v / nd, 1) for k, v in sorted(hist.items())}}
    print(f"DECODE lines {nd}: running mean {sum(r)/nd:.2f} p50 {r[nd//2]} p90 {r[int(.9*nd)]} max {r[-1]}; accept {out['decode']['accept_len']}; gen tok/s mean {out['decode']['gen_tok_s_mean']}; queue mean {out['decode']['queue_mean']}")
print('JSON ' + json.dumps(out))
