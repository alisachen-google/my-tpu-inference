"""cachedturn_phases.py [run ...] [--rows] [--one RUN:ROUND:PROMPT] [--rounds 2-6]

Per-phase wall time of ONE cached 130K-token request (sent one at a time) in the three KV checks
  w8kvch       PP prefill, the decode keeps nothing        (j-ab99436c-63b3-4315-a035)
  w8kvsh       PP prefill, older tree, the decode keeps    (j-87f23946-fa47-4ac2-a883)
  w8kvchs128k  SP+EP prefill                               (j-eb6129b7-76db-4354-8a93)
Prints median / p90 / n per phase and run, the cut of the closing transfer (w8kvch), and with --rows one line
per request.  --one prints every anchor of one request.

Inputs, all under ../stall (STALL=<dir> overrides):
  ct_<run>.bench.*.txt     KVVAL lines of the client with the container-runtime timestamp of each line
  ct_<run>.{p,d}.cri.gz    every non-device line of the prefill / decode pod in the test window, same timestamps
  <run>.{prefill,decode}.gz (+ ct_* device tails)  device launch lines (tpu_pjrt_client, microsecond stamps)

Clocks: client, prefill and decode pods are three nodes; a phase that spans two pods assumes their clocks agree.
Phase 6 (prefill log stamp -> decode device stamp) and phase 9 (decode device stamp -> client stamp) come out at
-2 to +3 ms, which bounds the disagreement.  Requests that overlap the once-a-minute health check (a 1-token
request through both engines) are left out; requests the prefill recomputed (over twice the median) are listed apart.
Anchors
  start      client: the print of the request before (requests are sequential, KVVAL_CONC=1)
  offer      decode log: [dram-offload-trace] ev=store_offer            (request tokenized, at the decode scheduler)
  decision / pulled / boot   prefill log: ev=recall_decision / recall_done / bootstrap
  launch, result, release    prefill log: "PP prefill row released ... launch->result, result->release" (first stage)
  fwd0, fwd1 prefill device log: first *_fwd start, last *_fwd complete (all stages)
  xfer0      prefill log: first raiden_pool_reshard_senders_dispatched of the room, its line stamp minus controller_total_ms
  dec0       decode device log: first launch of the request;  tok1: first unquant_*_fwd complete;  dec1: last launch complete
  end        client: the print of this request
"""
import sys, re, gzip, os, json, collections, statistics

STALL = os.environ.get('STALL', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'stall'))
RUNS = {
    'w8kvch': dict(kind='pp', bench='ct_w8kvch.bench.2588b.txt', pdev=['w8kvch.prefill.gz'], ddev=['w8kvch.decode.gz']),
    'w8kvsh': dict(kind='pp', bench='ct_w8kvsh.bench.gt6jx.txt', pdev=['w8kvsh.prefill.gz', 'ct_w8kvsh.0.devtail.gz'],
                   ddev=['w8kvsh.decode.gz', 'ct_w8kvsh.1.devtail.gz']),
    'w8kvchs128k': dict(kind='sp', bench='ct_w8kvchs128k.bench.x7lnv.txt', pdev=['ct_w8kvchs128k.p.dev.gz'],
                        ddev=['w8kvchs128k.decode.gz']),
}
PAGE = 256


def cri(s):  # 2026-12-22T21:28:36.138142473Z -> seconds of day
    return int(s[11:13]) * 3600 + int(s[14:16]) * 60 + float(s[17:-1])


def hms(t):
    return '%02d:%02d:%06.3f' % (t // 3600, t % 3600 // 60, t % 60) if t is not None else '-'


def bench(path):
    """[(round, prompt, prompt_tokens, cached, secs, start, end)] for every KVVAL line."""
    out, prev = [], None
    for l in open(path):
        p = l.split()
        if len(p) < 4 or not p[3].startswith('KVVAL'):
            continue
        t = cri(p[0])
        m = re.search(r'KVVAL round(\d+) (\d+) prompt_tokens=(\d+) cached=(\d+) secs=([\d.]+)', l)
        if m:
            r, i, pt, c, s = int(m[1]), int(m[2]), int(m[3]), int(m[4]), float(m[5])
            st = prev if prev is not None and abs((t - prev) - s) < 0.2 else t - s
            out.append(dict(round=r, prompt=i, ptok=pt, cached=c, secs=s, start=st, end=t, start_exact=st == prev))
        prev = t
    return out


def devlog(paths, t0, t1, keep=None):
    """{device: [(start, end, name)]} for launches ending in [t0, t1]; Start/Complete paired per device in order."""
    rx = re.compile(r'I\d{4} (\d\d):(\d\d):(\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
    Q = collections.defaultdict(collections.deque); last = {}; out = collections.defaultdict(list); tmax = 0.0; seen = 0.0
    for path in paths:
        skip_to = tmax
        for l in gzip.open(os.path.join(STALL, path), 'rt', errors='ignore'):
            if l[:1] != 'I' or 'Executables' not in l:
                continue
            m = rx.match(l)
            if not m:
                continue
            t = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])
            seen = max(seen, t)
            if t <= skip_to or t < t0 - 30:
                continue
            if t > t1 + 5:
                break
            tmax = max(tmax, t); d = m[4]
            if m[5] == 'Start':
                Q[d].append(t)
            elif Q[d]:
                s = max(Q[d].popleft(), last.get(d, 0.0)); last[d] = t
                if t >= t0 and (keep is None or d in keep):
                    out[d].append((s, t, (m[6] or '?').replace('tt_jit_', '')))
    out['_seen'] = seen
    return out


def crilines(path):
    out = []
    for l in gzip.open(os.path.join(STALL, path), 'rt', errors='ignore'):
        sp = l.find(' ')
        try:
            out.append((cri(l[:sp]), l[sp + 10:].rstrip('\n')))
        except ValueError:
            pass
    return out


def within(seq, a, b):
    import bisect
    lo = bisect.bisect_left(seq, (a,)); hi = bisect.bisect_right(seq, (b, '\uffff'))
    return seq[lo:hi]


def analyse(run):
    cfg = RUNS[run]; reqs = bench(os.path.join(STALL, cfg['bench']))
    t0 = min(r['start'] for r in reqs) - 1; t1 = max(r['end'] for r in reqs) + 1
    P = crilines('ct_%s.p.cri.gz' % run); D = crilines('ct_%s.d.cri.gz' % run)
    pdev = devlog(cfg['pdev'], t0, t1); ddev_all = devlog(cfg['ddev'], t0, t1)
    pcover = pdev.pop('_seen'); dcover = ddev_all.pop('_seen')
    d0 = sorted(ddev_all)[0]; ddev = ddev_all[d0]
    pflat = sorted((s, e, n, d) for d, v in pdev.items() for s, e, n in v)
    for r in reqs:
        a, b = r['start'], r['end']; r['tail'] = r['ptok'] - r['cached']
        # ---- decode device: launches of this request
        L = [x for x in within(ddev, a + 0.1, b + 0.02)]
        if L and b <= dcover:
            r['dec0'] = L[0][0]; r['dec1'] = max(e for s, e, n in L if e <= b + 0.02)
            u = [x for x in L if x[2].startswith('unquant_') and x[2].endswith('_fwd')]
            if u:
                r['tok1'] = u[0][1]
                top = collections.Counter(n for s, e, n in u).most_common(1)[0]
                r['steps'] = top[1]; r['step_ms'] = 1000 * (r['dec1'] - r['dec0']) / top[1]
            r['dec_first'] = L[0][2]
        # ---- prefill device
        F = [x for x in within(pflat, a, r.get('dec0', b)) if x[2].endswith('_fwd') and 'dflash' not in x[2]]
        A = [x for x in within(pflat, a + 0.02, r.get('dec0', b))]
        if F and b <= pcover:
            r['fwd0'] = F[0][0]; r['fwd1'] = max(e for s, e, n, d in F); r['pdev0'] = A[0][0]
            per = collections.OrderedDict()
            for s, e, n, d in F:
                per.setdefault(d, [s, e]); per[d][1] = max(per[d][1], e)
            r['stages'] = [(d, v[0], v[1]) for d, v in per.items()]
        # ---- prefill / decode text lines
        for t, l in within(D, a - 0.01, b + 0.01) + within(P, a - 0.01, b + 0.01):
            if 'health_generate' in l or 'HEALTH_CHECK' in l or 'room=0 ' in l:
                r['health'] = True
        for t, l in within(D, a - 0.01, b + 0.01):
            if 'ev=store_offer' in l and 'offer' not in r and 'room=0 ' not in l:
                r['offer'] = t; r['room'] = re.search(r'room=(\d+)', l)[1]
                r['offer_reason'] = re.search(r'reason=(\S+)', l)[1]; r['offered_pages'] = int(re.search(r'offered_pages=(\d+)', l)[1])
            elif 'this decode holds' in l:
                m = re.search(r'holds (\d+) tokens, receives (\d+) pages', l); r['dec_holds'] = int(m[1]); r['dec_recv_pages'] = int(m[2])
            elif '] INFO:' in l and 'chat/completions' in l and t > a + 0.1:
                r['d_http'] = t
        parts = []
        for t, l in within(P, a - 0.01, b + 0.01):
            room = r.get('room')
            if 'dram-offload-trace' in l and room and ('room=' + room) in l:
                ev = re.search(r'ev=(\w+)', l)[1]
                r.setdefault({'recall_offer': 'r_offer', 'recall_eval': 'r_eval', 'recall_decision': 'decision',
                              'recall_done': 'pulled', 'bootstrap': 'boot', 'admit': 'admit'}.get(ev, 'x_' + ev), t)
                if ev == 'recall_eval':
                    m = re.search(r'offered=(\d+) device=(\d+) host=(\d+)', l); r['recall_eval'] = (int(m[1]), int(m[2]), int(m[3]))
                if ev == 'recall_done':
                    r['recall_pages'] = int(re.search(r'pages=(\d+)', l)[1])
            elif 'PP prefill row released' in l and 'HEALTH_CHECK' not in l and t > a + 0.1 and 'release' not in r:
                m = re.search(r'launch->result ([\d.]+) ms, result->release ([\d.]+) ms, hold ([\d.]+) ms', l)
                r['release'] = t; r['result'] = t - float(m[2]) / 1e3; r['launch'] = t - float(m[3]) / 1e3
            elif l.startswith('{') and 'senders_dispatched' in l and room and room in l:
                j = json.loads(l)
                parts.append(dict(id=j['req_id'], logged=t, ctl=j['controller_total_ms'] / 1e3, plan=j['plan_build_ms'] / 1e3,
                                  arm=j['receiver_arm_rpc_ms'] / 1e3, disp=j['sender_dispatch_ms'] / 1e3,
                                  pages=j['destination_pages'] // max(1, j['transferred_pools']), swa=j['req_id'].startswith('swa')))
            if 'Prefill batch' in l and r.get('result') is None and t > a + 0.05:
                m = re.search(r' (PP\d) PID', l)
                if m: r.setdefault('pb', {})[m[1]] = t   # last line of each stage (the last chunk's)
            if 'Prefill batch' in l and '#cached-token' in l and 'pbatch' not in r and t > a + 0.05:
                r['pbatch'] = t; r['host_hit'] = int(re.search(r'#host-hit-token: (\d+)', l)[1]); r['hbm_hit'] = int(re.search(r'#hbm-hit-token: (\d+)', l)[1])
            elif '] INFO:' in l and 'chat/completions' in l and t > a + 0.1:
                r['p_http'] = t
            elif l.startswith('INFO:') and 'chat/completions' in l and t > a + 0.1:
                r['router'] = t
            elif 'ev=push_done' in l and t > a:
                r.setdefault('pushes', []).append((t, float(re.search(r'secs=([\d.]+)', l)[1]), int(re.search(r'len=(\d+)', l)[1])))
        fa = [p for p in parts if not p['swa']]
        if fa:
            r['parts'] = fa; r['xfer0'] = fa[0]['logged'] - fa[0]['ctl']; r['xfer_last'] = max(p['logged'] for p in parts)
            r['swa_pages'] = sum(p['pages'] for p in parts if p['swa'])
    return reqs


def phases(r, kind):
    """Ordered {phase: seconds}; None where an anchor is missing."""
    g = r.get; d = collections.OrderedDict()
    def span(k, x, y):
        d[k] = (g(y) - g(x)) if g(x) is not None and g(y) is not None else None
    if kind == 'pp':
        span('1 arrive: client send -> decode scheduler has it (store_offer)', 'start', 'offer')
        span('2 recall: offer -> prefill bootstrap', 'offer', 'boot')
        span('  2a offer -> pull decision', 'offer', 'decision')
        span('  2b pull from decode host store (decision -> recall_done)', 'decision', 'pulled')
        span('  2c recall_done -> bootstrap', 'pulled', 'boot')
        span('3 bootstrap -> row launch (admit, load-back issued)', 'boot', 'launch')
        span('4 tail forward: launch -> result (8 stages)', 'launch', 'result')
        span('  4x device: first fwd start -> last fwd complete', 'fwd0', 'fwd1')
        span('5 KV transfer: result -> row released', 'result', 'release')
        span('  5a result -> first transfer coordinated (stages close)', 'result', 'xfer0')
        span('  5b first transfer coordinated -> last one dispatched', 'xfer0', 'xfer_last')
        span('  5c last dispatched -> released', 'xfer_last', 'release')
        span('6 released -> decode first launch (admit)', 'release', 'dec0')
    else:
        span('1-3 arrive + prefix found + load-back issued: client send -> first prefill launch', 'start', 'pdev0')
        span('4 tail forward: first prefill launch -> last fwd complete', 'pdev0', 'fwd1')
        span('5-6 KV transfer + decode admit: fwd complete -> decode first launch', 'fwd1', 'dec0')
    span('7 decode first launch -> first step done (first token)', 'dec0', 'tok1')
    span('8 first token -> last decode launch done', 'tok1', 'dec1')
    span('9 last launch -> client has the response', 'dec1', 'end')
    span('TOTAL client', 'start', 'end')
    d['(prefill pod: client send -> prefill HTTP 200)'] = (g('p_http') - g('start')) if g('p_http') else None
    return d


def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(round(q * (len(v) - 1))))] if v else None


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    rows = '--rows' in sys.argv; one = None; lo, hi = 2, 6
    for i, a in enumerate(sys.argv):
        if a == '--one': one = sys.argv[i + 1]
        if a == '--rounds': lo, hi = map(int, sys.argv[i + 1].split('-'))
    args = [a for a in args if a in RUNS] or list(RUNS)
    if one:
        args = [one.split(':')[0]]
    res = {}
    for run in args:
        reqs = analyse(run); kind = RUNS[run]['kind']; res[run] = (reqs, kind)
        if one:
            _, rr, pp = one.split(':')
            r = next(x for x in reqs if x['round'] == int(rr) and x['prompt'] == int(pp))
            for k in ('start', 'offer', 'r_offer', 'r_eval', 'decision', 'pulled', 'boot', 'admit', 'launch', 'pdev0', 'fwd0', 'fwd1', 'pbatch',
                      'result', 'xfer0', 'xfer_last', 'release', 'p_http', 'dec0', 'tok1', 'dec1', 'd_http', 'router', 'end'):
                if r.get(k) is not None: print(f'  {k:10s} {hms(r[k])}  +{r[k]-r["start"]:.3f}')
            print('  ', {k: r[k] for k in ('round', 'prompt', 'ptok', 'cached', 'tail', 'secs', 'room', 'recall_eval', 'recall_pages', 'host_hit',
                                           'hbm_hit', 'steps', 'step_ms', 'dec_first', 'dec_holds', 'dec_recv_pages', 'swa_pages') if k in r})
            for d, s, e in r.get('stages', []): print(f'   stage device {d}: fwd {hms(s)} -> {hms(e)}')
            for p in r.get('parts', []): print('   part', p['id'].split('.')[-1] if '.' in p['id'] else 'closing', f"pages {p['pages']}  coordinated {hms(p['logged']-p['ctl'])}  "
                                                 f"plan {1e3*p['plan']:.0f} arm {1e3*p['arm']:.0f} dispatch {1e3*p['disp']:.0f} ms  dispatched {hms(p['logged'])}")
            for t, s, n in r.get('pushes', []): print(f'   push to the decode host store done {hms(t)} secs={s} len={n}')
            for k, v in phases(r, kind).items(): print(f'  {k:75s} {v if v is None else round(v, 3)}')
            return
    for run in args:
        reqs, kind = res[run]
        allsel = [r for r in reqs if lo <= r['round'] <= hi and r['cached'] > 0]
        sel = [r for r in allsel if not r.get('health')]
        print(f'\n{run}: {len(allsel)} cached requests in rounds {lo}-{hi}; {len(allsel) - len(sel)} overlap the once-a-minute health check '
              f'(a 1-token request through both engines) and are left out; client secs of those left out: '
              f'{sorted(r["secs"] for r in allsel if r.get("health"))}')
        slow = [r for r in sel if r['secs'] > 2 * statistics.median(x['secs'] for x in sel)]
        fast = [r for r in sel if r not in slow]
        print(f'=== {run} ({kind}): cached requests of rounds {lo}-{hi}: {len(sel)}; {len(slow)} of them over twice the median '
              f'(listed apart); tail tokens median {statistics.median(r["tail"] for r in fast):.0f} '
              f'({min(r["tail"] for r in fast)}-{max(r["tail"] for r in fast)}); prompt {statistics.median(r["ptok"] for r in fast):.0f}; '
              f'decode steps median {statistics.median([r["steps"] for r in fast if "steps" in r] or [0]):.0f}, '
              f'{statistics.median([r["step_ms"] for r in fast if "step_ms" in r] or [0]):.2f} ms a step')
        for label, grp in (('', fast), ('SLOW ', slow)):
            if not grp: continue
            cols = collections.OrderedDict()
            for r in grp:
                for k, v in phases(r, kind).items():
                    cols.setdefault(k, [])
                    if v is not None: cols[k].append(v)
            print(f'  {label}{"phase":76s} {"median":>7s} {"p90":>7s} {"min":>7s} {"max":>7s} {"n":>4s}')
            for k, v in cols.items():
                if v: print(f'  {label}{k:76s} {statistics.median(v):7.3f} {pct(v, 0.9):7.3f} {min(v):7.3f} {max(v):7.3f} {len(v):4d}')
        if kind == 'pp':
            cut = collections.Counter(len(r['parts']) for r in fast if 'parts' in r)
            print('  full-attention transfers per request (parts + closing):', dict(cut))
            byp = collections.defaultdict(list); gaps = []; rate = []; rate_part = []
            for r in fast:
                ps = r.get('parts') or []
                for i, p in enumerate(ps):
                    nxt = (ps[i + 1]['logged'] - ps[i + 1]['ctl']) if i + 1 < len(ps) else r.get('release')
                    key = ('part %d' % i) if i + 1 < len(ps) else 'closing'
                    if nxt is None: continue
                    byp[key].append((p['pages'], p['ctl'], nxt - p['logged'], nxt - (p['logged'] - p['ctl'])))
                    if i + 1 < len(ps) and p['pages']:
                        rate_part.append(p['pages'] * PAGE / (nxt - (p['logged'] - p['ctl'])))
                if ps and r.get('release'):
                    rate.append(sum(p['pages'] for p in ps) * PAGE / (r['release'] - r['xfer0']))
            for key in sorted(byp):
                v = byp[key]
                print(f'    {key:8s} n {len(v):3d}  pages median {statistics.median(x[0] for x in v):5.0f}  coordination {1e3*statistics.median(x[1] for x in v):6.1f} ms'
                      f'  dispatched -> next coordinated (or released) {1e3*statistics.median(x[2] for x in v):6.1f} ms (p90 {1e3*pct([x[2] for x in v], .9):.1f})'
                      f'  whole {1e3*statistics.median(x[3] for x in v):6.1f} ms')
            if rate:
                print(f'    tokens/s while one request lands (first transfer coordinated -> row released): median {statistics.median(rate):,.0f}, '
                      f'p90-low {pct(rate, .1):,.0f}; per 256-page part incl. its coordination: median {statistics.median(rate_part or [0]):,.0f}')
        if kind == 'pp':
            fw = [1e3 * (e - s0) for r in fast for d, s0, e in r.get('stages', [])]
            hop = [1e3 * (b[1] - a[1]) for r in fast for a, b in zip(r.get('stages', []), r.get('stages', [])[1:])]
            ch = [1e3 * (y - x) for r in fast for x, y in zip(sorted(r.get('pb', {}).values()), sorted(r.get('pb', {}).values())[1:])]
            span = [max(r['pb'].values()) - min(r['pb'].values()) for r in fast if len(r.get('pb', {})) == 8]
            print(f'  tail walk: a stage holds the chunk {statistics.median(fw):.1f} ms (first fwd start -> last fwd complete on its device), next stage starts '
                  f'{statistics.median(hop):.1f} ms after the one before; after the result each stage logs its batch result '
                  f'{statistics.median(ch):.1f} ms after the stage before, {statistics.median(span):.3f} s from first to last stage (n {len(span)})')
            rec = [r['recall_pages'] * PAGE / (r['pulled'] - r['decision']) for r in fast if 'recall_pages' in r and 'decision' in r]
            if rec: print(f'  recall pull: {statistics.median(r["recall_pages"] for r in fast if "recall_pages" in r):.0f} pages from the decode host store, '
                          f'{statistics.median(rec):,.0f} tokens/s (decision -> recall_done)')
        why = collections.Counter((r.get('offer_reason'), r['cached'] > 0, r['secs'] > 4) for r in reqs if lo <= r['round'] <= hi)
        print('  decode offer by (reason, client saw cached>0, over 4 s):', dict(why))
        if rows:
            ks = list(phases(sel[0], kind))
            print('  round prompt tail ' + ' | '.join(k.strip()[:14] for k in ks))
            for r in sel:
                print(f"  {r['round']:5d} {r['prompt']:6d} {r['tail']:4d} " + ' '.join('%7s' % ('-' if v is None else '%.3f' % v) for v in phases(r, kind).values()))


if __name__ == '__main__':
    main()
