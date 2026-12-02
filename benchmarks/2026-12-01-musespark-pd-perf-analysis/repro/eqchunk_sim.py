"""eqchunk_sim.py <prefill-batches.tsv> <steady_start_iso>: would cost-equalized chunking cut the PP8 lockstep loss?

Reads one rank's per-batch prefill trace (wall ms, iteration, "total:extend:prefix" per request), keeps the timed
hour, fits a per-batch cost model through the lockstep rule (tick = max cost of the last 8 batches), then re-chunks
the same work under chunk-size policies and reports ticks, mean tick and busy time. Pure Python.

Model: cost(batch) = a0 + a1 * tokens + b * sum(tokens_i * (ctx_i + tokens_i / 2)), ms; ctx_i = prefix of request i.
Policies only split chunks (the co-batching and order seen in the trace are kept); a split piece keeps its request's
other co-batched requests in its first piece.
"""
import sys, datetime, statistics as st

W = 8
def load(path, t0):
    rows = []
    for l in open(path):
        r = l.rstrip('\n').split('\t')
        if len(r) < 3 or not r[2]: continue
        t = float(r[0])
        if not (t0 + 60e3 < t < t0 + 3600e3): continue
        reqs = []
        for x in r[2].split():
            tot, _, pre = x.split(':'); tot = int(tot); pre = int(pre)
            if tot > pre: reqs.append((tot - pre, pre))
        if reqs: rows.append((t, reqs))
    return rows

def feats(reqs):
    T = sum(t for t, _ in reqs)
    P = sum(t * (c + t / 2.0) for t, c in reqs)
    return T, P

def ticks(costs):
    out = []
    for i in range(len(costs)):
        out.append(max(costs[max(0, i - W + 1):i + 1]))
    return out

def fit(rows):
    """Least absolute error of lockstep-predicted tick vs observed interval, coordinate search."""
    F = [feats(r) for _, r in rows]
    iv = [rows[i + 1][0] - rows[i][0] for i in range(len(rows) - 1)]
    idx = [i for i, d in enumerate(iv) if d < 1200]          # drop idle gaps
    def err(a0, a1, b, w=W):
        c = [a0 + a1 * T + b * P for T, P in F]
        e = 0.0
        for i in idx:
            # the interval after launching batch i is the tick that batch i takes part in
            e += abs(max(c[max(0, i - w + 1):i + 1]) - iv[i])
        return e / len(idx)
    best = (60.0, 73.0 / 4096, 0.60 / 1000 / 4096)
    be = err(*best)
    steps = [20.0, 0.004, 0.03e-6]
    for _ in range(40):
        improved = False
        for k in range(3):
            for s in (+1, -1):
                cand = list(best); cand[k] = max(0.0, cand[k] + s * steps[k])
                e = err(*cand)
                if e < be - 1e-6: best, be, improved = tuple(cand), e, True
        if not improved: steps = [x / 2 for x in steps]
        if steps[0] < 0.3: break
    return best, be, err, iv, idx

def rechunk(rows, cap):
    """cap(ctx) -> max tokens of one chunk at that context; returns list of batches (lists of (tokens, ctx))."""
    out = []
    for _, reqs in rows:
        pieces = []                     # per request: list of (tokens, ctx)
        for t, c in reqs:
            p = []; done = 0
            while done < t:
                k = min(t - done, max(128, cap(c + done)))
                p.append((k, c + done)); done += k
            pieces.append(p)
        n = max(len(p) for p in pieces)
        for j in range(n):
            b = [p[j] for p in pieces if j < len(p)]
            out.append(b)
    return out

def merge(rows, big):
    """Merge consecutive single-request full chunks of the same request up to `big` tokens (what-if, extrapolated)."""
    out = []
    for _, reqs in rows:
        if (len(reqs) == 1 and out and len(out[-1]) == 1 and out[-1][0][1] + out[-1][0][0] == reqs[0][1]
                and out[-1][0][0] + reqs[0][0] <= big):
            t0_, c0_ = out[-1][0]; out[-1] = [(t0_ + reqs[0][0], c0_)]
        else:
            out.append(list(reqs))
    return out

def run(batches, model):
    a0, a1, b = model
    c = []
    for reqs in batches:
        T, P = feats(reqs); c.append(a0 + a1 * T + b * P)
    tk = ticks(c)
    return len(c), sum(c) / len(c), sum(tk) / len(tk), sum(tk) / 1000.0

if __name__ == '__main__':
    t0 = datetime.datetime.strptime(sys.argv[2], '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=datetime.timezone.utc).timestamp() * 1000
    rows = load(sys.argv[1], t0)
    model, e, err, iv, idx = fit(rows)
    a0, a1, b = model
    busy = sum(iv[i] for i in idx) / 1000
    print('batches %d  observed busy %.0f s (intervals < 1.2 s), median interval %.0f ms' % (len(rows), busy, st.median(iv)))
    print('fit: a0 %.1f ms  a1 %.2f ms per 1K tokens (%.1f ms per 4096)  b %.3f ms per 1K ctx per 4096 tokens  | mean abs err %.1f ms' % (
        a0, a1 * 1000, a1 * 4096, b * 4096 * 1000, e))
    for w in (1, 4, 8, 12):
        print('   lockstep window %2d: mean abs err %.1f ms' % (w, err(a0, a1, b, w)))
    models = {'fitted': model, 'profile (26 + 74/4096 + 0.60)': (26.0, 74.0 / 4096, 0.60 / 1000 / 4096),
              'config note (70 fixed)': (70.0, 73.0 / 4096, 0.60 / 1000 / 4096)}
    for name, m in models.items():
        A0, A1, B = m
        full0 = A0 + A1 * 4096 + B * 4096 * 2048
        def budget(ms):
            # largest chunk whose cost at context c stays within ms
            def cap(c):
                # A0 + A1 k + B k (c + k/2) <= ms  (solve by scan over 128-token granules)
                k = 4096
                while k > 128 and A0 + A1 * k + B * k * (c + k / 2.0) > ms: k -= 128
                return k
            return cap
        def two(th):
            return lambda c: 4096 if c < th else 2048
        pol = [('today (4096)', lambda c: 4096), ('fixed 2048', lambda c: 2048), ('fixed 1024', lambda c: 1024)]
        for s in (0.1, 0.5, 1.0, 1.5, 2.0, 3.0):
            pol.append(('cost cap, slack %.1f (%.0f ms)' % (s, full0 * (1 + s)), budget(full0 * (1 + s))))
        for th in (200000, 400000):
            pol.append(('2048 above %dK' % (th // 1000), two(th)))
        print('\nmodel: %s  (a0 %.0f, per-4096 %.0f, ctx slope %.2f)' % (name, A0, A1 * 4096, B * 4096 * 1000))
        base = None
        print('  %-30s %8s %10s %10s %9s %8s' % ('policy', 'ticks', 'mean cost', 'mean tick', 'total s', 'vs today'))
        for pn, cap in pol:
            n, mc, mt, tot = run(rechunk(rows, cap), m)
            if base is None: base = tot
            print('  %-30s %8d %10.1f %10.1f %9.0f %+7.1f%%' % (pn, n, mc, mt, tot, 100 * (tot / base - 1)))
        n, mc, mt, tot = run(merge(rows, 8192), m)
        print('  %-30s %8d %10.1f %10.1f %9.0f %+7.1f%%' % ('merge to 8192 (extrapolated)', n, mc, mt, tot, 100 * (tot / base - 1)))
        srt = sorted(rechunk(rows, lambda c: 4096), key=lambda r: feats(r)[1])
        n, mc, mt, tot = run(srt, m)
        print('  %-30s %8d %10.1f %10.1f %9.0f %+7.1f%%' % ('bound: no lockstep (sum own)', n, mc, mc, mc * n / 1000, 100 * (mc * n / 1000 / base - 1)))
