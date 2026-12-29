"""Pair client turns and compare time-weighted overlap of other generation streams.

Run on two profile_export.jsonl files from the same replay. This conditions on
an outcome. It cannot identify a causal treatment effect of scheduling.
"""
import bisect
import collections
import json
import random
import statistics as st
import sys


def collect(path):
    requests = {}
    single = []
    counted = 0
    with open(path) as src:
        for line in src:
            r = json.loads(line)
            d, m = r['metadata'], r.get('metrics') or {}
            if d.get('was_cancelled') or d.get('benchmark_phase') != 'profiling':
                continue
            def metric(key):
                return (m.get(key) or {}).get('value') or 0
            ttft, length = metric('time_to_first_token') / 1000, metric('output_sequence_length')
            itl = metric('inter_token_latency')
            speed = metric('output_token_throughput_per_user') or (1000 / itl if itl > 0 else 0)
            start = d['request_start_ns'] / 1e9 + ttft
            end = d['request_end_ns'] / 1e9
            if length > 0 and ttft:
                counted += 1
                if metric('http_req_chunks_received') == 1:
                    single.append(length)
            if not (ttft and length and start < end):
                continue
            k = tuple(d[x] for x in ('conversation_id', 'turn_index', 'source_trace_id',
                                     'source_outer_idx', 'agent_depth'))
            if k in requests:
                raise ValueError("Duplicate client key")
            requests[k] = start, end, speed, length, ttft, metric('input_sequence_length')
    print('complete, one read, one read with >5 output tokens, median and max among one-read',
          counted, len(single), sum(x > 5 for x in single),
          st.median(single) if single else None, max(single, default=None))
    anchor = min(x[0] for x in requests.values())
    def integral(i):
        times = sorted(v[i] for v in requests.values())
        cum = [0]
        for t in times:
            cum.append(cum[-1] + (t - anchor))
        def step(t):
            j = bisect.bisect_left(times, t)
            return j * (t - anchor) - cum[j]
        return step
    begin, finish = integral(0), integral(1)
    def overlap(s, t):
        return (begin(t) - begin(s) - finish(t) + finish(s)) / (t - s)
    result = {k: (*v, overlap(*v[:2])) for k, v in requests.items() if v[2] > 0}
    return result


def quant(xs):
    return st.quantiles(xs, n=10, method='inclusive')[0]


def detail(x, y, label, ks):
    if len(ks) < 3:
        return
    means = [st.mean(z[k][-1] for k in ks) for z in (x, y)]
    speeds = [[z[k][2] for k in ks] for z in (x, y)]
    ratios = [x[k][2] / y[k][2] for k in ks]
    print(label, len(ks), *[round(v, 2) for v in (*means, *map(quant, speeds),
          *map(st.median, speeds), 100 * (st.median(ratios) - 1),
          st.mean(x[k][5] for k in ks) / 1000, st.mean(x[k][3] for k in ks))])


def bootstrap(x, y, keys):
    groups = collections.defaultdict(list)
    for k in keys:
        groups[k[0]].append(k)
    buckets = list(groups.values())
    rng = random.Random(29)
    d = []
    for _ in range(1000):
        sample = [k for g in rng.choices(buckets, k=len(buckets)) for k in g]
        if len(sample) >= 2:
            a,b = [quant([z[k][2] for k in sample]) for z in (x, y)]
            d.append(100 * (a / b - 1))
    q = st.quantiles(d, n=40, method='inclusive')
    print('conversations', len(buckets), 'P90 difference percent 95% interval',
          round(q[0], 2), round(q[-1], 2))


if __name__ == '__main__':
    x, y = map(collect, sys.argv[1:3])
    keys = sorted(x.keys() & y.keys())
    print('set n activeA activeB p90A p90B medianA medianB medianPairedChangePct meanInputK meanOutput')
    detail(x, y, 'shared', keys)
    bootstrap(x, y, keys)
    for name, fn in [('fewer', lambda t: t < -1), ('similar', lambda t: abs(t) <= 1),
                     ('more', lambda t: t > 1)]:
        ks = [k for k in keys if fn(x[k][-1] - y[k][-1])]
        detail(x, y, name, ks)
        detail(x, y, name+'-long', [k for k in ks if min(x[k][3], y[k][3]) >= 1024])
    for low, high in [(0,4),(4,8),(8,12),(12,10000)]:
        ks = [k for k in keys if all(low <= z[k][-1] < high for z in (x,y))]
        detail(x,y, f'both-{low}-{high}',ks)
