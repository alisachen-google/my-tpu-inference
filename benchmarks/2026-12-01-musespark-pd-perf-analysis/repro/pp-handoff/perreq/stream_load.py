"""Reweight client interactivity to a common distribution of simultaneous streams.

Use on matched replays with the same chip count. For each streamed turn, integrate
the number of ongoing responses and their input lengths from first token to end.
Client buffering, load imbalance across decoders and the end time itself can affect
these proxies. This is a descriptive comparison, not a causal decomposition.
"""
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys


def load(name):
    rows = {}
    with Path('perreq', name + '.jsonl').open() as f:
        for line in f:
            obj = json.loads(line)
            d, m = obj['metadata'], obj['metrics']
            if d['benchmark_phase'] != 'profiling' or d.get('was_cancelled'):
                continue

            def val(k):
                return (m.get(k) or {}).get('value') or 0

            start = d['request_start_ns'] + round(val('time_to_first_token') * 1e6)
            end = d['request_end_ns']
            itl = val('inter_token_latency')
            rate = val('output_token_throughput_per_user') or (1000 / itl if itl else 0)
            key = tuple(d[k] for k in ('conversation_id', 'turn_index', 'source_trace_id',
                                       'source_outer_idx', 'agent_depth'))
            if key in rows:
                raise ValueError('duplicate turn')
            rows[key] = (start, end, val('input_sequence_length'), val('output_sequence_length'), rate)
    meta = json.loads(Path('stall', name + '.summary.json').read_text())
    if len(rows) != meta['num_requests_successful'] or meta['request_accounting']['records_error_dropped']:
        raise ValueError('incomplete records')
    events = defaultdict(lambda: [0, 0])
    for a, b, size, _, _ in rows.values():
        if b > a:
            for t, sign in ((a, 1), (b, -1)):
                events[t][0] += sign
                events[t][1] += sign * size
    area = {}
    n = length = prev = ss = ts = 0
    for t in sorted(events):
        ss += (t-prev)*n
        ts += (t-prev)*length
        area[t] = ss, ts
        n += events[t][0]
        length += events[t][1]
        prev = t
    assert n == length == 0
    result = {}
    for key, (a, b, size, out, rate) in rows.items():
        if b-a < 10**7 or rate <= 0:
            continue
        streams, tokens = ((y-x)/(b-a) for x, y in zip(area[a], area[b]))
        result[key] = (streams, tokens, size, out, rate)
    return result


def p90(grid, weights):
    # A cell gets the same total mass on each arm, including ties.
    points = sorted((rate, target/len(grid[k])) for k, target in weights.items() for rate in grid[k])
    target_mass = .1*sum(weights.values())
    cum = 0
    for rate, weight in points:
        cum += weight
        if cum >= target_mass:
            return round(rate, 2)


def compare(names):
    if len(set(names)) < 2:
        raise ValueError('need two or more arms')
    arms = [load(n) for n in names]
    common = set.intersection(*(set(a) for a in arms))
    keys = [k for k in common if len({a[k][3] for a in arms}) == 1]
    print('matched valid, equal output, at least 10ms', len(keys))
    for name, arm in zip(names, arms):
        print(name, 'average streams, input tokens in flight, share at 20+',
              round(mean(arm[k][0] for k in keys), 2), round(mean(arm[k][1] for k in keys)),
              round(100*mean(arm[k][0] >= 20 for k in keys), 2))
    for dims in ('none', 'streams', 'streams+toks', 'streams+toks+lengths'):
        grids = []
        for a in arms:
            grid = defaultdict(list)
            for k in keys:
                streams, tokens, size, out, speed = a[k]
                group = () if dims == 'none' else (int(streams/2),)
                if 'toks' in dims:
                    group += (int(tokens/500000),)
                if 'lengths' in dims:
                    group += (bisect_right([64000, 200000], size), bisect_right([256, 1024], out))
                grid[group].append(speed)
            grids.append(grid)
        weights = {k: min(len(g[k]) for g in grids) for k in set.intersection(*(set(g) for g in grids))}
        weights = {k: v for k, v in weights.items() if v >= 10}
        if weights:
            print(dims, 'bins', len(weights), 'effective pairs', sum(weights.values()),
                  'P90', *(p90(g, weights) for g in grids))


if __name__ == '__main__':
    compare(sys.argv[1:])
