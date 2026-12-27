"""Long output tail and wall time across dflash2 boundaries on both decoders.

Compare same-length turns in the common time window, requiring both decoders
in both arms to keep stepping. Select slow turns by each arm's own client
rate and repeat on the other arm's selected turns. Aggregate the union of
their streaming intervals without double counting steps. No server affinity
is assumed. Ignore steps crossing a turn boundary when no turn covers the
whole step. Queue-empty intervals come from first-core PJRT logs.
"""
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
from pathlib import Path
from statistics import mean
import sys

from decoder_gaps import EXE, sec


def events(name, role, a, b):
    start = prev = queued = None
    steps = []
    pos = 0
    totals = [0.] * 6
    with gzip.open('stall/' + name + '.' + role + '.gz') as f:
        for line in f:
            if b'0x0x0_TC0)Executables' not in line or not (m := EXE.match(line)):
                continue
            t = sec(m[1]) + int(m[2]) / 1e6
            if not a-1 <= t < b+1:
                continue
            if m[3] == b'Start':
                if int(m[5]) == 1:
                    queued = t
                continue
            op = m[4] or b''
            kind = 2
            if op.startswith(b'unquant_'):
                kind = min(2, pos)
                pos += 1
            if prev is not None:
                delay = min(t, max(prev, queued or prev)) - prev
                totals[kind + 3] += 1000 * delay
                totals[kind] += 1000 * (t - prev - delay)
            prev, queued = t, None
            if op.startswith(b'dflash2_'):
                if start is not None:
                    elapsed = (t-start)*1000
                    assert abs(elapsed - sum(totals)) < .001
                    steps.append((start, t, elapsed, int(pos != 2), *totals))
                pos, start, totals = 0, t, [0.] * 6
    assert steps
    return steps


def turns(n, a, b, roles):
    seen = [Counter(int(r[1]) for r in data) for data in roles]
    data = {}
    with Path('perreq', n+'.jsonl').open() as records:
        for line in records:
            r = json.loads(line)
            d, m = r['metadata'], r['metrics']
            if d['benchmark_phase'] != 'profiling' or d.get('was_cancelled'):
                continue
            def val(k):
                return (m.get(k) or {}).get('value') or 0
            length = val('output_sequence_length')
            ttft = val('time_to_first_token')
            itl = val('inter_token_latency')
            rate = val('output_token_throughput_per_user') or (1000/itl if itl > 0 else 0)
            s = d['request_start_ns']/1e9 % 86400 + ttft/1000
            t = d['request_end_ns']/1e9 % 86400
            if not (a <= s < t < b and rate > 0 and ttft and length >= 1024 and t-s >= 2):
                continue
            if not all(c[q] >= 15 for c in seen for q in range(int(s), math.ceil(t))):
                continue
            k = tuple(d[x] for x in ('conversation_id','turn_index','source_trace_id',
                                      'source_outer_idx','agent_depth'))
            assert k not in data
            data[k] = s, t, length, rate
    return data


def group(name, label, keys, turns, roles):
    intervals = sorted(turns[k][:2] for k in keys)
    starts = [x for x,y in intervals]
    stop = []
    for _, t in intervals:
        stop.append(max(stop[-1], t) if stop else t)
    periods = [r for data in roles for r in data if (j:=bisect_right(starts, r[0])-1)>=0
               and r[1] <= stop[j]]
    print(name, label, len(keys), 'mean_rate', round(mean(turns[k][3] for k in keys),2),
          'steps', len(periods), 's', round(sum(v[2] for v in periods)/1000,2),
          'excess20_s', round(sum(max(0,v[2]-20) for v in periods)/1000,3))
    for low, high in ((0,20),(20,40),(40,1e9)):
        part = [v for v in periods if low < v[2] <= high]
        if part:
            print(' ', low, len(part), sum(r[3] for r in part),
                  *[round(mean(col),3) for col in (list(zip(*part))[2:3]+list(zip(*part))[4:])])


if __name__ == '__main__':
    names = sys.argv[1:]
    assert len(names) == 2
    bounds = [tuple(map(sec, Path('stall', n + '.collect.txt').read_text().split()[2:5:2]))
              for n in names]
    duration = 3600 if min(y - x for x,y in bounds) >= 3600 else 900
    a, b = max(x for x,_ in bounds) + 180, min(x for x,_ in bounds) + duration
    assert b > a
    with ProcessPoolExecutor(4) as pool:
        jobs = {n: [pool.submit(events,n,role,a,b) for role in ('decode','decode2')] for n in names}
        roles = {n: [j.result() for j in jobs[n]] for n in names}
    data = {n: turns(n,a,b,roles[n]) for n in names}
    x,y = data.values()
    common = sorted(k for k in x.keys() & y.keys() if x[k][2] == y[k][2])
    print('common', len(common), 'lower_ms steps irregular mean_ms target draft other gap_target gap_draft gap_other')
    for label in [*names, 'all']:
        keys = common if label=='all' else sorted(common,key=lambda k:data[label][k][3])[:len(common)//10]
        for n in names:
            group(n, label, keys, data[n], roles[n])
