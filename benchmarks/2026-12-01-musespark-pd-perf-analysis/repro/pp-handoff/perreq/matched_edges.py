"""Decompose the matched gap_other column of decode_context or decode_pair_context.

Report ms/step, frequency, and long intervals per step. "Next" identifies
a program after an empty interval and cannot identify the blocking Python op.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

from decode_context import intervals, summary, windows
from decode_pair_context import combine
from decoder_gaps import sec


def report(name, data, weights):
    print(name, *summary(data, weights), flush=True)
    c = Counter()
    for key, w in weights.items():
        c.update({col: value * w / data[key]['steps'] for col, value in data[key].items()})
    edges = ('index', 'spec', 'stride', 'misc')
    assert abs(sum(c[e + '_gap'] for e in edges) - c['gap_other']) < 1e-5
    for e in edges:
        count = c[e + '_count']
        gap = c[e + '_gap']
        long = c[e + '_long']
        over = c[e + '_over']
        if count:
            print(name, e, *[round(x, 5) for x in (
                gap/c['steps'], long/c['steps'], count/c['steps'], over/c['steps'],
                gap/count, long/over if over else 0)], flush=True)


def matched(names):
    kinds = {Path('stall', n + '.decode2.gz').exists() for n in names}
    assert len(kinds) == 1 and len(set(names)) == len(names) >= 2
    with ProcessPoolExecutor(4) as pool:
        if kinds.pop():
            times = [tuple(map(sec, Path('stall', n + '.collect.txt').read_text().split()[2:5:2]))
                     for n in names]
            assert all(b-a >= 3599 for a, b in times)
            left = max(a for a, _ in times) + 300
            right = min(a for a, _ in times) + 3500
            assert left < right
            jobs = [[pool.submit(intervals, n, role, left-5, right+5)
                     for role in ('decode', 'decode2')] for n in names]
            rows = [combine(n, [j.result() for j in work], left, right) for n, work in zip(names, jobs)]
            level = 'balance'
        else:
            rows = list(pool.map(windows, names))
            level = 'transfers'
    weights = {k: min(r[k]['steps'] for r in rows)
               for k in set.intersection(*(set(r) for r in rows))
               if isinstance(k, tuple) and k[0] == level and min(r[k]['seconds'] for r in rows) >= 5}
    assert weights
    print('name steps irregular running streams Mtokens transfers first second other '
          'gap_first gap_second gap_other gaps_gt5 total_ms')
    print('name next gap_ms/step long_ms/step count/step long_count/step mean_ms mean_long_ms')
    for n, row in zip(names, rows):
        report(n, row, weights)


if __name__ == '__main__':
    matched(sys.argv[1:])
