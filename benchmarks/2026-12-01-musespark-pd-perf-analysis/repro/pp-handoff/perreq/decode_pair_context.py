"""Compare two 1P:2D clients in common wall time, after the first five minutes.

Integrate streamed input lengths across both decoders, then match seconds
on simultaneous requests, active input tokens, transfer counts and imbalance.
The client doesn't know which server served a request, so keep this as a pair
measurement. This also cannot identify prefixes shared within a decoder.
Only use after verifying client and recipe parity.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
from statistics import mean
import sys

from decode_context import intervals, summary
from decoder_gaps import sec
from steady_window import samples


def combine(name, roles, left, right):
    usage = defaultdict(Counter)
    for opened, done, _, prompt, _, ttft, _ in samples(name):
        a = opened / 1e9 % 86400 + ttft
        b = done / 1e9 % 86400
        for s in range(math.floor(a), math.ceil(b)):
            w = max(0, min(s + 1, b) - max(s, a))
            usage[s]['streams'] += w
            usage[s]['tokens'] += w * prompt / 1e6
    bins = defaultdict(Counter)
    for s in range(left, right):
        if not all(s in rows and data[s]['steps'] >= 15 for rows, data in roles):
            continue
        c = usage[s]
        running = []
        for rows, data in roles:
            c.update(data[s])
            r, x = map(mean, zip(*rows[s]))
            running.append(r)
            c['running'] += r
            c['transfer'] += x
        c['seconds'] = 1
        bins['raw'].update(c)
        if abs(c['running'] - c['streams']) > 2:
            continue
        key = (round(c['running'] / 2), int(c['transfer'] // 12))
        bins['load', *key].update(c)
        key += (int(c['tokens'] * 2),)
        bins['context', *key].update(c)
        key += (int(abs(running[0] - running[1]) // 4),)
        bins['balance', *key].update(c)
    return bins


def analyze(names):
    one, two = names
    assert one != two
    times = [tuple(map(sec, Path('stall', n + '.collect.txt').read_text().split()[2:5:2]))
             for n in names]
    assert all(b - a >= 3599 for a, b in times)
    left = max(a for a, _ in times) + 300
    right = min(a for a, _ in times) + 3500
    assert right > left
    with ProcessPoolExecutor(4) as pool:
        jobs = [[pool.submit(intervals, n, role, left-5, right+5)
                 for role in ('decode', 'decode2')] for n in names]
        x, y = [combine(n, [j.result() for j in work], left, right) for n, work in zip(names, jobs)]
    print('name filter steps irregular running streams Mtokens transfers first second other gap_first gap_second gap_other gaps_gt5 total_ms')
    for level in ('raw', 'load', 'context', 'balance'):
        weights = {k: min(x[k]['steps'], y[k]['steps']) for k in x.keys() & y.keys()
                   if (k if isinstance(k, str) else k[0]) == level
                   and min(x[k]['seconds'], y[k]['seconds']) >= 5}
        if weights:
            for n, data in zip(names, (x, y)):
                common = {'raw': data['raw']['steps']} if level == 'raw' else weights
                print(n, level, *summary(data, common), flush=True)


if __name__ == '__main__':
    analyze(sys.argv[1:])
