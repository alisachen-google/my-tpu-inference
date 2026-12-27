"""Compare stage 0 in matched seconds of the NAP depth pilot.

Time is relative to each client start, ignoring subsecond skew. Include
a second only if the whole second is covered by unbroken stage alignments
in both runs. Coverage depends on observed completions. This describes
the retained segments only and is not a full-profile speed measurement.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import contextlib
import io
import math
import gzip
import re
import statistics
import runpy
import sys


def expose(item):
    name, limit = item
    clock = Path('stall', name+'.collect.txt').read_text().split()
    sys.argv = ['stagewait.py', 'stall/'+name+'.prefill.gz', clock[2], clock[4]]
    with contextlib.redirect_stdout(io.StringIO()):
        g = runpy.run_path(str(Path(__file__).with_name('stagewait.py')))
    assert g['W'] >= 899
    first, *_, last = g['ORDER']
    al, idx, prev = g['al'], g['idx'], g['prev']
    seconds = defaultdict(Counter)
    def add(key, a, b):
        if b <= a:
            return
        left, right = a-g['A'], b-g['A']
        for i in range(max(0, math.floor(left)), min(900, math.ceil(right))):
            seconds[i][key] += min(right, i+1)-max(left, i)
    occupancy = defaultdict(list)
    pattern = re.compile(rb'full token usage: ([0-9.]+), .*?token usage: ([0-9.]+), '
                         rb'.*?#queue-req: (\d+), .*?#bootstrap-req: (\d+), #inflight-req: (\d+)')
    with gzip.open(g['f'], 'rb') as source:
        for line in source:
            if b'Prefill batch' not in line or b' PP0 ' not in line[:45]:
                continue
            t = int(g['sec'](line[12:20].decode())-g['A'])
            if 0 <= t < 900:
                m = pattern.search(line)
                assert m
                occupancy[t].append(tuple(map(float, m.groups())))
    for k in g['R']:
        span = limit+2
        if any(any(k-i not in idx[d] for i in range(span+1))
               or idx[d][k]-idx[d][k-span] != span for d in g['ORDER']):
            continue
        ready = prev[first][k]
        issue, end, _ = al[first][k]
        launch = max(ready, issue)
        if ready < g['A'] or al[last][k-span][1] > ready or end < launch:
            continue
        if al[last][k-limit-1][1] > launch+0.0001:
            continue
        add('busy', launch, end)
        add('gap', ready, launch)
        # Only the part of the dispatch gap after the oldest result
        # is back. Separate the fully empty pipeline from gaps with work
        # downstream. These overlap counters do not identify host blockers.
        available = max(ready, al[last][k-limit][1])
        drained = max(available, al[last][k-1][1])
        add('empty', drained, launch)
        add('downstream', available, min(drained, launch))
        if launch > available:
            key = 'short' if launch-available < .025 else 'middle' if launch-available < .1 else 'long'
            add(key, available, launch)
        add('tail', ready, min(launch, al[last][k-limit][1]))
        i = int(launch-g['A'])
        pending = sum(al[last][k-j][1] > launch for j in range(1, span))
        seconds[i]['launch'] += 1
        seconds[i]['above8'] += (pending+1 > 8)
        seconds[i]['depth'+str(pending+1)] += 1
    for i, cell in seconds.items():
        values = occupancy.get(i)
        category = 'unobserved'
        if values:
            full, window, queue, boot, flying = map(statistics.mean, zip(*values))
            if queue >= 1:
                category = 'queue_high_kv' if max(full, window) >= .9 else 'queue'
            elif boot >= 1:
                category = 'bootstrap'
            else:
                category = 'low'
        cell[category] = cell['gap'] - cell['tail']
    return {t:c for t,c in seconds.items() if abs(c['busy']+c['gap']-1)<1e-5}


def compare(jobs):
    with ProcessPoolExecutor(2) as pool:
        data = list(pool.map(expose, jobs))
    match = set.intersection(*(set(d) for d in data))
    print('arm start end matched_seconds launches launches_above_8 service_s gap_s tail_s residual_s')
    for a,b in [(0,900),(0,300),(300,900)]:
        window = [i for i in match if a <= i < b]
        for (name,_),values in zip(jobs,data):
            total = Counter()
            for t in window:
                total.update(values[t])
            print(name, a, b, len(window), total['launch'], total['above8'],
                  *[round(total[k],3) for k in ('busy','gap','tail')],
                  round(total['gap']-total['tail'],3))
            for keys in [('empty','downstream'), ('short','middle','long'),
                         ('low','bootstrap','queue','queue_high_kv','unobserved')]:
                assert abs(sum(total[k] for k in keys)-(total['gap']-total['tail'])) < 1e-5
                print(name, {k:round(total[k],3) for k in keys})



if __name__ == '__main__':
    compare([('x27-pp80-1',8), ('x27-pp80-5',12)])
