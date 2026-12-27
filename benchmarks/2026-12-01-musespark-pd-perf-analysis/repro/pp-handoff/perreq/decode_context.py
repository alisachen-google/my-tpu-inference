"""Single-decoder step times at the same estimated streaming prompt load.

Run from ubench-muse with matched 1P:1D names. Sum active input lengths
between first token and completion, weighting fractional seconds. These
client spans can include buffering. Measure the first two unquant intervals
after each dflash2 completion on one core. In steady decode the first precedes
the sampler and the second precedes dflash2. Intervals include dependencies.
Discard buckets where logging is sparse or the client and TP0 counts disagree.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
import gzip
import math
import sys

from decoder_gaps import BATCH, EXE, sec
from steady_window import samples


def intervals(name, role, a, b):
    rows = defaultdict(list)
    bins = defaultdict(Counter)
    prev = tag = None
    empty = pos = 0
    with gzip.open('stall/' + name + '.' + role + '.gz') as f:
        for line in f:
            if b'Decode batch' in line and b' TP0 ' in line[:55] and line.startswith(b'[20'):
                if m := BATCH.search(line):
                    rows[sec(line[12:20])].append((int(m[1]), int(m[2])))
            if b'0x0x0_TC0)Executables' not in line or not (m := EXE.match(line)):
                continue
            s = sec(m[1])
            if not a <= s < b:
                continue
            t = s + int(m[2]) / 1e6
            if m[3] == b'Start':
                if int(m[5]) == 1 and prev is not None:
                    empty = max(0, (t - prev) * 1000)
                continue
            v = bins[s]
            program = m[4] or b''
            if program.startswith(b'unquant_'):
                pos += 1
                tag = 'first' if pos == 1 else 'second' if pos == 2 else 'other'
                v['unquant_count'] += 1
            else:
                tag = 'other'
            if program.startswith(b'dflash2_'):
                v['steps'] += 1
                v['outliers'] += int(pos != 2)
                pos = 0
            if prev is not None and t >= prev:
                # Label queue gaps by the next completion. The label locates
                # a boundary, not the host call responsible for a delay.
                if empty and tag == 'other':
                    edge = ('index' if program.startswith(b'tt_jit_index_copy') else
                            'spec' if program.startswith(b'spec_ops_L267') else
                            'stride' if program.startswith(b'tt_jit_execute_force') else
                            'misc')
                    v[edge + '_count'] += 1
                    v[edge + '_gap'] += empty
                    if empty > 5:
                        v[edge + '_long'] += empty
                        v[edge + '_over'] += 1
                v[tag] += max(0, (t - prev) * 1000 - empty)
                v['gap_' + tag] += empty
                if empty > 5:
                    v['long_gap'] += empty
            prev, empty = t, 0
    return rows, bins


def windows(name):
    assert not Path('stall', name + '.decode2.gz').exists()
    a, b = map(sec, Path('stall', name + '.collect.txt').read_text().split()[2:5:2])
    assert b - a >= 3599
    rows, bins = intervals(name, 'decode', a, b)
    for opened, done, _, prompt, _, ttft, _ in samples(name):
        start = opened / 1e9 % 86400 + ttft
        end = done / 1e9 % 86400
        for s in range(int(start), math.ceil(end)):
            part = min(s + 1, end) - max(s, start)
            bins[s]['streams'] += part
            bins[s]['tokens'] += part * prompt / 1e6
    groups = defaultdict(Counter)
    for s, v in bins.items():
        if not (a + 300 <= s < a + 3500 and s in rows and v['steps'] >= 15):
            continue
        r, x = map(mean, zip(*rows[s]))
        v.update(running=r, transfer=x, seconds=1)
        groups['raw'].update(v)
        if abs(r - v['streams']) > 1.5:
            continue
        for key in [('rows', round(r)),
                    ('tokens', round(r), int(v['tokens'] * 4)),
                    ('transfers', round(r), int(v['tokens'] * 4), int(x // 4))]:
            groups[key].update(v)
    return groups


def summary(groups, weights):
    c = Counter()
    for k, n in weights.items():
        c.update({col: v * n / groups[k]['steps'] for col, v in groups[k].items()})
    durations = ['first', 'second', 'other', 'gap_first', 'gap_second', 'gap_other']
    return [round(c['steps']), round(c['outliers']),
            *[round(c[k] / c['seconds'], 3) for k in ('running', 'streams', 'tokens', 'transfer')],
            *[round(c[k] / c['steps'], 3) for k in durations + ['long_gap']],
            round(sum(c[k] for k in durations) / c['steps'], 3)]


if __name__ == '__main__':
    names = sys.argv[1:]
    with ProcessPoolExecutor(2) as pool:
        x, y = pool.map(windows, names)
    print('name match steps irregular running streams Mtokens transfers first second other gap_first gap_second gap_other gaps_gt5 total_ms')
    for label in ('raw', 'rows', 'tokens', 'transfers'):
        w = {k: min(x[k]['steps'], y[k]['steps']) for k in x.keys() & y.keys()
             if (k if isinstance(k, str) else k[0]) == label
             and min(x[k]['seconds'], y[k]['seconds']) >= 5}
        if w:
            for n, g in zip(names, (x, y)):
                weights = {'raw': g['raw']['steps']} if label == 'raw' else w
                print(n, label, *summary(g, weights), flush=True)
