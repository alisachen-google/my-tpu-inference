"""Streaming exposure to slow decoder steps on a shared clock.

Use a verified SP/PP pair, 1P:2D. We don't know which decoder served each
turn. Require both to be continuously stepping and show the range across
them. A step is a first-core dflash2 completion interval, which can include
host pauses. The time above 20 ms within a step is only a scale estimate.
Keep the first and last second of each interval inside the common clock.
"""
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import math
from pathlib import Path
from statistics import mean
import sys

from decoder_gaps import EXE, sec
from steady_window import samples
from streamcheck import percentile


def progress(n, role, a, b):
    ends = []
    with gzip.open('stall/' + n + '.' + role + '.gz') as f:
        for line in f:
            if b'0x0x0_TC0)ExecutablesComplete(dflash2_' not in line:
                continue
            m = EXE.match(line)
            if not m:
                continue
            t = sec(m[1]) + int(m[2]) / 1e6
            if a-1 <= t <= b+1:
                ends.append(t)
    assert ends and all(t <= u for t,u in zip(ends,ends[1:]))
    counts = Counter(int(t) for t in ends)
    return ends, counts


def read(name, pair, a, b):
    data = []
    eligible = 0
    for start, stop, total, prompt, _, ttft, rate in samples(name):
        s, t = start / 1e9 % 86400 + ttft, stop / 1e9 % 86400
        if not (a <= s < t < b and rate > 0 and total - prompt >= 1024 and t-s >= 2):
            continue
        eligible += 1
        if not all(count[q] >= 15 for _, count in pair for q in range(int(s),math.ceil(t))):
            continue
        roles = []
        for ends, _ in pair:
            i, j = bisect_right(ends, s), bisect_right(ends, t)
            if not i or j >= len(ends):
                break
            # Only excess part of each interval that falls inside [s, t].
            ms = 1000 * sum(max(0, min(t, y) - max(s, x+.020))
                            for x, y in zip(ends[i-1:j], ends[i:j+1]))
            roles.append(((j-i)/(t-s), ms/(t-s)))
        if len(roles) == 2:
            steps, extra = zip(*roles)
            data.append((rate, min(steps), max(steps), min(extra), max(extra),
                         rate/3.06, prompt, total-prompt))
    print(name, 'kept', len(data), 'of', eligible)
    cut = percentile([v[0] for v in data], 10)
    for label, part in [('overall', data), ('tail', [x for x in data if x[0] <= cut])]:
        print(name, label, len(part), cut, *(round(mean(col), 2) for col in zip(*part)))


if __name__ == '__main__':
    names = sys.argv[1:]
    assert len(names)==2
    bounds = [tuple(map(sec, Path('stall', n + '.collect.txt').read_text().split()[2:5:2]))
              for n in names]
    duration = 3600 if min(y - x for x, y in bounds) >= 3600 else 900
    a = max(x for x, _ in bounds) + 180
    b = min(x for x, _ in bounds) + duration
    assert b > a
    with ProcessPoolExecutor(4) as pool:
        jobs = {n:[pool.submit(progress, n, role, a, b) for role in ('decode','decode2')]
                for n in names}
        print("job subset n p90 avg_rate slower_steps_s faster_steps_s lower_excess_ms_s "
              "higher_excess_ms_s rate_over_3.06 ISL OSL")
        for n in names:
            read(n, [r.result() for r in jobs[n]], a, b)
