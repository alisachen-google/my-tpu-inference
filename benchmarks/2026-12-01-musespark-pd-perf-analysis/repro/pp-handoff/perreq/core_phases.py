"""Aligned full-batch step durations in common streaming load bins.

Run from ubench-muse with a running cap, SP and PP names. The two decodes
must both have full TP0 observations in a second. Use median timestamps
across cores. A log interval includes host callback time. The nominal issue
gap is clipped to zero if a target is already queued. The quiet filter
requires at most 4 ms of skew at the target, stride and draft completions.
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
from statistics import fmean, median
import sys

from core_spread import one
from decoder_gaps import sec
from steady_window import samples


def profile(name, cap, results, filter_quiet, width, use_medians):
    data = defaultdict(list)
    tokens = defaultdict(float)
    streams = defaultdict(float)
    for opened, done, _, prompt, _, ttft, _ in samples(name):
        start = opened / 1e9 % 86400 + ttft
        end = done / 1e9 % 86400
        for s in range(math.floor(start), math.ceil(end)):
            duration = max(0, min(end, s+1) - max(start, s))
            tokens[s] += duration * prompt / 1e6
            streams[s] += duration
    for s in set(results[0][0]) & set(results[1][0]):
        if abs(streams[s] - 2 * cap) > 2:
            continue
        active = [transfers[s] for _, transfers in results]
        step_groups = [[v[1:] for v in parts[s] if not filter_quiet or v[0] <= 4]
                       for parts, _ in results]
        if min(map(len, step_groups)) < 15:
            continue
        measured = step_groups[0] + step_groups[1]
        avg = median if use_medians else fmean
        key = (int(tokens[s] / width), int(sum(active) / 12))
        data[key].append((tokens[s], streams[s], sum(active),
                          *(avg(v) for v in zip(*measured))))
    return data


def report(names, cap):
    bounds = [tuple(map(sec, Path('stall', n + '.collect.txt').read_text().split()[2:5:2]))
              for n in names]
    duration = 3600 if min(y - x for x, y in bounds) >= 3600 else 900
    a = max(x for x, _ in bounds) + 180
    b = min(x for x, _ in bounds) + duration
    assert len(names) == 2 and a < b
    with ProcessPoolExecutor(4) as pool:
        jobs = {n: [pool.submit(one, (n, d, cap, a, b), phases=True)
                    for d in ('decode', 'decode2')] for n in names}
        parts = {n: [j.result() for j in jobs[n]] for n in names}
    print("name quiet medians token_bin eligible_s matched_s bins Minput streams transfer total_ms "
          "gap target to_stride draft next")
    for quiet, medians in [(False, False), (True, False), (True, True)]:
        for width in (.5, .25):
            x, y = [profile(n, cap, parts[n], quiet, width, medians) for n in names]
            weights = {k: min(len(x[k]), len(y[k])) for k in x.keys() & y.keys()
                       if min(len(x[k]), len(y[k])) >= 3}
            for n, data in zip(names, (x, y)):
                cells = [tuple(fmean(v) for v in zip(*data[k])) for k in weights]
                print(n, int(quiet), int(medians), width, sum(map(len, data.values())),
                      sum(weights.values()), len(weights),
                      *(round(fmean(v, weights.values()), 4) for v in zip(*cells)), flush=True)


if __name__ == '__main__':
    report(sys.argv[2:], int(sys.argv[1]))
