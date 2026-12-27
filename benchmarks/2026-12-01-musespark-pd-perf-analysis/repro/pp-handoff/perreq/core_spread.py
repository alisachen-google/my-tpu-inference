"""Find late stride completions without choosing a slow core in advance.

Compare the modal full-batch steps on the same clock, aligning consecutive
dflash2 boundaries on eight cores. Bin by measured stride completion spread.
For scale only, subtract the median duration of same-second low-spread steps.
A log completion can include callback latency. The difference is descriptive.
Usage: python core_spread.py CAP SP_NAME PP_NAME
"""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median, mean
import sys

from rank_critical import CHRONO, read_cores, sec


def one(args, *, phases=False):
    name, role, cap, a, b = args
    traffic = defaultdict(list) if phases else None
    steps, batches, raw = read_cores(args, traffic)
    cores = sorted(steps)
    times = {d: [v[0] for v in steps[d]] for d in cores}

    def match(d, t):
        j = bisect_left(times[d], t - .003)
        if bisect_right(times[d], t + .003) == j + 1:
            return steps[d][j]

    full = {s for s in range(a, b)
            if batches[s] and min(batches[s]) == max(batches[s]) == cap
            and all(raw[d, s] >= 15 for d in cores)}
    if not full:
        return ({}, {}) if phases else []
    modes = {d: Counter(r[2] for r in steps[d] if int(r[0]) in full).most_common(1)[0][0]
             for d in cores}
    parts = defaultdict(list)
    rows = []
    anchor = cores[0]
    base = defaultdict(list)
    possible = 0

    def spread(values):
        return (max(values) - min(values)) * 1000

    for t, start, sig, _ in steps[anchor]:
        s = int(t)
        if s not in full or sig != modes[anchor]:
            continue
        possible += 1
        row = [match(d, t) for d in cores]
        if None in row or max(spread([r[k] for r in row]) for k in (0, 1)) > 3:
            continue
        if not all(r[2] == modes[d] and len(r[3]) == len(CHRONO)
                   and all(op[0].startswith(prefix) and op[1] is not None and op[1] <= op[2]
                           for op, prefix in zip(r[3], CHRONO))
                   for d, r in zip(cores, row)):
            continue
        duration = median([(r[0] - r[1]) * 1000 for r in row])
        ops = [r[3] for r in row]
        if phases:
            start = median(r[1] for r in row)
            end = median(r[0] for r in row)
            issue = max(start, median(o[0][1] for o in ops))
            target, stride, draft = (median(o[k][2] for o in ops) for k in (0, 4, 5))
            edges = (start, issue, target, stride, draft, end)
            if all(x <= y for x, y in zip(edges, edges[1:])):
                skew = max(spread([o[k][2] for o in ops]) for k in (0, 4, 5))
                parts[s].append((skew, (end-start)*1000,
                                 *[(y-x)*1000 for x, y in zip(edges, edges[1:])]))
            continue
        issues = [o[4][1] for o in ops]
        ends = [o[4][2] for o in ops]
        drafts = [o[5][2] for o in ops]
        target = [o[0][2] for o in ops]
        pair = sorted(zip(ends, cores))[-2:]
        together = (pair[1][0] - pair[0][0] < .001
                    and pair[0][1].split(b'_')[0] == pair[1][1].split(b'_')[0])
        slow = spread(ends) > 4
        if not slow:
            base[s].append(duration)
        rows.append((s, slow, duration, spread(issues), spread(target), spread(ends),
                     spread(drafts), int(together), int(spread(target) > 4)))
    if phases:
        return dict(parts), {s: mean(v) for s, v in traffic.items() if s in parts}
    med = {s: median(v) for s, v in base.items() if len(v) >= 10}
    out = []
    for slow in (False, True):
        data = [r for r in rows if r[1] == slow]
        if not data:
            continue
        extra = [r[2] - med[r[0]] for r in data if r[0] in med]
        out.append([name, role, int(slow), len(data), len(rows), possible,
                    *[round(median(x), 3) for x in list(zip(*data))[2:7]],
                    *[sum(x) for x in list(zip(*data))[7:]], len(extra),
                    round(mean(extra), 3) if extra else None, round(sum(extra), 2)])
    return out


if __name__ == '__main__':
    cap = int(sys.argv[1])
    names = sys.argv[2:]
    bounds = [tuple(map(sec, Path('stall', n + '.collect.txt').read_text().split()[2:5:2]))
              for n in names]
    seconds = 3600 if min(y - x for x, y in bounds) >= 3600 else 900
    a = max(x for x, _ in bounds) + 180
    b = min(x for x, _ in bounds) + seconds
    assert b > a
    print("job role slow n kept possible duration_ms stride_issue target_end stride_end draft_end "
          "same_chip target_gt4 with_ref mean_extra_ms sum_extra_ms")
    with ProcessPoolExecutor(4) as pool:
        for lines in pool.map(one, [(n, d, cap, a, b) for n in names for d in ('decode', 'decode2')]):
            for line in lines:
                print(*line, flush=True)
