"""How sensitive is paired interactivity to the specific traces in one replay?

Use matched output lengths with positive rates. Resample source traces in
pairs with replacement, keeping all matched turns of each trace together.
The intervals are conditional on these runs. They cannot capture between-run
variation or interference between concurrent conversations on the server.
Run after site, duration and simultaneous profile checks. Aggregate output only.
"""
from collections import defaultdict
import sys

import numpy as np

from streamcheck import load


def estimate(m):
    rates = np.percentile(m[:, :, 0], 10, axis=0)
    times = np.mean(m[:, :, 1:], axis=0) / 1000
    return np.array([rates[0], rates[1], 100*(rates[1]/rates[0]-1),
                     times[1,0]-times[0,0], times[1,1]-times[0,1]])


def report(a, b, arms):
    left, right = arms[a], arms[b]
    keys = sorted(left.keys() & right.keys(), key=repr)
    same = [k for k in keys if left[k].length == right[k].length]
    valid = [k for k in same if min(left[k].rate, right[k].rate) > 0]
    for kind, sample in [('rate', valid), ('long', [k for k in valid if left[k].length >= 1024])]:
        grouped = defaultdict(list)
        for k in sample:
            grouped[k[2]].append([[v[k].rate, v[k].first_ms, v[k].latency_ms] for v in (left, right)])
        assert len(grouped) > 1
        traces = [np.asarray(block, dtype=float) for block in grouped.values()]
        rng = np.random.default_rng(3172)
        n = len(traces)
        point = estimate(np.concatenate(traces))
        draws = np.array([estimate(np.concatenate([traces[j] for j in rng.integers(n, size=n)]))
                          for _ in range(2000)])
        lo, hi = np.percentile(draws, (2.5, 97.5), axis=0)
        print(a, b, kind, len(same), len(sample), n, *point.round(3),
              'low', *lo[2:].round(3), 'high', *hi[2:].round(3), flush=True)


if __name__ == '__main__':
    names = sys.argv[1:]
    assert len(set(names)) == len(names) >= 2
    arms = {n: load(n) for n in names}
    print('base candidate subset equal_length valid traces p90_base p90_candidate '
          'change_pct delta_ttft_s delta_latency_s low/high for last three')
    for i, a in enumerate(names):
        for b in names[i+1:]:
            report(a, b, arms)
