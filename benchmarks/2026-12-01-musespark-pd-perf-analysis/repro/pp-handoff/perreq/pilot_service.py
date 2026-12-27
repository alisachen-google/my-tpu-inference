"""Compare busy decode intervals in simultaneous 1P:2D AgentX pilots.

Require the same actual concurrency and site. After 180 s of every profile
retain only shared seconds before the earliest 900 s endpoint. Require TP0
logs and at least 15 decode steps on each decoder in every arm. Exclude
sparse and broken logs, then compare steps on the same mix of serving load,
active input tokens, transfers and imbalance. Conditioning on sustained
decoding removes some stalls. This diagnostic is not an end-to-end score.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys

from decode_context import intervals
from decode_pair_context import combine
from decoder_gaps import sec
from matched_edges import report


def busy(x, y, a, b):
    keep = set()
    for t in range(a, b):
        if t not in x or t not in y:
            continue
        c = y[t]
        dur = sum(c[k] + c['gap_' + k] for k in ('first', 'second', 'other'))
        if c['steps'] >= 15 and not c['outliers'] and 900 <= dur <= 1100:
            keep.add(t)
    return keep


def main(names):
    assert len(names) == len(set(names)) >= 2
    sites = set()
    start, end = 0, 86400
    jobs = [l.split() for l in Path('jobs22.txt').read_text().splitlines() if l.strip()]
    for n in names:
        job, = [j for j in jobs if j[0] == n]
        s = json.loads(Path('stall', n+'.summary.json').read_text())
        assert not s['request_accounting']['records_error_dropped']
        assert 899 <= s['request_metrics']['throughput']['duration_seconds'] < 1200
        sites.add((job[2], int(s['conc'])))
        a, b = map(sec, Path('stall', n + '.collect.txt').read_text().split()[2:5:2])
        start, end = max(start, a+180), min(end, b, a+900)
    assert start < end and len(sites) == 1
    print('site, clients', sites.pop(), 'window', start, end, 'duration', end-start)
    with ProcessPoolExecutor(4) as pool:
        work = {n: [pool.submit(intervals, n, role, start-5, end+5)
                    for role in ('decode', 'decode2')] for n in names}
        dec = {n: [q.result() for q in jobs] for n, jobs in work.items()}
    keep = set.intersection(*(busy(x, y, start, end) for roles in dec.values() for x, y in roles))
    print('concurrent busy seconds', len(keep))
    for roles in dec.values():
        for x, _ in roles:
            for t in x.keys()-keep:
                del x[t]
    rows = [combine(n, dec[n], start, end) for n in names]
    weights = {k: min(r[k]['steps'] for r in rows)
               for k in set.intersection(*(set(r) for r in rows))
               if isinstance(k, tuple) and k[0] == 'balance' and min(r[k]['seconds'] for r in rows) >= 5}
    if not weights:
        print('No common strata with sufficient coverage')
        return
    print('name steps irregular running streams Mtokens transfers first second other '
          'gap_first gap_second gap_other gaps_gt5 total_ms')
    print('name next gap_ms/step long_ms/step count/step long_count/step mean_ms mean_long_ms')
    for n, r in zip(names, rows):
        report(n, r, weights)


if __name__ == '__main__':
    main(sys.argv[1:])
