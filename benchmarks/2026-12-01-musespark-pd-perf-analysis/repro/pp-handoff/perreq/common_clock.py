"""Compare clients over their common wall-clock interval, excluding drain.

Run in the experiment directory with jobs22.txt, stall/ and perreq/.
Example: python3 common_clock.py f27-spep96-1 f27-pp96-1

Use only after checking recipe parity separately. This diagnostic cannot align
the arriving prompts or the age of the cache when the clients started apart.
"""

import datetime as dt
import json
from pathlib import Path
import re
from statistics import fmean, quantiles
import sys

from steady_window import samples


def summarize(rows, start, end, chips):
    opened = [r for r in rows if start <= r[0] < end]
    done = [r for r in rows if start <= r[1] < end]
    speeds = [r[6] for r in opened if r[6] > 0]
    seconds = (end - start) / 1e9
    return (
        len(done), round(len(done) / seconds, 4),
        round(sum(r[2] for r in done) / chips / seconds, 2),
        round(sum(r[2] - r[3] for r in done) / chips / seconds, 2),
        len(speeds), round(quantiles(speeds, n=10, method='inclusive')[0], 2),
        round(fmean(r[5] for r in opened), 3),
        round(fmean(r[3] - r[4] for r in opened)),
    )


def report(names):
    if len(set(names)) < 2 or len(names) != len(set(names)):
        raise ValueError('need distinct clients')
    ledger = [s.split() for s in Path('jobs22.txt').read_text().splitlines() if s.strip()]
    config = set()
    arms = {}
    for name in names:
        match = re.fullmatch(r'(?:f27|f28|f29)-(?:pp|spep)(36|40|56|64|68|72|76|80|96)-[0-9]+', name)
        if not match:
            raise ValueError(name)
        row, = [r for r in ledger if r[0] == name]
        config.add((row[2], row[4], match[1]))
        summary = json.loads(Path('stall', name + '.summary.json').read_text())
        rows = list(samples(name))
        if (len(rows) != summary['num_requests_successful']
                or summary['request_accounting']['records_error_dropped']
                or summary['request_metrics']['throughput']['duration_seconds'] < 3599):
            raise ValueError('incomplete client ' + name)
        arms[name] = rows
    if len(config) != 1:
        raise ValueError('different clusters, serving revisions or lane counts')
    cluster, revision, lanes = config.pop()
    # Use the serving chip count recorded for each full run.
    chip_counts = set()
    for name in names:
        path = Path('stall', name + '.digest.json')
        digest = json.loads(path.read_text())
        summary = json.loads(Path('stall', name + '.summary.json').read_text())
        rate = summary['request_metrics']['throughput']['total']['tokens_per_second']
        count = rate / digest['tpc']
        if abs(round(count) - count) > 0.001 or round(count) not in (8, 12, 16):
            raise ValueError(f'Check serving denominator for {name}')
        chip_counts.add(round(count))
    chips, = chip_counts
    starts = [min(r[0] for r in rows) for rows in arms.values()]
    start, end = max(starts), min(starts) + 3600 * 10**9
    if end <= start:
        raise ValueError('no overlapping measured time')
    clock = lambda t: dt.datetime.fromtimestamp(t / 1e9, dt.timezone.utc).strftime('%T')
    print(cluster, revision, lanes, 'clients', clock(start), clock(end), 'UTC',
          round((end - start) / 1e9, 2), 'seconds')
    print('name completed rps total_tok_s_chip out_tok_s_chip rates p90_tok_s ttft_s uncached_input')
    for name, rows in arms.items():
        print(name, *summarize(rows, start, end, chips))


if __name__ == '__main__':
    report(sys.argv[1:])
