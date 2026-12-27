"""Compare explicit revision groups during simultaneous AgentX profiles.

Call after verifying paired manifests. Examples from ubench-muse
  python3 revision_clock.py 900 4bdc541b18=m27-pp80-1,m27-spep80-1 6abae1cb8d=m27-pp80-2,m27-spep80-2
  python3 revision_clock.py 3600 4bdc541b18=f27-pp40-6 e8e5baca74=f27-pp40-5,f27-spep40-5
Common time excludes the drain. A later client has a younger cache.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from common_clock import summarize
from steady_window import samples


def report(duration, groups):
    if duration not in (900, 3600):
        raise ValueError('unsupported replay duration')
    ledger = [s.split() for s in Path('jobs22.txt').read_text().splitlines() if s.strip()]
    arms = {}
    sites = set()
    for group in groups:
        revision, members = group.split('=')
        for name in members.split(','):
            m = re.fullmatch(r'[fmxyz]27-(?:pp|spep)(40|80|96)-[0-9]+', name)
            if not m or name in arms:
                raise ValueError(name)
            row, = [r for r in ledger if r[0] == name]
            if revision != row[4]:
                raise ValueError('revision mismatch ' + name)
            data = json.loads(Path('stall', name + '.summary.json').read_text())
            lanes = str(int(data['conc']))
            if lanes not in ('40', '80', '96'):
                raise ValueError('unsupported measured concurrency ' + lanes)
            if lanes != m[1]:
                print(f'{name} name says {m[1]}, export says {lanes}', file=sys.stderr)
            sites.add((row[2], lanes))
            rows = list(samples(name))
            seconds = data['request_metrics']['throughput']['duration_seconds']
            if (not rows or len(rows) != data['num_requests_successful']
                    or data['request_accounting']['records_error_dropped']
                    or not duration - 1 <= seconds < duration + 300):
                raise ValueError('unexpected profile ' + name)
            arms[name] = rows
    if len(arms) < 2 or len(sites) != 1:
        raise ValueError('need concurrent clients on one cluster at one load')
    cluster, lanes = sites.pop()
    chips = 8 if lanes == '40' else 12
    starts = [min(r[0] for r in rows) for rows in arms.values()]
    start, end = max(starts), min(starts) + duration * 10**9
    if end <= start:
        raise ValueError('no overlap')
    def clock(t):
        return datetime.fromtimestamp(t / 1e9, timezone.utc).strftime('%T')
    print(cluster, lanes, 'clients', clock(start), clock(end), 'UTC',
          round((end - start) / 1e9, 2), 'seconds')
    print('name completed rps total_tok_s_chip out_tok_s_chip rates p90_tok_s ttft_s uncached_input')
    for name, rows in arms.items():
        print(name, *summarize(rows, start, end, chips))


if __name__ == '__main__':
    report(int(sys.argv[1]), sys.argv[2:])
