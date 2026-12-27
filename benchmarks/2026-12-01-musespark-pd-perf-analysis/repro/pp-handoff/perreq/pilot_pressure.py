"""TP0 admission pressure across decoders during a 900 s AgentX pilot.

Run after checking the matched profiles and sources. Count each observed
second per decoder once. A backlog coinciding with a full metadata pool
can also be blocked on rows, Full KV, SWA or other admission constraints.
Identify the original and expanded budgets separately, even for controls.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from metadata_cap import role_data, sec


def stats(samples, start, end, cap):
    totals = Counter()
    for rows in samples:
        for t, readings in rows.items():
            if not start <= t < end:
                continue
            weight = 1 / len(readings)
            for running, full, waiting, pending, ready in readings:
                totals['seconds'] += weight
                totals['in_batch'] += running * weight
                totals['in_transfer'] += pending * weight
                totals['peak'] = max(totals['peak'], pending)
                totals['beyond_old'] += (pending > 2 * cap) * weight
                totals['queue_req_s'] += waiting * weight
                if waiting:
                    totals['queue_s'] += weight
                    totals['old_wall'] += (pending == 2 * cap) * weight
                    totals['new_wall'] += (pending == 3 * cap) * weight
                    totals['row_wall'] += (running + ready + pending >= 3 * cap) * weight
                    totals['high_full'] += (full >= 0.9) * weight
    assert totals['seconds'] > 0
    return [round(totals[c] / totals['seconds'], 3) for c in ('in_batch', 'in_transfer')] + [
        round(totals[c], 2) for c in ('seconds', 'peak', 'beyond_old', 'queue_req_s', 'queue_s',
                                      'old_wall', 'new_wall', 'row_wall', 'high_full')]


def run(cap, names):
    windows = {}
    for name in names:
        a, b = map(sec, Path('stall', name + '.collect.txt').read_text().split()[2:5:2])
        assert 899 <= b - a < 1200
        windows[name] = a, min(b, a+900)
    left = max(a for a, b in windows.values())
    right = min(b for a, b in windows.values())
    assert left < right
    print('name window span_s mean_running mean_transfer observed_s peak_transfer '
          'above_old_s queued_req_s queued_s queued_at_old_s queued_at_new_s queued_rows_full_s queued_kv90_s')
    with ThreadPoolExecutor(4) as pool:
        files = {n: [pool.submit(role_data, Path('stall', n+'.'+r+'.gz'))
                     for r in ('decode', 'decode2')] for n in names}
        for n in names:
            samples = [job.result() for job in files[n]]
            for mode, (a, b) in [('profile', windows[n]), ('common', (left, right))]:
                print(n, mode, b-a, *stats(samples, a, b, cap), flush=True)


if __name__ == '__main__':
    run(int(sys.argv[1]), sys.argv[2:])
