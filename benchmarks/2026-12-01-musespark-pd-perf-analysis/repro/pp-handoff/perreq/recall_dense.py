"""Diagnose PP result overlap during cold 8K prefill, using complete recall logs.

Usage: python3 perreq/recall_dense.py NAME ...
Use stall/NAME.window.gz from the CRI cleanup. Require nine consecutive
8,192-token launches, correct split alignment and consecutive stage ordinals.
The latency charge is the time a launch trails both input and device availability.
Measure the oldest pending return relative to the end of the previous PP0
forward. Its overlap with the next PP0 forward is an opportunity metric only.
"""
import contextlib
import gzip
import io
from pathlib import Path
import runpy
import statistics
import sys


def analyze(name):
    path = Path('stall', name + '.window.gz')
    with gzip.open(path, 'rt', errors='ignore') as log:
        start = next(l[12:20] for l in log if 'Prefill batch' in l and ' PP0 ' in l[:45])
    # Batch lines can lag PJRT start across a second boundary.
    from datetime import datetime, timedelta
    start = (datetime.strptime(start,"%H:%M:%S")-timedelta(seconds=3)).strftime("%H:%M:%S")
    runner = str(Path(__file__).with_name('stagewait.py'))
    with contextlib.redirect_stdout(io.StringIO()):
        sys.argv = [runner, str(path), start, '23:59:59']
        g = runpy.run_path(runner)
    R, BL, al, ids, prev, stages = [g[k] for k in ('R', 'BL', 'al', 'idx', 'prev', 'ORDER')]
    f, last = stages[0], stages[-1]
    if len(BL) != len(R):
        raise ValueError(f'{name}: {len(BL)} batches vs {len(R)} forwards')
    sizes = {al[f][k][2] for k, (_, tok, q) in zip(R, BL) if tok == 8192}
    if len(sizes) != 1:
        raise ValueError(f'{name}: inconsistent split alignment {sizes}')
    groups = {'all': [], 'dense': [], 'dense_pending': []}
    for i, k in enumerate(R):
        if i < 10 or R[i-10] != k-10 or any(ids[d][k] - ids[d][k-10] != 10 for d in stages):
            continue
        launch, end, _ = al[f][k]
        ready = prev[f][k]
        run = max(launch, ready)
        tail = al[last][k-8][1]
        if al[last][k-9][1] > run + 0.0001:
            raise ValueError(f'{name}: depth exceeds nine at {k}')
        late = [max(0, al[d][k][0] - max(prev[d][k], al[stages[j-1]][k][1]))
                for j, d in enumerate(stages) if j]
        row = [run - ready, max(0, min(tail, run) - ready), max(0, min(end, tail) - run),
               al[last][k][1] - launch, *late]
        groups['all'].append(row)
        if all(tok == 8192 for _, tok, _ in BL[i-8:i+1]) and launch - al[f][k-1][0] < 1:
            groups['dense'].append(row)
            if tail > ready:
                groups['dense_pending'].append(row)
    print(name, 'aligned',len(R), '8k_split', next(iter(sizes)))
    print('group n over_10ms PP0_idle_ms idle_during_return_ms overlap_ms transit_ms late_ms_PP1_to_PP7')
    for key, rows in groups.items():
        if rows:
            print(key, len(rows), sum(r[2]>.010 for r in rows),
                  *(round(1000*statistics.fmean(col),1) for col in zip(*rows)))


if __name__ == '__main__':
    for name in sys.argv[1:]:
        analyze(name)
