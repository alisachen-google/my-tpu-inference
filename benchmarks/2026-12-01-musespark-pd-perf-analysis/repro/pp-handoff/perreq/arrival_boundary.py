"""Client request times and TPU queue gaps classed by the next program, 1P:1D.

Seconds must contain >=15 decode steps. Fit all three event clocks together
within 10 s blocks, on 50 ms bins. Since first token and completion depend
on the server too, treat associations as descriptive. The generation length,
batch mix and prior turns can also affect both sets of timestamps.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import gzip

import numpy as np

from decoder_gaps import EXE, sec
from steady_window import samples


def report(name):
    folder = Path('stall')
    assert not (folder / (name + '.decode2.gz')).exists()
    a, b = map(sec, (folder / (name + '.collect.txt')).read_text().split()[2:5:2])
    assert b - a >= 3599
    a, b = a+300, a+3500
    n = (b-a)*20
    gaps = np.zeros((n, 3))
    steps = Counter()
    prev = pending = None
    with gzip.open(folder / (name + '.decode.gz')) as src:
        for line in src:
            if b'0x0x0_TC0)Executables' not in line or not (m := EXE.match(line)):
                continue
            s = sec(m[1])
            if not a <= s < b:
                continue
            t = s + int(m[2])/1e6
            if m[3] == b'Start':
                if int(m[5]) == 1 and prev is not None and .002 <= t-prev < .30:
                    pending = (prev, t)
                prev = None
            else:
                p = m[4] or b''
                if p.startswith(b'dflash2_'):
                    steps[s] += 1
                if pending is not None:
                    k = 0 if p.startswith(b'tt_jit_index_copy') else 1 if p.startswith(b'spec_ops_L267') else 2
                    u, v = pending
                    for i in range(int((u-a)*20), min(n, int((v-a)*20)+1)):
                        gaps[i,k] += 1000*(min(a+(i+1)/20,v) - max(a+i/20,u))
                    pending = None
                prev = t if int(m[5]) == 0 else None

    events = np.zeros((n, 5))
    for start, end, _, isl, _, ttft, _ in samples(name):
        t = start/1e9 % 86400
        for when, col in ((t, min(2, int(isl//100000))), (t+ttft, 3), (end/1e9 % 86400, 4)):
            if a <= when < b:
                events[int((when-a)*20), col] += 1
    offsets = range(-10, 20)
    features = np.column_stack([np.roll(events, k, axis=0) for k in offsets])
    mask = np.repeat([steps[s] >= 15 for s in range(a, b)], 20)
    mask[:40] = mask[-40:] = False
    matrix = np.column_stack((features, gaps)).reshape(-1, 200, features.shape[1]+3)
    ok = mask.reshape(-1, 200, 1)
    matrix -= (matrix*ok).sum(axis=1,keepdims=True) / np.maximum(1, ok.sum(axis=1,keepdims=True))
    matrix = matrix.reshape(n, -1)[mask]
    x, y = matrix[:, :-3], matrix[:, -3:]
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    assert rank == x.shape[1]
    result = beta.reshape(len(offsets), 5, 3)
    lines = [f'{name} event counts {events[mask].sum(axis=0).astype(int).tolist()} gap s {(gaps[mask].sum(axis=0)/1000).round(2).tolist()}']
    for k, label in enumerate(['start<100k', 'start100k-200k', 'start>=200k', 'first_token', 'finish']):
        v = result[:, k, :].reshape(3, 10, 3).sum(axis=1)
        lines.append(f'{label} {v.round(2).tolist()}')
    return '\n'.join(lines)


if __name__ == '__main__':
    print('[-500,0), [0,500), [500,1000) ms around client event. Each row in ms [index_copy, spec267, other]')
    with ProcessPoolExecutor(3) as pool:
        for row in pool.map(report, sys.argv[1:]):
            print(row, flush=True)
