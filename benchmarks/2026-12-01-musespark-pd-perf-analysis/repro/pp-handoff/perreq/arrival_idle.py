"""Locate first-core dispatch gaps relative to client arrivals in a single decoder.

Run from ubench-muse on 1P:1D hour runs. Post and pre windows compare the same
arrivals. For totals, merge overlapping windows to avoid counting gaps twice.
Client and server times are wall clocks. This cannot isolate any specific hook.
"""
import numpy as np
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
import gzip
import sys

from decoder_gaps import EXE, sec
from steady_window import samples


def load(name):
    path = Path('stall')
    assert not (path / (name + '.decode2.gz')).exists()
    a, b = map(sec, (path / (name + '.collect.txt')).read_text().split()[2:5:2])
    assert b - a >= 3599
    left, right = a + 300, a + 3500
    gaps, steps = [], Counter()
    prev = None
    with gzip.open(path / (name + '.decode.gz')) as src:
        for line in src:
            if b'0x0x0_TC0)Executables' not in line or not (m := EXE.match(line)):
                continue
            s = sec(m[1])
            if not left <= s < right:
                continue
            t = s + int(m[2]) / 1e6
            if m[3] == b'Start':
                if int(m[5]) == 1 and prev is not None and .002 <= t-prev < .30:
                    gaps.append((prev, t))
                prev = None
            else:
                prev = t if int(m[5]) == 0 else None
                if m[4] and m[4].startswith(b'dflash2_'):
                    steps[s] += 1

    # Exclude seconds with little decode work from both sides.
    def busy(t):
        return steps[int(t)] >= 15

    gaps = sorted((u, v) for u, v in gaps if busy(u) and busy(v))
    assert all(x[1] <= y[0] for x, y in zip(gaps, gaps[1:]))
    times = [u for u, _ in gaps]

    def idle(x, y):
        total = 0.0
        i = max(0, bisect_right(times, x) - 1)
        while i < len(gaps) and times[i] < y:
            u, v = gaps[i]
            total += max(0, min(y, v)-max(x, u))
            i += 1
        return total

    arrivals = sorted((r[0]/1e9 % 86400, r[3]) for r in samples(name))
    arrivals = [(t, n) for t, n in arrivals if busy(t-.2) and busy(t) and busy(t+.2)]

    def merged(off, width):
        prev = 0
        total = span = 0.
        for t, _ in arrivals:
            x, y = max(prev, t+off), t+off+width
            if x < y:
                total += idle(x, y)
                span += y - x
                prev = y
        return round(total, 3), round(span, 1)

    out = [f'{name} arrivals {len(arrivals)} busy seconds {sum(k>=15 for k in steps.values())} '
           f'gap seconds {sum(v-u for u,v in gaps):.3f} merged pre/post (idle, span) '
           f'{merged(-.2,.2)} {merged(0,.2)}']
    for lo, hi in ((0, 100000), (100000, 200000), (200000, 10**9), (0, 10**9)):
        rows = [t for t, n in arrivals if lo <= n < hi]
        if not rows:
            continue
        values = [round(mean(idle(t+i*.05, t+(i+1)*.05) for t in rows)*1000, 3)
                  for i in range(-4, 4)]
        out.append(f'{lo}..{hi} n={len(rows)} ms/50ms {values} '
                   f'post-pre ms {sum(values[4:])-sum(values[:4]):.3f}')
    # Fit a lag profile for each input length. The negative lags check
    # whether the same association is already visible before a request.
    # Separate intercepts for 10 s blocks absorb slow changes in demand.
    n = (right - left) * 20
    y = np.zeros(n)
    arrivals_by_length = np.zeros((n, 3))
    for u, v in gaps:
        for j in range(int((u-left)*20), min(n, int((v-left)*20)+1)):
            y[j] += 1000*(min(left+(j+1)/20, v)-max(left+j/20, u))
    for t, prompt in arrivals:
        arrivals_by_length[int((t-left)*20), min(int(prompt//100000), 2)] += 1
    offsets = range(-10, 30)
    x = np.column_stack([np.roll(arrivals_by_length, j, axis=0) for j in offsets])
    mask = np.repeat([busy(t) for t in range(left, right)], 20)
    mask[:40] = mask[-40:] = False
    matrix = np.column_stack((x,y)).reshape(-1, 200, x.shape[1]+1)
    ok = mask.reshape(-1, 200, 1)
    matrix -= (matrix*ok).sum(axis=1,keepdims=True)/np.maximum(1, ok.sum(axis=1,keepdims=True))
    matrix = matrix.reshape(n,-1)[mask]
    x, y = matrix[:, :-1], matrix[:, -1]
    beta = np.linalg.lstsq(x, y, rcond=None)[0].reshape(-1,3)
    # Errors clustered in 10 s blocks. Each length reports the full
    # 0:1 second association, regardless of the strongest individual bin.
    residual = y-x@beta.ravel()
    score = np.zeros((n, x.shape[1]))
    score[mask] = residual[:, None]*x
    scores = score.reshape(-1, 200, x.shape[1]).sum(axis=1)
    influence = np.linalg.solve(x.T@x,scores.T).T.reshape(-1, len(offsets), 3)
    for k in range(3):
        coefs = beta[:,k].reshape(-1, 5).sum(axis=1)
        total = beta[10:30,k].sum()
        error = np.linalg.norm(influence[:,10:30,k].sum(axis=1))
        peak = list(offsets)[np.argmax(beta[:, k])]*50
        out.append(f'group {k} quarter-second sums from -0.5 to 1.5 s {coefs.round(2).tolist()} '
                   f'0-1 s ms {total:.2f} SE {error:.2f} peak {peak} ms')
    return '\n'.join(out)


if __name__ == '__main__':
    with ProcessPoolExecutor(4) as pool:
        for result in pool.map(load, sys.argv[1:]):
            print(result, flush=True)
