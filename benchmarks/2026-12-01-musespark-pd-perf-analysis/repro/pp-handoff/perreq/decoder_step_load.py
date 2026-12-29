"""Estimate which TP8 decode is slower in synchronized seconds.

Usage from ubench-muse with a pair of decoder logs per fused bf16 run.
Both decoders must have at least two running rows, 15 fused draft ticks,
800 ms between the first and last of those ticks and a mean step below
30 ms. A half point is awarded for a tied predicted score. The load is
contemporaneous. This is a diagnostic of observed steps, not a forecast.
"""

from concurrent.futures import ProcessPoolExecutor
from statistics import fmean
import sys

from decoder_balance import series


def fit(rows):
    """Fit elapsed step difference to row and token differences with an intercept."""
    running, tokens, ms = zip(*rows)

    def product(a, b):
        x, y = fmean(a), fmean(b)
        return sum((u - x) * (v - y) for u, v in zip(a, b))

    xx, yy, xy = product(running, running), product(tokens, tokens), product(running, tokens)
    xz, yz = product(running, ms), product(tokens, ms)
    determinant = xx * yy - xy * xy
    row = (xz * yy - yz * xy) / determinant
    million = (yz * xx - xz * xy) / determinant
    return row, million


def active(sample):
    """Subtract estimated preallocation from full tokens. Usage is rounded."""
    return sample[1] * max(0, 1 - sample[3] / sample[2]) if sample[2] > 0 else 0.0


def agreement(rows, tokens_per_request=None):
    def score(x, y, z):
        delta = x if tokens_per_request is None else x * tokens_per_request / 1e6 + y
        return 0.5 if delta == 0 else float(delta * z > 0)

    return round(100 * fmean(score(*row) for row in rows), 2)


def report(name, a, b):
    seconds = sorted(a.keys() & b.keys())
    print(name, len(seconds), "ms/row, ms/M tokens, agreement % by signal")
    print("signal n first-half fit second-half fit rows 0 16K 64K 128K 256K 512K fitted")
    for tag, load in (("used", lambda r: r[1]), ("est_active", active)):
        obs = [
            (a[t][0] - b[t][0], (load(a[t]) - load(b[t])) / 1e6, a[t][-1] - b[t][-1])
            for t in seconds
            if min(a[t][0], b[t][0]) >= 2 and max(a[t][-1], b[t][-1]) < 30
        ]
        left, right = obs[: len(obs) // 2], obs[len(obs) // 2 :]
        row, million = fit(left)
        show = lambda pair: tuple(round(v, 4) for v in pair)
        weights = [None, 0, 16384, 65536, 131072, 262144, 524288, row / million * 1e6]
        print(tag, len(obs), show((row, million)), show(fit(right)),
              *[agreement(right, w) for w in weights], flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        work = {
            name: [pool.submit(series, name, d, True) for d in ("decode", "decode2")]
            for name in sys.argv[1:]
        }
        for name, futures in work.items():
            report(name, *(future.result() for future in futures))
