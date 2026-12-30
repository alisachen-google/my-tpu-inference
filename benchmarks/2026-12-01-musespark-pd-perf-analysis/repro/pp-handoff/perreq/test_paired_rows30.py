"""CPU regressions for interval construction and pairing."""

import numpy as np
from paired_rows30 import intervals, pairs


def run():
    def interval(w, t, count, tokens, n=5, latency=10):
        return [
            [w, t + j * latency / 1e3, count, tokens, latency, 8, 1, 1]
            for j in range(n)
        ]

    raw = np.asarray(
        interval(0, 0, 6, 142)
        + interval(0, 1, 6, 142, n=4)
        + interval(0, 2, 6, 119)
        + interval(0, 3, 8, 120)
        + interval(0, 4, 8, 151)
        + interval(0, 5, 8, 200)
        + interval(0, 30, 6, 121)
        + interval(1, 4, 6, 120)
    )
    a = intervals(raw)
    assert len(a) == 7
    assert np.isclose(a[0, 1], 0.02)
    assert set(pairs(a, 6, 8, 100, 10)) == {(1, 2), (0, 3)}
    assert list(pairs(a, 6, 8, 10, 10)) == []
    a[:, 4:] += np.arange(len(a))[:, None]
    assert set(pairs(a, 6, 8, 100, 10)) == {(1, 2), (0, 3)}
    assert len(intervals(raw, 6)) == 0


if __name__ == "__main__":
    run()
