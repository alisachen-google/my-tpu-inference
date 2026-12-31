import numpy as np
import pytest
from pp_shape_cost import blocks, pairs


def series(worker=1, n=3, t=0.0, prompt=300000, length=8):
    x = np.zeros((length, 10))
    x[:, 0] = worker
    x[:, 1] = t + np.arange(length) * 0.01
    x[:, 2:7] = n, prompt, 11, 10, 1
    return x


def test_split():
    rows = np.vstack(
        [
            series(),
            series(t=0.2),
            series(worker=2, t=0.28),
            series(worker=2, t=0.36, prompt=300001),
            series(n=4, t=0.44, worker=2, prompt=300001),
        ]
    )
    m = blocks(rows)
    assert m.shape == (5, 9)
    assert np.all(m[:, -1] == 8)
    assert np.allclose(m[:, 1], [0.035, 0.235, 0.315, 0.395, 0.475])
    assert blocks(np.vstack((series(), series()))).shape == (2, 9)
    assert blocks(series(n=2)).shape == (0, 9)
    assert blocks(series(length=7)).shape == (0, 9)


def test_calipers():
    a = series()

    def count(**kw):
        return len(pairs(blocks(np.vstack([a, series(n=4, **kw)])), 10, 1024))

    assert count(t=10, prompt=301024) == 1
    assert count(t=10.01) == 0
    assert count(t=10, prompt=301025) == 0
    assert count(t=1, worker=2) == 0


def test_nearest_no_reuse():
    b = blocks(
        np.vstack(
            [series(), series(t=1, prompt=300001), series(n=4, t=2, prompt=300001)]
        )
    )
    m = pairs(b, 120, 32768)
    assert m.shape == (1, 2, 9)
    assert m[0, 0, 3] == m[0, 1, 3] == 300001
    assert pairs(b[:1], 1, 1).shape == (0, 2, 9)


def test_handles_invalid_and_empty():
    x = series()
    x[2, 2] = np.nan
    with pytest.raises(ValueError):
        blocks(x)
    with pytest.raises(ValueError):
        blocks(x[:, :9])
    assert pairs(blocks(x[:0]), 1, 1).shape == (0, 2, 9)
    for v in [-1, 0, np.nan, np.inf]:
        with pytest.raises(ValueError):
            pairs(blocks(x[:0]), v, 10)
