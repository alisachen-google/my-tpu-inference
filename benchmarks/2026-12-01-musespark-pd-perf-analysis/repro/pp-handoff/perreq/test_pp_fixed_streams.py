import numpy as np

from matched_runs30 import match as reference
from pp_fixed_streams import aggregate, match


def test_equal_votes_and_disjoint_intervals():
    x = np.array([[0.0, 1.0 + i * 0.01, 4, 3000, 10, 4, 1, 5, 1, 4] for i in range(15)])
    x[0, 6:8] = [6, 0]
    x[5:, 9] = 9
    x[12:, 1] += 0.02
    r = aggregate(x, 5, 4)
    assert r.shape == (2, 13)
    assert list(r[:, 12]) == [5, 7]
    np.testing.assert_allclose(r[0, 4:12], [10, 4, 2, 4, 10, 1, 20, 0.4])
    np.testing.assert_allclose(r[1, 4:12], [10, 4, 1, 5, 10, 1, 0, 0])


def test_prompt_and_time_matching_against_reference():
    rng = np.random.default_rng(24)
    sets = []
    vectors = []
    for n in [40, 35]:
        values = np.sort(rng.integers(100, 180, size=(n, 4)), axis=1)
        vectors.append(dict(enumerate(values.tolist())))
        sets.append(
            np.c_[
                rng.integers(0, 2, n),
                rng.integers(0, 750, n),
                np.full(n, 4),
                values.sum(1),
            ]
        )
    for same in [False, True]:
        a = list(match(sets, vectors, 150, 50, same))
        b = list(reference(sets, vectors, seconds=150, total=50, peak=50, worker=same))
        assert a == b and len(a) > 5
        assert len(a) == len({i for i, _ in a}) == len({j for _, j in a})


def test_exact_boundaries_and_empty_set():
    a = np.array([[0, 0, 1, 12], [1, 30, 1, 12]])
    b = np.array([[1, 15, 1, 14]])
    x = {0: [12], 1: [12]}
    y = {0: [14]}
    assert list(match([a, b], [x, y], 15, 2, True)) == [(1, 0)]
    assert not list(match([a, b], [x, y], 14, 2))
    assert not list(match([a, b], [x, y], 15, 1))
    assert not list(match([a, b[:0]], [x, {}], 15, 2))
