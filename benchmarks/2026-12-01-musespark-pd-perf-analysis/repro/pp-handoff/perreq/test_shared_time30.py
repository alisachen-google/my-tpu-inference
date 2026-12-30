"""Regression checks for the cost and matched-turn sensitivity analyses."""

import contextlib
import io
import numpy as np
from agg_pairs30 import percentile
from shared_time30 import account, normalize_unified, selected, traffic
from target_mix import Turn


def test_selected():
    full = {"full": (0, 5)}
    both = dict(full, peer=(1, 5))
    assert selected(both, True) == {"peer": (1, 5)}
    assert selected(both, False) == both
    for spec in (
        full,
        dict(full, peer=(0, 5)),
        dict(full, peer=(-1, 3)),
        dict(full, peer=(2, 6)),
        dict(full, peer=(2, 2)),
    ):
        try:
            selected(spec, True)
        except ValueError:
            continue
        raise AssertionError("Invalid intersection")


def test_counts_and_offsets():
    def sequence(shift):
        return [
            (1, 8, 23 + shift),
            (9, 1, "draft"),
            (10, 4, 8 + shift),
            (15, 9, 24 + shift),
        ]

    sample = {i: sequence(-int(i == 6)) for i in range(8)}
    with contextlib.redirect_stdout(io.StringIO()):
        normalize_unified(sample)
    assert all(
        [x[2] for x in seq] == ["P", "draft", "target", "P"] for seq in sample.values()
    )
    raw, starts = account(sample[0], 4e-6, 20e-6)
    assert raw == {"P": 10, "draft": 1, "target": 4, "outside": 1}
    assert starts["P"] == 1
    for change in ("varying", "missing", "extra"):
        bad = {i: sequence(0) for i in range(8)}
        if change == "varying":
            bad[2][2] = (10, 4, 10)
        elif change == "missing":
            bad[2].pop(1)
        else:
            bad[2].append((25, 3, 9))
        try:
            normalize_unified(bad)
        except (AssertionError, ValueError):
            continue
        raise AssertionError(change)


def test_clipping():
    rows = [
        Turn(0, 2, 50, 5, 15, 1, 4, 2),
        Turn(1.5, 2.5, 30, 10, 7, 0.5, 18, 3),
        Turn(2, 3, 10, 2, 2, 1, 0, 1),
    ]
    clip = traffic(rows, 1.5, 2.25)
    np.testing.assert_allclose(
        clip, [[2, 12, 52, 9], [1, 5, 55, 15], [1, 7.5, 47.5, 11]]
    )
    np.testing.assert_allclose(
        clip + traffic(rows, 2.25, 3) + traffic(rows, 0, 1.5), traffic(rows, 0, 3)
    )


def test_percentile():
    rng = np.random.default_rng(253)
    for _ in range(500):
        x = np.sort(rng.normal(size=rng.integers(1, 200)))
        w = rng.integers(0, 10, size=len(x))
        w[-1] += 1
        assert abs(percentile(x, w) - np.quantile(np.repeat(x, w), 0.1)) < 1e-11


if __name__ == "__main__":
    test_selected()
    test_counts_and_offsets()
    test_clipping()
    test_percentile()
    print("Clock, clipping, program order and weighted percentile checks passed")
