"""CPU checks for PP0 and decode second accounting."""

import numpy as np

from feed30 import occupancy, summary


def run():
    rng = np.random.default_rng(900)
    times = np.arange(50, 95)
    t = rng.uniform(40, 110, size=(300, 2))
    pairs = np.sort(t, axis=1)
    observed = occupancy(pairs, times)
    expected = np.array(
        [sum(max(0, min(s + 1, b) - max(s, a)) for a, b in pairs) for s in times]
    )
    np.testing.assert_allclose(observed, expected, atol=1e-8)

    def row(t, a, b, queue):
        return (
            [t, t / 5, int(queue >= 0), queue, 1, 2, 3]
            + [a, 0, 6, 1, 0, 0, 0, 0, 0]
            + [b, 0, 0, 2, 0, 0, 0, 0, 0]
        )

    sample = np.array(
        [row(1, 1, 3, 8), row(2, 1, 1, -1), row(3, 2, 0, 5), row(4, 3, 3, 6)]
    )
    top = summary(sample, 3, 0, 5, 0)
    assert top["seconds"] == 4 and top["matched_share"] == 0.8
    assert top["vacancies"] == 10 and top["partial"] == 8
    assert top["p_queue"] == 5 and top["reported"] == 0.5
    assert top["transfers"] == 6 and top["ready"] == 3
    assert top["p_busy"] == 0.5 and top["partial_share"] == 0.8
    inner = summary(sample, 3, 0, 5, 2)
    assert inner["seconds"] == 1 and inner["partial"] == 4
    assert np.isnan(inner["p_queue"])
    assert summary(sample[3:], 3, 0, 5, 0) is None


if __name__ == "__main__":
    run()
