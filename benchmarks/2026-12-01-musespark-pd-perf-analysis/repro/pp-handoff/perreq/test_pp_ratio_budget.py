import numpy as np
import pytest

from pp_ratio_budget import bins, curve, excursions, requirements, traces, ORDER


def test_relative_rates():
    assert requirements(10, 10, 2, 2) == (1, 1)
    assert requirements(8, 9, 2, 3) == (1.5, 1.0)
    np.testing.assert_allclose(requirements(10, 10, 2, 1), [2 / 3, 4 / 3])
    np.testing.assert_allclose(requirements(8, 10, 2, 4), [25 / 12, 25 / 24])


@pytest.mark.parametrize(
    "input", [(1, 0, 2, 2), (float("nan"), 1, 2, 2), (1, 1, -1, 2)]
)
def test_invalid(input):
    with pytest.raises(ValueError):
        requirements(*input)


def test_clipped_intervals():
    b = bins([-1, 0.2, 0.9, 2.4], [0.1, 0.4, 1.5, 7], 4)
    np.testing.assert_allclose(b, [0.4, 0.5, 0.6, 1.0])
    np.testing.assert_allclose(
        bins([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], 3), [1.0, 1.0, 1.0]
    )
    with pytest.raises(ValueError):
        bins([0.2, 0.3], [0.6, 0.7], 2)


def test_against_naive():
    rng = np.random.default_rng(237)
    for t in range(1, 31):
        a, b = np.sort(rng.uniform(-2, t + 2, size=400)).reshape(-1, 2).T
        expected = [
            sum(max(0, min(i + 1, y) - max(i, x)) for x, y in zip(a, b))
            for i in range(t)
        ]
        np.testing.assert_allclose(bins(a, b, t), expected, atol=1e-8)


def test_backlog():
    # No accumulation of unused capacity before the burst.
    np.testing.assert_allclose(
        excursions([0, 1.5, 1.8, 0, 0.5]), [0, 0.5, 1.3, 0.3, 0], atol=1e-9
    )
    np.testing.assert_allclose(excursions([0.5, 0.75, 0], 0.5), [0, 0.5, 0], atol=1e-9)
    with pytest.raises(ValueError):
        excursions([1, -1])


def test_nonmonotone_reference(tmp_path):
    p = tmp_path / "ref.csv"
    p.write_text("date,p90,tokens_per_gpu\na,1,2\na,2,3\n")
    with pytest.raises(ValueError):
        curve(p)


def test_timed_draft_and_warmup(tmp_path):
    path = tmp_path / "runs.tsv"
    rows = [f"{k}\t0\t4\t5\tunquant_L1_split2_fwd" for k in ORDER]
    rows.append(f"{ORDER[-1]}\t0\t5\t5.25\tdflash_L1_split3_fwd")
    rows.append(f"{ORDER[0]}\t0\t1\t1.5\tspec_ops_L1_split10_fwd")
    path.write_text("\n".join(rows) + "\n")
    times = traces(path, 4, 2)
    assert times.shape == (8, 2)
    assert times[-1, 1] == 0.25 and times.sum() == 8.25
