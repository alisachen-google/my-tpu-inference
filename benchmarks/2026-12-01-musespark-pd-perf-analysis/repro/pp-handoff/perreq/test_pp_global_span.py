import pytest
from pp_global_span import counted, shape
from pp_pair_steps import count_pairs, traffic
from tail_exposure31 import spans, residual


def test_layer_payload_and_pairs():
    assert traffic("fp4") == 3194880
    assert traffic("fp8") == 6311936
    d, counts, work = count_pairs(
        [
            ("ex_p4", 0.1, 1.7),
            ("ex_p4", 0.12, 1.75),
            ("ex_p4", 0.01, 0.05),
            ("ex_p8", 0.03, 1.77),
            ("ex_p8", 0.02, 0.048),
            ("ex_c8", 0.01, 0.95),
            ("ex_full", 0.03, 1.1),
            ("end", 0.02, 0.0),
        ]
    )
    assert d == 8 and counts["ex_p4"] == 2 and counts["drain_ex_p8"] == 1
    assert work["ex_p4"] == 3.45


@pytest.mark.parametrize(
    "markers",
    [
        [("ex_p4", 0, 1.7)],
        [("ex_p4", 0, 0.05)],
        [("ex_p8", 0, 1.9), ("ex_p4", 0, 0.02)],
        [("ex_c8", -0.1, 0.98)],
        [("ex_p4", 0, 0.55)],
    ],
)
def test_incomplete_pair_count(markers):
    with pytest.raises(ValueError):
        count_pairs(markers)


def test_shapes():
    assert counted(shape("trace1/bench_5x8_150000")) == (735, 60)
    assert counted(shape("trace1/bench_4x8_1024_1025_0_14337")) == (18, 1)
    assert shape("trace2/bench_4x8_150000") is None
    with pytest.raises(ValueError):
        shape("trace1/bench_4x8_1_2")


def test_q8_dispatch():
    for pos in range(0, 1048577, 1024):
        for i in range(max(pos - 1, 0), pos + 2):
            n = (i + 1023) // 1024
            main = max(n - 3, 0) // 12
            four = (max(n - 3, 0) - 12 * main) // 4
            left = max(n - 2 - 12 * main - 4 * four, 0)
            assert residual(i, query=8) == (n, left, left)
    assert residual(131071, query=8) == (128, 2, 2)
    assert residual(131071, query=4) == (128, 6, 2)
    with pytest.raises(ValueError):
        residual(1, query=12)


def test_span_walk():
    for q in (8, 4):
        for start, end in [(0, 4000), (1009, 1024), (131069, 131073), (750000, 751256)]:
            assert [r for r, n in spans(start, end, query=q) for _ in range(n)] == [
                residual(p, query=q) for p in range(start, end)
            ]
