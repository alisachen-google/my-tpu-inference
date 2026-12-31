import pytest
from pp_report_bounds import parse, bounds, diff


def row(t, ok, n, m, errs=0):
    return f"""01:00:{t:06.3f} INFO     [realtime 00:10 profiling] (r.py:1)
01:00:{t:06.3f} INFO    tput_in=23/s  done={ok + errs} ok={ok} err={errs} (r.py:2)
01:00:{t:06.3f} INFO    tot     in={n:,}  out={m:,} (r.py:3)
"""


data = (
    row(0, 0, 0, 0)
    + row(10, 1, 1980, 20)
    + row(20, 4, 3850, 150)
    + row(30, 5, 5000, 200)
)


def test_bounds():
    t = parse(data)
    assert t[2] == (3620, 4, 4000, 150)
    assert bounds(t, 3600, 3620, 2) == [(4, 4), (100, 100), (3.75, 3.75)]
    assert bounds(t, 3605, 3625, 2) == [(3, 5), (50, 130), (3.25, 5)]
    assert bounds(t, 3601, 3609, 2)[0] == (0, 1)


def test_bad_intervals():
    t = parse(data)
    for limits in [(3599, 3610, 1), (3600, 3631, 8), (3620, 3620, 4), (3600, 3610, 0)]:
        with pytest.raises(ValueError):
            bounds(t, *limits)


def test_bad_counters():
    for x in (
        row(29, 6, 8000, 520),
        row(40, 6, 0, 210),
        row(40, 6, 7000, 199),
        row(40, 4, 9000, 230),
        row(40, 7, 9000, 321, 1),
    ):
        with pytest.raises(ValueError):
            parse(data + x)


def test_order():
    assert diff([(2, 3)], [(2, 4)]) == [(-50, 50)]
    with pytest.raises(ValueError):
        diff([(0, 3)], [(1, 5)])
