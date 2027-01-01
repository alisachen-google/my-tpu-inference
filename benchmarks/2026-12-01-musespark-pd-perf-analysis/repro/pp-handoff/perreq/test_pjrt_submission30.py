"""Ensure dropped PJRT starts cannot shift subsequent requests."""

import numpy as np
import pytest

from pjrt_submission29 import align_launches, normalized, order_pjrt


def pack(times, ids=(1, 1, 1, 2)):
    return np.array(times) * 10000 + ids


@pytest.mark.parametrize("drop", range(4))
def test_align(drop):
    launch = pack([1, 3, 5, 7])
    got = align_launches(
        np.delete(launch, drop), pack([2, 4, 6, 8]), pack([6, 8, 9, 10])
    )
    launch[drop] = -1
    np.testing.assert_array_equal(got, launch)


@pytest.mark.parametrize("bad", [[1, 2, 5], [1, 3, 9], [1, 4, 4], [5, 3, 1], [1, 5, 7]])
def test_fail_closed(bad):
    with pytest.raises(AssertionError):
        align_launches(pack(bad, 1), pack([2, 4, 6, 8]), pack([6, 8, 9, 10]))


def test_conflicts():
    starts = pack([1, 3, 5], 1)
    finishes = pack([2, 4, 6, 8])
    for end in (pack([6, 8, 8, 10]), pack([6, 8, 9, 10], 1), pack([1, 8, 9, 10])):
        with pytest.raises(AssertionError):
            align_launches(starts, finishes, end)


def test_discard_neighbors(tmp_path):
    stub = str(tmp_path / "example")
    tr = np.zeros((4, 8, 4), dtype=np.int64)
    for header, offset in (("pjrt29", 0), ("tgt29", 2)):
        d = {}
        t = np.arange(4) * 10 + 5 + offset
        tr[:, :, offset] = t[:, None] - 2
        tr[:, :, offset + 1] = t[:, None] - 1
        for rank in range(8):
            for k in range(3):
                x = pack(t + k - 2)
                if header == "tgt29" and rank == 3 and k == 0:
                    x = np.delete(x, 1)
                d[f"r{rank}_{k}"] = x
        np.savez(stub + "." + header + ".npz", **d)
    np.save(stub + ".rank29.npy", tr)
    *_, valid = normalized(stub)
    np.testing.assert_array_equal(valid, [True, False, True, True])
    np.testing.assert_array_equal(valid[1:] & valid[:-1], [False, False, True])


def test_midnight_scheduling(tmp_path):
    # The first draft starts during pre-measurement compilation and ends
    # the next day. Raw sorting shifts all four starts by one.
    stub = str(tmp_path / "midnight")
    day = 86_400_000_000
    d = np.array([4, 20, 32, 40])
    tr = np.zeros((4, 8, 4), dtype=np.int64)
    for lane, header, ends in [(1, "pjrt29", d), (3, "tgt29", d + 4)]:
        tr[:, :, lane - 1] = (ends - 2)[:, None]
        tr[:, :, lane] = (ends - 1)[:, None]
        events = {}
        for rank in range(8):
            for k in range(3):
                stamps = ends + k - 2
                if k == 0 and lane == 1:
                    stamps[0] = day - 4
                events[f"r{rank}_{k}"] = pack(stamps)
        np.savez(stub + "." + header + ".npz", **events)
    np.save(stub + ".rank29.npy", tr)
    _, start, stop, ids, *_, valid = normalized(stub)
    assert valid.all()
    np.testing.assert_array_equal(start[:, 0], [-4, 18, 30, 38])
    np.testing.assert_array_equal(stop[:, 0], [3, 19, 31, 39])
    np.testing.assert_array_equal(ids, [1, 1, 1, 2])


def test_after_midnight_cleanup():
    day = 86_400_000_000
    values = pack([day - 20, day - 17, day - 9, 8])
    np.testing.assert_array_equal(
        order_pjrt(values, day - 800), pack([day - 20, day - 17, day - 9, day + 8])
    )
    np.testing.assert_array_equal(
        order_pjrt(pack([3, 1, 2, 4]), 11), pack([1, 2, 3, 4])
    )


def test_malformed_clocks():
    with pytest.raises(ValueError):
        order_pjrt(pack([3, 1, 2, -1]), 4)
    with pytest.raises(ValueError):
        order_pjrt(pack([3, 1, 2, 6]), -1)
