"""Ensure dropped PJRT starts cannot shift subsequent requests."""

import numpy as np
import pytest

from pjrt_submission29 import align_launches, normalized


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
