import numpy as np
import pytest

from pp_query_groups import blocks, features


def reference(p, w):
    before = saved = 0
    for q in range(0, w, 1024):
        live = min(w - q, 1024)
        old = 256 if live <= 256 else 512 if live <= 512 else 1024
        for key in range(0, p + q + live, 1024):
            before += old * 1024
            if key + 1023 <= p + q:
                saved += (old - ((live + 127) // 128) * 128) * 1024
    return before, saved


def test_all_boundaries():
    for p in (0, 1, 1022, 1023, 1024, 1025, 65536, 65535, 400003):
        work = [k + d for k in range(128, 8193, 128) for d in (-1, 0, 1)]
        _, old, saved, _, _ = blocks(p, work)
        expected = np.array([reference(p, w) for w in work])
        np.testing.assert_array_equal(old, expected[:, 0])
        np.testing.assert_array_equal(saved, expected[:, 1])


def test_live_group_gate():
    _, _, delta, _, _ = blocks(
        65536,
        [128, 129, 256, 257, 384, 385, 512, 513, 640, 641, 768, 769, 896, 897, 1024],
    )
    np.testing.assert_array_equal(
        delta // 65536, [128, 0, 0, 128, 128, 0, 0, 384, 384, 256, 256, 128, 128, 0, 0]
    )
    assert blocks(0, 513)[2] == 0


@pytest.mark.parametrize("p,w", [(-1, 1024), (4096, -1), (4096, 0)])
def test_bad_lengths(p, w):
    with pytest.raises(ValueError):
        blocks(p, w)


def test_exclude_unresolved():
    x = np.zeros((2, 18))
    x[:, 2] = [768, 1024]
    x[:, 9] = 1024
    result = features(
        x, np.array([[0, 65536, 513], [0, 0, 255]]), np.array([12.0]), 1.0e-7
    )
    assert result["valid"].tolist() == [True, False]
    assert result["changed_rows"].tolist() == [1, 0]
    assert result["removed"].tolist() == [65536 * 384, 0]
