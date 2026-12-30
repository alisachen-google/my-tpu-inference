"""Validate the conservative overlap arithmetic against synthetic intervals."""

import numpy as np

from queue_overlap30 import counters, devices, intervals, span


def test_lower_bound():
    rng = np.random.default_rng(352)
    for _ in range(400):
        guard = rng.integers(0, 30)
        n = rng.integers(65, 2000)
        queue = rng.random(n + guard * 2) < rng.random()
        device = rng.random(n + guard * 2) < rng.random()
        device[:guard] = device[n + guard :] = False
        overlap = (queue & device).sum()
        assert 0 <= span(queue.sum(), device.sum(), n, guard) <= overlap


def test_intervals():
    stream = []
    for r in range(8):
        for i in range(4):
            items = [
                (
                    "stage_seconds",
                    'category="process_queue",forward_overlap="none",',
                    i * 2,
                ),
                (
                    "stage_seconds",
                    'category="process_queue",forward_overlap="full",',
                    i * 3,
                ),
                ("stage_seconds", 'category="other",forward_overlap="none",', i * 55),
                ("idle_seconds", "", 0),
                ("iterations", "", i * 100),
            ]
            for key, names, v in items:
                stream.append(
                    f'{60 * i} decode1 sglang:scheduler_{key}_total{{{names}tp_rank="{r}"}} {v}'
                )
    series, workers = counters(stream, 0, 180)
    stamps, t = intervals(series, workers, 1)
    np.testing.assert_equal(stamps, [0, 60, 120, 180])
    np.testing.assert_equal(t["process_queue"], [5, 5, 5])
    key = next(iter(series))
    for action in ("inconsistent", "negative", "missing"):
        bad = {k: v.copy() for k, v in series.items()}
        if action == "inconsistent":
            bad[key][180] += 20
        elif action == "negative":
            bad[key][180] = 0
        else:
            bad = {k: v for k, v in bad.items() if k[1] != 4}
        try:
            intervals(bad, workers, 1)
        except ValueError:
            continue
        raise AssertionError("invalid samples accepted")


def test_devices():
    tr = np.array([[1, 3, 4, 7], [9, 10, 11, 20], [21, 22, 0, 0]], dtype=np.int64)[
        :, None, :
    ].repeat(8, axis=1)
    second = tr.copy()
    second[0, :, 0] += 1
    sample = devices([tr, second], np.array([2, 5, 9, 11, 19, 22]))
    np.testing.assert_allclose(sample["target"] * 1e6, [1, 2, 0, 8, 1])
    np.testing.assert_allclose(sample["draft"] * 1e6, [1, 0, 1, 0, 1])
    np.testing.assert_equal(sample["steps"], [1, 0, 0, 1, 0])
    broken = tr.copy()
    broken[0, 0, 3] = 12
    try:
        devices([broken], np.array([1, 22]))
    except AssertionError:
        return
    raise AssertionError("overlapping draft/target times accepted")


if __name__ == "__main__":
    test_intervals()
    test_devices()
    test_lower_bound()
    print("Queue counter, track and 400 lower bound checks passed")
