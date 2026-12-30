"""Check the rank and client interval arithmetic against direct overlap sums."""

from statistics import quantiles

import numpy as np
from curve_tail30 import overlap
from phase_tail30 import cumulative, measure
from target_mix import Turn


def test_reference_intervals():
    rng = np.random.default_rng(30)
    for n in range(1, 250):
        num = int(rng.integers(1, 75))
        parts = rng.integers(0, 11, size=num * 2 + 1).cumsum()
        left = parts[:-1:2]
        right = parts[1::2]
        test = np.r_[rng.uniform(-100, parts[-1] + 100, 60), parts]
        actual = cumulative(left, right, test)
        truth = (np.minimum(test[:, None], right) - left).clip(min=0).sum(axis=1)
        np.testing.assert_allclose(actual, truth)
        count = int(rng.integers(1, 70))
        raw = {}
        for i in range(count):
            start = rng.integers(0, 200) / 10
            end = start + rng.integers(1, 100) / 10
            raw[i] = Turn(
                start - 0.5, end, int(rng.integers(1, 40000)), 1000, 0, 0.5, 120, 4
            )
        v = overlap(raw)
        for i in raw:
            q = raw[i]
            tot = 0.0
            kv = 0.0
            for j, w in raw.items():
                t = max(0, min(q.end, w.end) - max(q.start + 0.5, w.start + 0.5))
                tot += t
                kv += t * w.prompt
            assert abs(v[i][1] - tot / q.generation) < 1e-8
            assert abs(v[i][2] - kv / q.generation) < 1e-6
        a = np.sort(rng.uniform(0, 1600, max(2, n)))
        lim = (len(a) - 1 + 9) // 10
        lo, rem = divmod(len(a) - 1, 10)
        x = (a[lo] * (10 - rem) + a[lim] * rem) / 10
        assert abs(x - quantiles(a, n=10, method="inclusive")[0]) < 1e-9
        if x >= 300:
            assert (a < 300).sum() <= lim
        cuts = rng.integers(0, 30000, size=(1000, 10)).cumsum().reshape(-1, 10)[:, :9]
        area, counts = measure(raw, cuts, 0)
        for k, q in raw.items():
            x = (q.start + q.ttft) * 1e6
            y = q.end * 1e6
            ref = (np.minimum(cuts[:, 1:], y) - np.maximum(cuts[:, :-1], x)).clip(
                min=0
            ).sum(axis=0) / (y - x)
            np.testing.assert_allclose(area[k], ref, rtol=1e-8, atol=1e-10)
            assert counts[k] == np.sum((cuts[:, 0] >= x) & (cuts[:, 0] < y))


def test_named_decoders():
    from phase_tail30 import named_decoders

    names = [
        f"http://example-sglang-server-{v}.example:30000" for v in ("0-1", "1-0", "1-1")
    ]
    for count in (1, 2, 3):
        assert named_decoders(reversed(names[:count])) == {
            n: i for i, n in enumerate(names[:count])
        }
    single = [names[0].replace("0-1", f"0-{i}") for i in (1, 2, 3)]
    for count in (1, 2, 3):
        assert named_decoders(reversed(single[:count])) == {
            n: i for i, n in enumerate(single[:count])
        }
    for invalid in [
        [],
        single[1:],
        [single[0], single[2]],
        [*single[:2], names[2]],
        [single[0].replace("0-1", "00-01")],
        [single[0] + "/api"],
        [single[0].replace("http://", "http://user@")],
        names[1:],
        [names[0], names[1].replace("example", "other")],
        [names[0], names[0].replace("30000", "30001")],
        [names[0].replace("0-1", "0-0")],
        [names[0].replace(".example", ".other")],
        ["http://[::1]:30000"],
    ]:
        try:
            named_decoders(invalid)
        except ValueError:
            continue
        raise AssertionError("invalid worker set accepted")


if __name__ == "__main__":
    test_reference_intervals()
    print("249 cases passed")
    test_named_decoders()
