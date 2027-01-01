"""Check how much of queue occupancy the release proxies actually recover."""

import json
import sys
from pathlib import Path
import numpy as np
from pp_join_screen import available
from pp_join_compare import load


def count_before(a, t):
    return np.searchsorted(np.sort(a), t, side="right")


def sample(base, phase, d, kind):
    x = base["d%d" % d]
    first = x[:, 0] + x[:, 1]
    q = base["q%d" % d]
    begin = first.min() + 30
    end = first.max() - 30
    valid = (q[:, 0] >= begin) & (q[:, 0] <= end)
    release = available(x, q, phase["d%d" % d], kind)
    assert (release <= first).all() and (release >= x[:, 0]).all()
    times = q[valid, 0]
    expected = q[valid, -1]
    count = count_before(release, times) - count_before(first, times)
    assert (count >= 0).all()
    return np.column_stack((expected, count))


def compute(path, records, kind):
    name = path.name.split(".")[0]
    base = np.load(path, allow_pickle=False)
    phase = np.load(path.with_name(name + ".phase.npz"), allow_pickle=False)
    actual = json.loads(Path("stall", name + ".digest.json").read_text())["p90"]
    a = np.vstack([sample(base, phase, d, kind) for d in base["rank"]])
    expected, count = a.T
    est = records[name, kind, 5, "lpf"]["p90"]
    print(
        name,
        kind,
        *np.round(
            [
                actual,
                est,
                expected.mean(),
                count.mean(),
                np.mean(abs(expected - count)),
                np.mean(count == expected),
                np.mean(abs(expected - count) <= 1),
            ],
            3,
        ),
    )
    return np.array(
        [
            est - actual,
            100 * (est / actual - 1),
            expected.mean(),
            count.mean(),
            np.mean(abs(expected - count)),
            np.mean(count == expected),
            np.mean(abs(expected - count) <= 1),
        ]
    )


if __name__ == "__main__":
    records = load(sys.argv[2:])
    for kind in ["first", "snapshot", "admit"]:
        a = np.array(
            [
                compute(Path(sys.argv[1]) / (n + ".input.npz"), records, kind)
                for n, r, lmt, p in records
                if r == kind and lmt == 5 and p == "lpf"
            ]
        )
        print(
            "median",
            len(a),
            kind,
            np.round(np.median(a, axis=0), 3),
            np.round(np.median(abs(a[:, 1])), 3),
        )
