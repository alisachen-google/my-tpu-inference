"""Measure the page demand for resolved rows only. No assumption on free slots."""

import csv
import sys
from pathlib import Path

import numpy as np


def groups(path, page):
    r = np.load(path)
    x = r["x"]
    idx, p, w = r["rows"].astype(np.int64).T
    assert np.all(w > 0) and np.all(p >= 0)

    def pool(a):
        return np.bincount(idx, weights=a, minlength=len(x)).astype(np.int64)

    def pages(n):
        return (n + page - 1) // page

    ok = pool(w) > 0
    count = x[:, 1].astype(np.int64)
    total = x[:, 2].astype(np.int64)
    assert np.array_equal(pool(w)[ok], total[ok])
    assert np.array_equal(np.bincount(idx, minlength=len(x))[ok], count[ok])
    orig = pages(total + count * page)
    bound = pool(pages(w))
    actual = pool(pages(w + p) - pages(p))
    assert (orig[ok] >= bound[ok]).all() and (bound >= actual).all()
    for group, m in (
        ("all", ok),
        ("one", ok & (count == 1)),
        ("multi", ok & (count > 1)),
        ("within512", ok & (total <= 512)),
        ("over4096", ok & (total > 4096)),
    ):

        def sums(arr):
            return int(np.sum(arr[m]))

        yield dict(
            run=path.name.split(".")[0],
            page=page,
            category=group,
            total_steps=len(x),
            resolved=int(m.sum()),
            rows=sums(count),
            new_tokens=sums(total),
            old_pages=sums(orig),
            bound_pages=sums(bound),
            full_pages=sums(actual),
            saved_pages=sums(orig - bound),
            boundary_hits=sums(orig > bound),
            further_exact_steps=sums(bound > actual),
            unaligned_rows=sums(pool(p % page != 0)),
            delta_p50=float(np.median((orig - bound)[m])),
            delta_p99=float(np.percentile((orig - bound)[m], 99)),
            delta_max=int((orig - bound)[m].max()),
        )


if __name__ == "__main__":
    w = None
    for fn in sys.argv[2:]:
        for row in groups(Path(fn), int(sys.argv[1])):
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(row)
