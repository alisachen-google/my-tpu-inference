"""Conditional queue and physical page replay after updating the pin.
Retain measured service durations. Let the setup interval absorb contention
for D request slots, then delay first output until a generation slot frees.
Order first outputs by recorded eligibility plus delay propagated within a session. Always compare against a
baseline aligned by the same rule. Service duration, timing of load
reports and raw input order are fixed. This cannot predict throughput.
"""

import csv
import sys
from collections import defaultdict
from heapq import heappop, heappush, heappushpop
from pathlib import Path

import numpy as np

from pp_peer_carry import build, exposure, load


class Limit:
    """Store the most recent N ends in any insertion order."""

    def __init__(self, n):
        if n < 1:
            raise ValueError("Invalid limit")
        self.size = n
        self.ends = []

    def after(self):
        return self.ends[0] if len(self.ends) >= self.size else -np.inf

    def add(self, stop):
        if len(self.ends) < self.size:
            heappush(self.ends, stop)
        else:
            heappushpop(self.ends, stop)


def place(d, y, orders, cap, extra=16, propagate=True, preserve=False):
    raw = np.array([r[:3] for r in d["rows"]])
    first, done = raw[:, 1], raw[:, 2]
    sched = raw.copy()
    side = np.full(len(raw), -1, dtype=int)
    for k, idx in enumerate(orders):
        side[idx] = k
    assert min(side) >= 0
    active = [Limit(cap), Limit(cap)]
    held = [Limit(cap + extra), Limit(cap + extra)]
    followers = defaultdict(list)
    eligible = []
    last = {}
    for i in np.argsort(y["start"], kind="stable"):
        key = y["sid"][i]
        prev = last.get(key)
        last[key] = i
        if propagate and prev is not None and done[prev] <= y["start"][i]:
            followers[prev].append(i)
        else:
            heappush(eligible, (first[i], i))
    count = 0
    while eligible:
        release, i = heappop(eligible)
        count += 1
        s, f, e = raw[i]
        # Sub-microsecond client jitter on an instantaneous response.
        if e - f < 1.0:
            f = e
        r = side[i]
        delay = release - first[i]
        a = max(s + delay, held[r].after())
        b = max(a, active[r].after() if e > f else -np.inf, f + delay)
        if preserve:
            b = max(b, a + (f - s))
        c = b + (e - f)
        assert a <= b <= c and a >= s and b >= f and c >= e - 1.0e-5
        sched[i] = [a, b, c]
        if e > f:
            active[r].add(c)
        held[r].add(c)
        for child in followers[i]:
            heappush(eligible, (first[child] + max(0.0, c - done[i]), child))
    assert count == len(raw)
    for idx in orders:
        a, b, c = sched[idx].T
        assert exposure(a, c, cap + extra) < 1.0e-6
        assert exposure(b, c, cap) < 1.0e-6
    np.testing.assert_allclose(
        sched[:, 2] - sched[:, 1], done - first, atol=2.0, rtol=0.0
    )
    return sched, (sched - raw) / 1e6


def measure(root, base, mode, n, method):
    from pp_d_miss_pages import report

    d, y, cap, (full, window) = load(root, base, n)
    metrics, orders, changed = build(d, y, mode, cap)
    if method not in ("loose", "chain", "preserve"):
        raise ValueError("Unknown schedule")
    sched, delay = place(
        d, y, orders, cap, propagate=method != "loose", preserve=method == "preserve"
    )
    reports = []
    pages = np.full(len(y["p"]), -1, dtype=np.int64)
    for k, order in enumerate(orders):
        adjusted = [[*sched[i].tolist(), *d["rows"][i][3:]] for i in order]
        cost = report((d["sizes"], adjusted), full, window, 4)
        charges = np.array(cost["rows"])
        reports.append(charges.sum(axis=0))
        pages[order] = charges[:, 0]
    assert min(pages) >= 0
    values = dict(zip(cost["labels"], np.sum(reports, axis=0).tolist(), strict=True))
    assert values["total"] == int(pages.sum())
    rec = dict(
        run=n,
        method=method,
        **metrics,
        **values,
        exact=int((pages == y["admit"]).sum()),
        changed_pages=pages[changed].sum(),
        untouched_pages=pages[~changed].sum(),
        shifted=(delay[:, 1] > 0.00001).sum(),
        admission_shift=delay[:, 0].sum(),
        first_shift=delay[:, 1].sum(),
        mean_shift=delay[:, 1].mean(),
        p90_shift=np.quantile(delay[:, 1], 0.9),
        peak_shift=delay[:, 1].max(),
        end_shift=(sched[:, 2].max() - max(x[2] for x in d["rows"])) / 1e6,
    )
    return rec, pages


def main():
    import torch

    from dual98 import fixture

    torch.set_num_threads(1)
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=4)
    )
    root, base, out = map(Path, sys.argv[1:4])
    scenario = sys.argv[4]
    method = sys.argv[5]
    for n in sys.argv[6:]:
        path = out / (n + "." + scenario + "." + method + ".csv")
        result, pages = measure(root, base, scenario, n, method)
        with path.open("x") as f:
            writer = csv.DictWriter(f, fieldnames=result, lineterminator="\n")
            writer.writeheader()
            writer.writerow(
                {k: v if isinstance(v, str) else round(v, 7) for k, v in result.items()}
            )
        np.save(path.with_suffix(".npy"), pages)
        print(
            n,
            scenario,
            method,
            result["total"],
            round(result["mean_shift"], 3),
            flush=True,
        )


if __name__ == "__main__":
    main()
