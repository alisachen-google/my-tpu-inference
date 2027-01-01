"""Align chat headers and device width changes without assigning a D row
change to a specific request. The other worker serves as a within-time control.
"""

from pathlib import Path
import csv
import sys
import json
import numpy as np


def http(n, ft, p):
    entries = []
    with Path("perreq", n + ".jsonl").open() as stream:
        for line in stream:
            item = json.loads(line)
            m = item["metadata"]
            if m["was_cancelled"] or m["benchmark_phase"] != "profiling":
                continue

            def get(key):
                return float(
                    (item["metrics"].get(key) or {}).get("value", float("nan"))
                )

            first = m["request_start_ns"] / 1e9 + get("time_to_first_token") * 0.001
            entries.append(
                (
                    first,
                    get("usage_prompt_tokens"),
                    get("usage_completion_tokens"),
                    get("time_to_first_token") - get("http_req_waiting"),
                    get("decode_duration") * 0.001,
                    get("http_req_chunks_received"),
                )
            )
    rows = np.array(sorted(entries))
    j = np.searchsorted(rows[:, 0], ft - 1e-5)
    assert (j < len(rows)).all()
    usable = np.searchsorted(rows[:, 0], ft + 1e-5) - j == 1
    match = rows[j]
    usable &= (match[:, 1] == p) & np.isfinite(match).all(axis=1)
    return usable, match


def observations(n, base, device):
    z = np.load(base / (n + ".ext.npz"))
    x, a = z["x"], z["ages"]
    day = int(x[:, 1].min() // 86400) * 86400
    last = a[:, 5] - day
    cp, ft = x[:, 4] - day, x[:, 5] - day
    lead = ft - cp
    ok, info = http(n, x[:, 5], x[:, 7])
    length, delay, remain, chunks = info[:, 2:].T
    valid = (
        ok
        & (a[:, 0] >= 0)
        & (x[:, 3] <= a[:, 2])
        & (a[:, 2] <= a[:, 5])
        & (last <= ft)
        & (ft >= x[:, 1].min() - day + 60)
        & (ft <= ft.max() - 60)
    )
    print(
        n, len(x), ok.sum(), valid.sum(), (valid & (remain < 0)).sum(), file=sys.stderr
    )
    for rank, label in enumerate(("decode", "decode2")):
        c = np.load(device / (n + "." + label + ".cycle86.npy"))
        st = c[:, 0]
        assert st[0] < ft[valid].min() - 0.1 < ft[valid].max() + 0.1 < st[-1]
        rise = st[1:][(c[:-1, 3] > c[:-1, 2]) & (c[:-1, 1] < 50)]
        for mode, subset in (
            ("near", valid & (lead < 0.025) & (cp - last >= 0.1)),
            ("slow", valid & (lead < 0.025) & (cp - last >= 0.5)),
            ("far", valid & (lead >= 0.25) & (cp - last >= 0.1)),
            ("all", valid),
        ):
            for role, same in (("selected", True), ("other", False)):
                m = subset & ((x[:, 0] == rank) == same)
                if not np.any(m):
                    continue

                def inside(start, stop):
                    return int(
                        np.sum(
                            (start[m] < stop[m])
                            & (
                                np.searchsorted(rise, stop[m])
                                > np.searchsorted(rise, start[m])
                            )
                        )
                    )

                res = dict(
                    run=n,
                    rank=rank,
                    group=mode,
                    side=role,
                    n=int(m.sum()),
                    tokens=int(length[m].sum()),
                    short=int((m & (length <= 8)).sum()),
                    long=int((m & (length >= 64)).sum()),
                    long_fast=int((m & (length >= 64) & (remain < 0.05)).sum()),
                    long_flat=int((m & (length >= 64) & (remain < 0.01)).sum()),
                    long_one=int((m & (length >= 64) & (chunks == 1)).sum()),
                    near_earlier=inside(last, ft - 0.04),
                    near_client=inside(ft - 0.04, ft + 0.005),
                    near_stage=inside(last, last + 0.04),
                    above=inside(last + 0.04, last + 0.15),
                    middle=inside(last + 0.15, last + 0.4),
                    late=inside(last + 0.4, last + 1),
                    before=inside(last - 0.15, last - 0.04),
                )
                for key, value in (
                    ("lead", lead),
                    ("lag", cp - last),
                    ("http", delay),
                    ("remain", remain),
                    ("length", length),
                ):
                    for q in (10, 50, 90):
                        res[key + str(q)] = round(float(np.percentile(value[m], q)), 6)
                yield res


if __name__ == "__main__":
    w = None
    for n in sys.argv[3:]:
        for row in observations(n, *map(Path, sys.argv[1:3])):
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(row)
