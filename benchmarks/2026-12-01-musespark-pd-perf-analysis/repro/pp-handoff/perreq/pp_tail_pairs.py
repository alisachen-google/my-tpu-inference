"""Pair two-step PP8 tails in serial static data by visit and prompt.

Call from a collection with the static metrics module, ppstep_lib and the
ppstep_parse / ppstep_join outputs for each run. All durations in ms.
"""

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean, median

from ppstep_lib import is_fwd, load_runs

RANKS = ("0x0x0_TC0", "1x0x0_TC1")


def load_steps(base, name):
    source = base / name
    log = Path(str(source) + ".join").read_text().splitlines()[:8]
    assert len(log) == 8
    for line in log:
        assert "bucket agrees on" in line
        values = line.split()
        assert int(values[-3]) == int(values[-1])
    rows = [
        line.split() for line in Path(str(source) + ".steps").read_text().splitlines()
    ]
    runs = load_runs(str(source) + ".runs.tsv")
    first, last = ([x for x in runs[key] if is_fwd(x[-1])] for key in RANKS)
    assert len(first) == len(last)
    times = {round(v[0], 6): i for i, v in enumerate(first)}
    assert len(times) == len(first)
    return rows, times, first, last


def tail(x, y):
    return (
        x[10] == "F"
        and y[10] == "C"
        and int(x[6]) == int(y[2])
        and int(y[6]) == 0
        and x[9] == y[9] == "1024"
        and 1024 < int(x[2]) + int(y[2]) <= 2048
    )


def read(base, name):
    import metrics

    data = metrics.load(name)
    rows, times, first, last = load_steps(base, name)
    windows = []
    for phase, v in data.items():
        if phase in ("warmup", "long1"):
            continue
        assert v["begin"]["conc"] == 1
        t = v["begin"]["epoch"] % 86400
        for i, r in v["rows"].items():
            windows.append((t + r["start"], t + r["end"], phase, i, r))
    ans = {}
    count = Counter()
    for x, y in zip(rows, rows[1:]):
        if not tail(x, y):
            continue
        count["two_step"] += 1
        prefix = int(x[3])
        total = int(x[2]) + int(y[2])
        idx = times[float(x[0])]
        assert times[float(y[0])] == idx + 1
        start, stop = first[idx][0], last[idx + 1][2]
        assert start < stop
        match = [q for q in windows if q[0] <= start <= q[1]]
        if len(match) != 1:
            count["time_rejected"] += 1
            continue
        begin, end, phase, i, r = match[0]
        if prefix + total != r["isl"] or r["cached"] != prefix:
            count["tokens_rejected"] += 1
            continue
        key = phase, i, r["prompt"], prefix, total, int(x[4])
        assert key not in ans
        d, e = (list(map(float, z[12:20])) for z in (x, y))
        before = 1000 * (start - begin)
        span = 1000 * (stop - start)
        ttft = 1000 * r["ttft"]
        after = ttft - before - span
        if min(before, after) < -2:
            count["clock_rejected"] += 1
            continue
        ans[key] = dict(
            cut=int(x[2]),
            first_max=max(d),
            second_max=max(e),
            peak=max(d + e),
            work=sum(d + e),
            rank_max=max(a + b for a, b in zip(d, e)),
            span=span,
            before=before,
            after=after,
            ttft=ttft,
        )
    print(name, dict(count), len(ans), dict(Counter(q["cut"] for q in ans.values())))
    return ans


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("control")
    p.add_argument("variant")
    a = p.parse_args()
    c, d = (read(a.base, x) for x in [a.control, a.variant])
    keys = sorted(k for k in c.keys() & d.keys() if c[k]["cut"] != d[k]["cut"])
    print(
        "strict pairs with split change", len(keys), dict(Counter(k[0] for k in keys))
    )
    if not keys:
        return
    for k in c[keys[0]]:
        x, y = ([s[i][k] for i in keys] for s in [c, d])
        delta = [v - u for u, v in zip(x, y)]
        print(
            k,
            "means, medians, mean and median paired change, wins",
            *(
                round(t, 3)
                for t in [
                    fmean(x),
                    fmean(y),
                    median(x),
                    median(y),
                    fmean(delta),
                    median(delta),
                ]
            ),
            sum(t < 0 for t in delta),
        )


if __name__ == "__main__":
    main()
