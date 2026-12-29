"""Find PP forwards that necessarily include a long uncached admission.

Use only whole forward ordinals agreed by all eight rank diagnostics. Until
the sum of all new tokens scheduled since the admission reaches its own
uncached work, even allocating every new token to that request cannot
complete it. On this FCFS pipeline at most one partial request exists, and
when it cannot run the scheduler parks the whole pass. Count exclusive
one-row service separately. Never distribute shared time between rows.
Assumes no retraction or cancellation of the matched partial request.
"""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ppstep_lib import fwd_list, load_runs
from trip29 import ORDER


def map_diag(base):
    runs = load_runs(base + ".runs.tsv")
    launches = [[z[0] for z in fwd_list(runs[k])] for k in ORDER]
    del runs
    steps = [s.split() for s in Path(base + ".steps").read_text().splitlines()]
    times = [float(r[0]) for r in steps]
    start = launches[0].index(times[0])
    off = len(launches[0]) - start
    assert launches[0][start : start + len(steps)] == times
    launches = [f[-off:][: len(times)] for f in launches]
    assert all(len(f) == len(times) and f == sorted(f) for f in launches)
    diag = defaultdict(dict)
    for l in Path(base + ".recomp.tsv").read_text().splitlines():
        x = l.split()
        r = int(x[2])
        i = bisect_right(launches[r], float(x[3]))
        if i == 0 or i >= len(launches[r]):
            continue
        key = (x[4], int(x[7]))
        assert r not in diag[key]
        diag[key][r] = (i, x)
    admissions = {}
    repeat = Counter()
    agree = 0
    for (rid, left), points in sorted(diag.items(), key=lambda z: -z[0][1]):
        if 0 not in points:
            continue
        i, x = points[0]
        if len(points) != 8 or not all(
            j == i and row[5:8] == x[5:8] for j, row in points.values()
        ):
            continue
        agree += 1
        if repeat[rid]:
            continue
        repeat[rid] += 1
        step = steps[i]
        p = int(x[6])
        assert int(x[5]) == left + p
        assert int(step[3]) >= p and (
            int(step[1]) != 1 or int(step[3]) == p and int(step[2]) <= left
        )
        admissions[int(x[0])] = (i, p, left)
    print(
        base,
        "steps, diagnostics, aligned, distinct",
        len(steps),
        len(diag),
        agree,
        len(admissions),
        flush=True,
    )
    assert len(diag) == agree, "every diagnostic must agree across the eight stages"
    return np.array([[float(t) for t in x[:10] + x[12:20]] for x in steps]), admissions


def necessary(steps, records):
    totals = np.cumsum(steps[:, 2])
    for pos, (start, prefix, left) in records.items():
        if left < 65536:
            continue
        limit = (totals[start - 1] if start else 0) + left
        last = np.searchsorted(totals, limit)
        if last >= len(steps):
            continue
        # Charge at most the full step's input to this request up to last.
        ids = np.arange(start, last + 1)
        yield pos, ids, prefix, left


def report(label, x, mask):
    sel = x[mask]
    if not len(sel):
        return
    single = sel[sel[:, 1] == 1]
    multi = sel[sel[:, 1] > 1]
    small = single[single[:, 2] <= 2048]
    vals = [
        len(sel),
        sel[:, 10].sum() / 1000,
        len(single),
        single[:, 2].sum(),
        single[:, 10].sum() / 1000,
        len(multi),
        multi[:, 10].sum() / 1000,
        len(small),
        small[:, 10].sum() / 1000,
    ]
    print(label, *(round(float(v), 3) for v in vals))


def inspect(base, name, detail, refresh=None):
    x, records = map_diag(base)
    big = list(necessary(x, records))
    label = {}
    byname = defaultdict(set)
    if detail:
        from admit_wait29 import join_diagnostics
        from miss_ledger29 import analyze
        from release_gap29 import measure

        turns, _, joined, degrees = join_diagnostics(name, Path.cwd())
        ledger = analyze(name)
        gaps = measure(name)
        if refresh:
            from leaf_replay import load
            from refresh_replay29 import simulate

            pages, windows, threshold = refresh
            assert min(pages, windows, threshold) > 0
            run = load(name)
            ref, alt = [simulate(run, pages, windows, t)[1] for t in (0, threshold)]
            assert ref.keys() == alt.keys()
        increased = {}
        for key, q in turns.items():
            if q.new < 65536 or len(joined[key]) != 1:
                continue
            pos = joined[key][0][0]
            if degrees[pos] != 1 or pos not in records:
                continue
            assert records[pos][2] == q.new
            label[pos] = key
            byname["linked"].add(pos)
            byname["repeat" if key[1] else "initial"].add(pos)
            m = ledger[key]
            if m.projected >= 65536 and m.matched and not m.seen and m.same:
                byname["same-short"].add(pos)
                if m.strict:
                    byname["strict"].add(pos)
                    if (m.sid, m.before, m.evicted) in gaps:
                        byname["release-gap"].add(pos)
                    if refresh and m.offer == "not_stored" and m.room in ref:
                        a, b, c, d = ref[m.room]
                        if c or d or a > 1 or b > 1:
                            continue
                        hit = q.prompt - q.new
                        gain = min(alt[m.room][1] * 256, q.prompt - 1) - max(
                            hit, b * 256
                        )
                        if gain >= 2048:
                            increased[pos] = gain
                            byname["refresh"].add(pos)
        if refresh:
            for label2, subset in [
                ("union", byname["refresh"] | byname["release-gap"]),
                ("both", byname["refresh"] & byname["release-gap"]),
            ]:
                byname[label2] = subset
            nested = [
                ids[np.cumsum(x[ids, 2]) <= increased[pos]]
                for pos, ids, _, _ in big
                if pos in increased
            ]
            print(
                "projected increase on strict", len(increased), sum(increased.values())
            )
            if nested:
                report(
                    "steps wholly inside projected offers",
                    x,
                    np.unique(np.concatenate(nested)),
                )
    byname["all-large"] = {v[0] for v in big}
    touched = Counter()
    lower = np.where(x[:, 1] == 1, x[:, 3], 0)
    print(
        "label | steps s | exclusive steps tokens s | mixed steps s | exclusive <=2048 steps s"
    )
    report("all", x, x[:, 1] > 0)
    for pos, ids, prefix, left in big:
        touched.update(ids)
        low = prefix
        for i in ids:
            if x[i, 1] == 1:
                if i != ids[0]:
                    assert x[i, 3] == 0
                lower[i] = max(lower[i], low)
                low += x[i, 2]
            else:
                low += 1
    print(
        "coverage",
        len(big),
        len(touched),
        "overlap",
        sum(v > 1 for v in touched.values()),
        "linked",
        len(label),
    )
    assert all(x[i, 1] >= v for i, v in touched.items())
    for k, include in byname.items():
        matched = [v for v in big if v[0] in include]
        if not matched:
            continue
        ids = np.unique(np.concatenate([v[1] for v in matched]))
        print(k, "admissions and fresh", len(matched), sum(v[3] for v in matched))
        report(k, x, ids)
    for lim in [65536, 131072, 262144, 393216, 524288]:
        report("prefix at least " + str(lim), x, lower >= lim)
    for lab, mask in [
        ("all", x[:, 2] > 0),
        ("reported-pending", x[:, 6] >= 65536),
        ("low-pending", x[:, 6] < 65536),
    ]:
        small = mask & (x[:, 2] <= 2048)
        report(lab + " small", x, small)
        report(lab + " small deep", x, small & (lower >= 262144))
        report(lab + " small exact-cut", x, small & (x[:, 2] % 1024 == 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--refresh", nargs=3, type=int)
    a = parser.parse_args()
    assert not a.refresh or a.detail
    inspect(str(Path("ewave29") / a.run), a.run, a.detail, a.refresh)
