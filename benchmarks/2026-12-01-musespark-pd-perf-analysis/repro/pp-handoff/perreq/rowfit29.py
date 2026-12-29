"""Reconstruct individual PP0 row lengths from the timed batch totals.

Use the same private input tree as continuations29. One request may remain
partly computed after a pass. It participates first on the next pass.
A cut must be page aligned. All first admissions of at least 4096 fresh
tokens are anchored by recomputation diagnostics. Other requests are placed
using the token sums, host hit counts and a window around first checkpoint.
These are inference assumptions. No execution time enters the assignment.
Use only row values common to all solutions of both window choices.
"""

import argparse
import gzip
import re
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np
from continuations29 import map_diag


def checkpoints(source):
    batch = -1
    rows = []
    with gzip.open(source, "rt", errors="ignore") as src:
        for line in src:
            if " PP0 " not in line:
                continue
            if "Prefill batch" in line:
                batch += 1
            if "[dram-offload-trace] ev=admit " not in line:
                continue
            z = dict(re.findall(r"(\w+)=(\S+)", line))
            rows.append((batch, int(z["prompt"]), int(z["device"]), int(z["host"])))
    return batch + 1, np.asarray(rows, dtype=np.int64)


def inputs(base, log):
    x, rec = map_diag(base)
    b = np.asarray(
        [
            [int(t) for t in z[4:8]]
            for z in (
                l.split() for l in Path(base + ".batch.tsv").read_text().splitlines()
            )
            if z[1] == "0"
        ]
    )
    count, raw = checkpoints(log)
    assert len(b) == count
    (start,) = [
        i
        for i in np.where(b[:, 1] == x[0, 2])[0]
        if np.array_equal(b[i : i + len(x), :3], x[:, 1:4])
    ]
    ix, prompt, device, host = raw.T
    pref = device + host
    fresh = prompt - pref
    small = (ix >= start) & (ix < start + len(x)) & (fresh < 4096)
    rows = np.column_stack([pref, fresh, ix - start, host])[small]
    initial = defaultdict(list)
    for pos, (i, p, work) in rec.items():
        assert work >= 4096
        initial[i].append((p, work, pos))
    # No partial enters this profile. The last launch can leave a partial.
    assert rows[:, 0].sum() + sum(r[1] for r in rec.values()) == x[:, 3].sum()
    remainder = rows[:, 1].sum() + sum(r[2] for r in rec.values()) - x[:, 2].sum()
    # Some pilot windows include isolated one-token passes with no client
    # checkpoint. Require exactly enough to balance all recorded tokens,
    # and only if the final pass reports no unfinished work.
    probes = int(max(0, -remainder))
    if probes:
        assert x[-1, 6] == 0 and probes <= np.sum(
            (x[:, 1] == 1) & (x[:, 2] == 1) & (x[:, 3] == 0)
        )
    assert remainder <= x[-1, 6]
    print(
        "observed rows, large starts, short starts, fresh balance at end",
        int(x[:, 1].sum()),
        len(rec),
        len(rows),
        int(remainder),
        flush=True,
    )
    return x, initial, rows, probes


def solve(x, starts, short, probes, early, late, stride, cap_pending):
    """Return all per-step row tuples on paths consuming every short record.

    The memoization key is the batch number, remaining partial and a mask
    of unused short records. Enumerate short rows in checkpoint order to
    avoid counting permutations of a single batch. Row identities are the
    log position (large) or a negative checkpoint index (short).
    """
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(2 * len(x) + 1000, old))
    rows = [(int(p), int(left), -j - 1) for j, (p, left, t, h) in enumerate(short)]
    hosts = list(map(int, short[:, 3]))
    times = list(map(int, short[:, 2]))
    assert times == sorted(times)
    # A first checkpoint before the final pass is possible on a stride
    # crossing. Without that assumption allow every row to be early.
    deadlines = [
        t + (early if not stride or p // stride != (p + left) // stride else 1)
        for t, (p, left, _) in zip(times, rows)
    ]
    order = sorted(range(len(rows)), key=deadlines.__getitem__)
    due = []
    mask = cursor = 0
    for step in range(len(x)):
        while cursor < len(rows) and deadlines[order[cursor]] < step:
            mask |= 1 << order[cursor]
            cursor += 1
        due.append(mask)
    memo = {}
    assignments = defaultdict(set)

    def choices(step, unused, amount, hit, known, host):
        if amount < 0 or hit < 0 or host > hit + known:
            return
        if amount == 0:
            if hit == 0 and host <= known:
                yield ()
            return
        first = bisect_left(times, step - early)
        stop = bisect_right(times, step + late)
        items = [
            j
            for j in range(first, stop)
            if (unused >> j) & 1
            and rows[j][0] <= hit
            and hosts[j] <= host
            and rows[j][0] - hosts[j] <= hit + known - host
        ]
        by_prefix = defaultdict(list)
        for j in items:
            by_prefix[rows[j][0]].append(j)

        def take(prev, n, left, h):
            if n == 1:
                for j in by_prefix.get(left, ()):
                    if j > prev and 0 <= h - hosts[j] <= known:
                        yield (j,)
                return
            for j in items:
                if j <= prev or hosts[j] > h or rows[j][0] > left:
                    continue
                for rest in take(j, n - 1, left - rows[j][0], h - hosts[j]):
                    yield (j,) + rest

        yield from take(-1, amount, hit, host)

    def walk(step, partial, unused, missing):
        if step == len(x):
            return unused == 0 and missing == 0
        if unused & due[step]:
            return False
        key = (step, partial, unused, missing)
        if key in memo:
            return memo[key]
        seq, scheduled, hit, host, _, pending = map(int, x[step, 1:7])
        fixed = starts.get(step, [])
        known = sum(v[0] for v in fixed)
        count = seq - int(partial is not None) - len(fixed)
        valid = False
        if (
            missing
            and partial is None
            and not fixed
            and seq == scheduled == 1
            and hit == host == pending == 0
        ) and walk(step + 1, None, unused, missing - 1):
            valid = True
            assignments[step].add(((0, 1, 0),))
        for group in choices(step, unused, count, hit - known, known, host):
            live = ([partial] if partial else []) + fixed + [rows[j] for j in group]
            after = sum(v[1] for v in live) - scheduled
            if after < 0 or (cap_pending and after > pending):
                continue
            tail = unused
            for j in group:
                tail ^= 1 << j
            for pos in range(len(live)) if after else [None]:
                new = None
                if after:
                    prefix, work, who = live[pos]
                    chunk = work - after
                    if chunk <= 0 or chunk % 256:
                        continue
                    new = (prefix + chunk, after, who)
                if walk(step + 1, new, tail, missing):
                    valid = True
                    # Only complete solutions can place a row in this set.
                    assignments[step].add(
                        tuple(
                            (p, w - (after if j == pos else 0), r)
                            for j, (p, w, r) in enumerate(live)
                        )
                    )
        memo[key] = valid
        return valid

    try:
        assert walk(0, None, (1 << len(rows)) - 1, probes)
        assert len(assignments) == len(x)
        print(
            "checkpoints early, late, stride, pending bound, states",
            early,
            late,
            stride,
            cap_pending,
            len(memo),
            flush=True,
        )
    finally:
        memo.clear()
        sys.setrecursionlimit(old)
    return assignments


def validate_repeats(base, x, options):
    """Use last-chunk PP0 diagnostics withheld when assigning rows."""
    from bisect import bisect_right

    from ppstep_lib import fwd_list, load_runs
    from trip29 import ORDER

    launches = [f[0] for f in fwd_list(load_runs(base + ".runs.tsv")[ORDER[0]])]
    first = launches.index(x[0, 0])
    launches = launches[first : first + len(x)]
    seen = {}
    counts = [0, 0, 0, 0]
    for line in Path(base + ".recomp.tsv").read_text().splitlines():
        fields = line.split()
        if int(fields[2]) != 0:
            continue
        i = bisect_right(launches, float(fields[3]))
        if i == 0 or i >= len(x):
            continue
        rid = fields[4]
        if rid not in seen:
            seen[rid] = int(fields[0])
            continue
        previous = seen[rid]
        p, n = int(fields[6]), int(fields[7])
        counts[0] += 1
        matches = [(p, n, previous) in batch for batch in options[i]]
        counts[1] += int(any(matches))
        counts[2] += int(all(matches))
        counts[3] += int(
            all(
                any(tag == previous and prefix == p for prefix, _, tag in batch)
                for batch in options[i]
            )
        )
    print(
        "held-out repeated diagnostics, complete match in any/all assignments, prefix in all",
        *counts,
    )


def resolve(base, log):
    x, starts, short, probes = inputs(base, log)
    broad = solve(x, starts, short, probes, 20, 72, 0, True)
    alternate = solve(x, starts, short, probes, 24, 96, 131072, False)
    for i, options in alternate.items():
        broad[i].update(options)
    prefix = np.full(len(x), -1, dtype=np.int64)
    identity = np.zeros(len(x), dtype=np.int64)
    for i, options in broad.items():
        if x[i, 1] != 1:
            continue
        prefixes = {batch[0][0] for batch in options}
        tags = {batch[0][2] for batch in options}
        if len(prefixes) == 1:
            prefix[i] = prefixes.pop()
        if len(tags) == 1:
            identity[i] = tags.pop()
    validate_repeats(base, x, broad)
    return x, prefix, identity, broad


def report(x, prefix, identity, options, ladder, slope):
    solo = x[:, 1] == 1
    tokens = x[:, 2]
    actual = x[:, 10]
    predicted = np.array(ladder)[
        np.ceil(tokens / 1024).astype(int) - 1
    ] + slope * tokens * (prefix + tokens / 2)
    fixed = solo & (prefix >= 0)
    print(
        "solo, unique prefix, unique owner",
        solo.sum(),
        fixed.sum(),
        (solo & (identity != 0)).sum(),
    )
    print(
        "known single time correlation",
        np.corrcoef(predicted[fixed], actual[fixed])[0, 1],
    )
    q = x[:, 5]
    pending = x[:, 6]
    for label, test in [
        ("queued high", (q > 0) & (pending >= 65536)),
        ("low", pending < 65536),
        ("remaining", (q == 0) & (pending >= 65536)),
    ]:
        group = solo & (tokens == 2048) & test
        ok = group & fixed
        deep = ok & (prefix >= 524288)
        print(
            label,
            "count, usable, deep, seconds, deep seconds",
            group.sum(),
            ok.sum(),
            deep.sum(),
            round(actual[ok].sum() / 1000, 3),
            round(actual[deep].sum() / 1000, 3),
        )
        if ok.any():
            print(
                "median prefix, measured, predicted, absolute error",
                *(
                    round(float(np.median(v[ok])), 4)
                    for v in (prefix, actual, predicted, abs(actual - predicted))
                ),
            )
    # PP0 model over mixed batches when all placements agree on the pair count.
    pairs = np.zeros(len(x))
    for step, variants in options.items():
        vals = {sum(n * p + n * n / 2 for p, n, _ in batch) for batch in variants}
        if len(vals) == 1:
            pairs[step] = vals.pop()
    mask = pairs > 0
    fit = np.array(ladder)[np.ceil(tokens / 1024).astype(int) - 1] + slope * pairs
    print(
        "invariant attention work, observed s, model s, attention term s, correlation",
        mask.sum(),
        *(
            round(v, 4)
            for v in (
                actual[mask].sum() / 1000,
                fit[mask].sum() / 1000,
                slope * pairs.sum() / 1000,
                np.corrcoef(fit[mask], actual[mask])[0, 1],
            )
        ),
    )


def model(log):
    with gzip.open(log, "rt", errors="ignore") as src:
        line = next(l for l in src if "TPU pipeline chunks: linear ms per bucket" in l)
    ladder = [
        float(v)
        for v in re.findall(
            r"\d+: ([\d.]+)", line.split("linear ms per bucket {")[1].split("}")[0]
        )
    ]
    slope = float(line.split("attention ")[1].split()[0])
    assert len(ladder) == 8 and slope > 0
    return ladder, slope


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("log", type=Path)
    args = p.parse_args()
    report(*resolve("ewave29/" + args.run, args.log), *model(args.log))
