"""Compare one-rank DFlash time with the portion on the decoder timeline.

Inputs are the same as phase_tail30.py. A stage starts at the latest start
among eight TP ranks and ends at the latest finish. Stages include waits.
Intervals are measured on PJRT tracks and are not MXU busy times.

The sensitivity analysis shortens only the end of selected intervals. It
does not re-batch, predict another workload or imply causality. Keep all
requests outside the strict match in the percentile at their original rate.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from curve_tail30 import overlap
from phase_tail30 import cumulative, route_index
from pjrt_submission29 import normalized
from rank_landing import sec
from target_mix import extract, p90
from turn_eviction import routes


def cycles(tr, valid, lo, hi):
    """Consecutive fully ordered cycles in a common UTC window, in µs."""
    if tr.ndim != 3 or tr.shape[1:] != (8, 6):
        raise ValueError("Need eight TP ranks with six times per step")
    i = np.flatnonzero(valid[:-1] & valid[1:])
    j = i + 1
    a, b = tr[i, :, 2].max(1), tr[i, :, 3].max(1)
    c, d, e = tr[j, :, 0].max(1), tr[j, :, 1].max(1), tr[j, :, 2].max(1)
    if np.any(tr[j, :, 0] > tr[j, :, 1]):
        raise ValueError("Reversed draft interval")
    spans = np.column_stack((a, b, c, d, e))
    if not (np.all(np.diff(spans, axis=1) >= 0) and np.all(a[1:] >= e[:-1])):
        raise ValueError("Unexpected overlap between latest-rank milestones")
    use = (e > a) & (e - a <= 100000) & (a >= lo) & (e <= hi)
    return j[use], spans[use]


def attribution(tr, j, spans, schedule):
    a, b, c, d, e = spans.T
    tc = tr[j, 0, 1] - tr[j, 0, 0]
    window = d - c
    # Exact decomposition of TC0's elapsed time. Its start may precede the
    # prior target's last completion. Clamp to TC0 for non-overlap.
    end = tr[j, 0, 1]
    before = np.clip(b - tr[j, 0, 0], 0, tc)
    shared = np.minimum(end, c) - tr[j, 0, 0] - before
    post = np.maximum(0, end - c)
    assert np.all(before >= 0) and np.all(shared >= 0)
    assert np.array_equal(before + shared + post, tc)
    assert np.all(post <= window)
    submitted = schedule[j].max(1)
    out = {}
    for name, mask in [
        ("all", tc >= 0),
        ("slow0", tc > 4000),
        ("slow8", window > 4000),
        ("either", (tc > 4000) | (window > 4000)),
    ]:
        out[name] = np.array(
            [
                mask.sum(),
                ((tc > 4000) & (window > 4000) & mask).sum(),
                *(
                    x[mask].sum()
                    for x in (
                        tc,
                        before,
                        shared,
                        post,
                        window,
                        np.maximum(window - 1000, 0),
                        b - a,
                        c - b,
                        e - d,
                        e - a,
                    )
                ),
                (mask & (submitted <= b)).sum(),
            ]
        )
    return out


def ranges(spans, tr, j):
    """Distinguish projection on TC0, latest rank and gaps between programs."""
    a, b, c, d, e = spans.T
    slow0 = tr[j, 0, 1] - tr[j, 0, 0] > 4000
    slow8 = d - c > 4000
    cap = np.minimum(c + 1000, d)
    return {
        "covered": (a, e),
        "tc0_slow_cap": (np.where(slow0, cap, d), d),
        "all_slow_cap": (np.where(slow8, cap, d), d),
        "cap_1ms": (cap, d),
        "draft_5pct": (d - 0.05 * (d - c), d),
        "target_5pct": (b - 0.05 * (b - a), b),
        "slow_transition": (np.where(slow0 | slow8, b, c), c),
    }


def evaluate(table, spans, areas, origin, al):
    occ = overlap(table)
    q = [r for i, r in table.items() if r.rate > 0 and i in occ]
    edges = np.array([[r.start + r.ttft, r.end] for r in q]).T
    edges = (edges - origin) * 1e6
    elapsed = np.diff(edges, axis=0)[0]
    assert np.all(elapsed > 0)
    count = np.diff(np.searchsorted(spans[:, 0], edges), axis=0)[0]
    saved = {}
    for name, (left, right) in areas.items():
        duration = np.diff(cumulative(left, right, edges), axis=0)[0]
        assert np.all((duration >= -0.1) & (duration <= elapsed + 0.1))
        saved[name] = duration / elapsed
    rate = np.array([r.rate for r in q])
    output = np.array([r.output for r in q])
    sync = rate * np.array([r.generation for r in q]) / np.maximum(1, output - 1)
    keep = (output >= 128) & (saved["covered"] >= 0.95)
    keep &= (np.abs(count * al / np.maximum(1, output - 1) - 1) <= 0.05) & (
        np.abs(sync - 1) < 0.01
    )
    return rate[keep], {k: (v * sync)[keep] for k, v in saved.items() if k != "covered"}


def report(name, ev, cache, al):
    profile = Path("perreq", name + ".jsonl")
    turns, omit = extract(profile)
    if omit:
        raise ValueError(omit)
    origin = min(r.start for r in turns.values()) // 86400 * 86400
    if max(r.end for r in turns.values()) >= origin + 86400:
        raise ValueError("UTC rollover")
    a, b = map(sec, Path("stall", name + ".collect.txt").read_text().split()[2:5:2])
    if not 0 <= a < b <= 86400:
        raise ValueError("Require a single UTC window")
    by_d = defaultdict(dict)
    mapping = routes(profile, ev / name / "router.log")
    names = route_index(ev / name)
    for i, r in enumerate(turns.values()):
        if (dec := mapping.get(r.start)) is not None:
            by_d[names[dec["decision"]]][i] = r
    metrics = Counter()
    scores = defaultdict(list)
    if set(by_d) != set(names.values()):
        raise ValueError("No client streams for a decoder")
    fixed = Counter(r.rate for r in turns.values() if r.rate > 0)
    base = p90(list(turns.values()))
    for worker, table in sorted(by_d.items()):
        prefix = cache / (name + (".decode" if worker == 0 else f".decode{worker + 1}"))
        tr, _, fd, _, _, _, _, ok = normalized(str(prefix))
        j, spans = cycles(tr, ok, a * 1e6, b * 1e6)
        for key, val in attribution(tr, j, spans, fd).items():
            metrics[key] += val
        rate, saved = evaluate(table, spans, ranges(spans, tr, j), origin, al)
        fixed.subtract(rate)
        scores["measured"].append(rate)
        for key, share in saved.items():
            if not np.all(share < 1):
                raise ValueError("Inconsistent time bases")
            scores[key].append(rate / (1 - share))
    print(
        "set n both tc0_s prior_target_overlap_s before_last_start_s post_s exposed_s excess_over_1ms_s target_s before_d_s before_t_s total_s submitted_by_target_end"
    )
    for key, values in metrics.items():
        print(key, *values[:2], *np.round(values[2:-1] / 1e6, 4), values[-1])
    assert all(x >= 0 for x in fixed.values())
    left = list(fixed.elements())
    for key, entries in scores.items():
        rates = np.concatenate(entries)
        value = float(np.quantile(np.r_[rates, left], 0.1))
        if key == "measured":
            assert abs(value - base) < 1e-6
        print(key, len(rates), len(left), round(value, 4), round(value - base, 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("events", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("name")
    p.add_argument("--al", type=float, required=True)
    args = p.parse_args()
    report(args.name, args.events, args.cache, args.al)
