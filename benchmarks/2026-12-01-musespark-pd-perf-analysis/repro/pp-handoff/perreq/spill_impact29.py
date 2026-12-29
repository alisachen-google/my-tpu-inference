"""Compare observed MiniLB placements for identical turns.

For each run supplied by name find <name>.r28 and
ex29-final-events/<name>/router.log under the path given as first argument.
Use complete non-overlapping sessions. Include warmup only as prior history.
Use separate logs as repeated observations. Natural variation in affinity
does not identify the causal effect of changing a policy. Print aggregates
only. Always compare against the matched number of fresh tokens in total.
"""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
import sys

from turn_eviction import routes, prior_rows
from paired_recency import history


def arm(base, name):
    profile = base / (name + ".r28")
    mapping = routes(profile, base / "ex29-final-events" / name / "router.log")
    turns, prior = history(profile)
    reqs = prior_rows(profile)
    rows = {}
    for k, (prev, age) in prior.items():
        if prev not in reqs:
            continue
        r = turns[k]
        before = mapping.get(reqs[prev].start)
        cur = mapping.get(r.start)
        if not cur or not before:
            continue
        loads = dict(cur["sampled_references"])
        pin = before["decision"]
        if pin not in loads or len(loads) < 2:
            continue
        moved = pin != cur["decision"]
        diff = loads[pin] - min(v for d, v in loads.items() if d != pin)
        group = (prev, k, r.output, age >= 120)
        assert group not in rows
        rows[group] = (moved, r, age, diff, cur.get("rejection"))
    old = [r for (prior, k, out, old), (m, r, *_) in rows.items() if old and m]
    print(
        name,
        len(rows),
        len(turns),
        sum(r.new for r in turns.values()),
        sum(m for m, *_ in rows.values()),
        len(old),
        sum(r.new for r in old),
        sum(r.new > 65536 for r in old),
    )
    return rows


def compare(base, names):
    print("arm joined total fresh moves older_moves older_fresh older_large")
    pool = defaultdict(list)
    for name in names:
        for k, v in arm(base, name).items():
            pool[k].append(v)
    reasons = Counter()
    matches = []
    for k, values in pool.items():
        stay = [v for v in values if not v[0]]
        move = [v for v in values if v[0]]
        if not stay or not move:
            continue
        for _, r, age, diff, why in move:
            reasons[why] += 1
            candidates = [v for v in stay if abs(v[1].prompt - r.prompt) <= 256]
            if not candidates:
                continue
            _, s, b, _d, _why = min(candidates, key=lambda v: abs(v[2] - age))
            matches.append((k, age, b, diff, r, s))
    print("reasons", dict(reasons))
    print(
        "group matched_moves unique_turns mean_gap_s_both mean_fresh_both mean_ttft_s_both sum_excess_fresh count_excess_64k count_avoided_64k median_delta_load"
    )
    for label, obs in [
        ("all", matches),
        ("recent", [x for x in matches if not x[0][-1]]),
        ("old", [x for x in matches if x[0][-1]]),
        ("old_close", [x for x in matches if x[0][-1] and abs(x[1] - x[2]) <= 30]),
        ("old_delta_lt_1m", [x for x in matches if x[0][-1] and x[3] < 1e6]),
    ]:
        if not obs:
            continue
        deltas = [r.new - s.new for *_, r, s in obs]
        print(
            label,
            len(obs),
            len(set(v[0] for v in obs)),
            *[round(mean(x[i] for x in obs), 2) for i in (1, 2)],
            *[
                round(mean(getattr(x[i], k) for x in obs), 2)
                for k in ("new", "ttft")
                for i in (4, 5)
            ],
            sum(deltas),
            sum(d > 65536 for d in deltas),
            sum(d < -65536 for d in deltas),
            round(median(x[3] for x in obs)),
        )


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit("usage: spill_impact29.py DATA_DIR RUN_A RUN_B ...")
    compare(Path(sys.argv[1]), sys.argv[2:])
