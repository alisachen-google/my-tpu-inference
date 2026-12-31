"""Measure overlap of client streams with execution and scheduling intervals.

Run from the experiment directory. Supply the parent of NAME/router.log and
the directory with the rank29 / pjrt29 / tgt29 files from rank_cycle29 and
pjrt_submission29. All times must refer to the same UTC day. The assignment
is to a worker, not to individual tokens in its batch. Exclude truncated
cycles and steps over --max-ms, leaving that time in residual. Intervals
include other streams and network timing. Attribution is descriptive.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from curve_tail30 import overlap
from pjrt_submission29 import normalized
from target_mix import extract, p90
from turn_eviction import routes


def named_decoders(choices):
    """Map a single slice or a set of two-host slices in role order.

    Only use the endpoint fallback when worker positions cover every decoder,
    with 0-0 reserved for prefill. Mixed layouts are ambiguous without room IDs.
    """
    from urllib.parse import urlsplit

    positions = {}
    jobs = set()
    for decision in choices:
        u = urlsplit(decision)
        match = re.fullmatch(
            r"([a-z0-9-]+)-sglang-server-([0-9]+)-([0-9]+)\.\1", u.hostname or ""
        )
        if not (
            match
            and u.scheme in {"http", "https"}
            and u.port
            and u.username is None
            and u.path in ("", "/")
            and not u.query
            and not u.fragment
        ):
            raise ValueError("Expected an unambiguous decoder endpoint")
        jobs.add(match[1])
        group, host = int(match[2]), int(match[3])
        if str(group) != match[2] or str(host) != match[3]:
            raise ValueError("Expected canonical worker indices")
        positions[decision] = (group, host)
    if any(g for g, _ in positions.values()) and any(
        h > 1 for _, h in positions.values()
    ):
        raise ValueError("Cannot mix single-slice and two-host worker indices")
    mapping = {key: 2 * g + h - 1 for key, (g, h) in positions.items()}
    if (
        len(jobs) != 1
        or len(mapping) not in (1, 2, 3)
        or set(mapping.values()) != set(range(len(mapping)))
    ):
        raise ValueError("Incomplete, mixed or duplicate decoder set")
    return mapping


def route_index(folder):
    d_by_room = defaultdict(set)
    for path in folder.glob("*-decode-*-*.part"):
        role = int(path.name.split("-decode-")[1].split("-")[0])
        with path.open(errors="replace") as f:
            for line in f:
                if "ev=store_offer " not in line or "[dram-offload-trace]" not in line:
                    continue
                m = re.search(r"\broom=(\S+)", line)
                if m:
                    key = m[1]
                    d_by_room[key].add(role)
    dec = {}
    counts = Counter()
    selected = Counter()
    with (folder / "router.log").open(errors="replace") as f:
        for line in f:
            if '"pool":"decode"' in line and '{"room"' in line:
                ev = json.JSONDecoder().raw_decode(line[line.index('{"room"') :])[0]
                selected[ev["decision"]] += 1
                location = d_by_room.get(str(ev["room"]))
                if location:
                    (d,) = location
                    assert dec.setdefault(ev["decision"], d) == d
                    counts[d] += 1
    if not d_by_room:
        dec = named_decoders(selected)
        assert min(selected.values()) >= 100
        print(
            "decoder endpoints by role",
            sorted((dec[k], v) for k, v in selected.items()),
        )
        return dec
    assert set(dec) == set(selected) and min(counts.values()) >= 100
    assert set(dec.values()) == set(range(len(dec)))
    print("matched route to store offers by D", sorted(counts.items()))
    return dec


LABELS = (
    "target",
    "before_draft",
    "scheduling_draft",
    "submitted_draft",
    "draft",
    "before_target",
    "scheduling_target",
    "submitted_target",
)


def boundary(stub, max_ms):
    tr, sd, fd, k, st, ft, u, ok = normalized(str(stub))
    i = np.flatnonzero(ok[:-1] & ok[1:])
    j = i + 1
    a, b = tr[i, :, 2].max(1), tr[i, :, 3].max(1)
    c, d, e = tr[j, :, 0].max(1), tr[j, :, 1].max(1), tr[j, :, 2].max(1)
    ds = np.clip(sd[j].max(1), b, c)
    df = np.clip(fd[j].max(1), b, c)
    ts = np.clip(st[j].max(1), d, e)
    tf = np.clip(ft[j].max(1), d, e)
    cuts = np.stack([a, b, ds, df, c, d, ts, tf, e], axis=1)
    assert np.all(np.diff(cuts, axis=1) >= 0) and np.all(a[1:] >= e[:-1])
    use = (e > a) & (e - a <= max_ms * 1000)
    print("cycles retained", int(use.sum()), "of", len(use))
    return cuts[use]


def cumulative(left, right, edges):
    assert np.all(left <= right) and np.all(left[1:] >= right[:-1])
    complete = np.concatenate(([0], np.cumsum(right - left)))
    index = np.searchsorted(right, edges, side="right")
    next_left = np.concatenate((left, [np.inf]))
    return complete[index] + np.maximum(edges - next_left[index], 0)


def measure(table, cuts, origin):
    entries = list(table.values())
    ends = (np.array([q.end for q in entries]) - origin) * 1e6
    starts = (np.array([q.start + q.ttft for q in entries]) - origin) * 1e6
    assert np.all(ends > starts)
    edges = np.stack([starts, ends])
    area = np.stack(
        [
            np.diff(cumulative(left, right, edges), axis=0)[0]
            for left, right in zip(cuts.T, cuts.T[1:])
        ],
        axis=1,
    )
    assert area.shape[1] == len(LABELS)
    ns = np.diff(np.searchsorted(cuts[:, 0], edges), axis=0)[0]
    assert (area >= -0.1).all() and (area.sum(1) <= ends - starts + 0.1).all()
    return area / (ends - starts)[:, None], ns


def sample(name, ev, cache, max_ms, al, *, timed_routes=False):
    profile = Path("perreq", name + ".jsonl")
    turns, omit = extract(profile)
    if omit:
        raise ValueError(omit)
    client = json.loads(Path("stall", name + ".digest.json").read_text())
    assert client.get("output_error", 0) == 0
    assert abs(p90(list(turns.values())) - client["p90"]) < 0.011
    midnight = min(q.start for q in turns.values()) // 86400 * 86400
    assert max(q.end for q in turns.values()) <= midnight + 86400
    by_d = defaultdict(dict)
    from pp_route_bracket import bounded_routes

    resolver = bounded_routes if timed_routes else routes
    mapping = resolver(profile, ev / name / "router.log")
    names = route_index(ev / name)
    for i, q in enumerate(turns.values()):
        item = mapping.get(q.start)
        if item:
            by_d[names[item["decision"]]][i] = q
    rows = []
    for worker, table in sorted(by_d.items()):
        occ = overlap(table)
        tracks = boundary(
            cache / (name + (".decode" if worker == 0 else f".decode{worker + 1}")),
            max_ms,
        )
        rated = {i: q for i, q in table.items() if i in occ and q.rate > 0}
        frac, count = measure(rated, tracks, midnight)
        for (i, q), shares, num in zip(rated.items(), frac, count, strict=True):
            rows.append(
                [
                    q.rate,
                    q.output,
                    worker,
                    occ[i][1],
                    q.prompt,
                    num * al / max(1, q.output - 1),
                    q.rate * q.generation / max(1, q.output - 1),
                    *shares,
                ]
            )
    print("rated", sum(q.rate > 0 for q in turns.values()), "matched", len(rows))
    return np.array(rows), turns


def sensitivity(a, turns, target):
    """Shrink a recorded interval, holding all else including untrusted rates fixed."""
    untrusted = Counter(q.rate for q in turns.values() if q.rate > 0)
    untrusted.subtract(a[:, 0])
    assert all(count >= 0 for count in untrusted.values())
    fixed = list(untrusted.elements())

    def eval_change(fraction, share):
        new = a[:, 0] / (1 - fraction * share * a[:, 6])
        return float(np.quantile(np.r_[new, fixed], 0.1))

    pieces = {
        "transitions": a[:, [8, 9, 10, 12, 13, 14]].sum(1),
        "target": a[:, 7],
        "draft": a[:, 11],
    }
    for name, share in pieces.items():
        trials = (
            [0, 0.25, 0.5, 0.75, 1]
            if name == "transitions"
            else [0, 0.05, 0.1, 0.15, 0.20]
        )
        print(
            "sensitivity",
            name,
            "%",
            [int(x * 100) for x in trials],
            "P90",
            [round(eval_change(f, share), 2) for f in trials],
        )
        low, high = 0.0, 0.50 if name != "transitions" else 1.0
        if eval_change(0, share) >= target or eval_change(high, share) < target:
            continue
        for _ in range(20):
            mid = (low + high) / 2
            if eval_change(mid, share) >= target:
                high = mid
            else:
                low = mid
        print("needed reduction with all else fixed", name, round(100 * high, 3))


def strict(data, turns, target, dev=0.05):
    # Two clocks can disagree on the beginning of a buffered client reply.
    # Exclude disagreement in either rate or implied count of decode steps.
    complete = (data[:, 1] >= 128) & (data[:, 7:].sum(1) >= 0.95)
    valid = (np.abs(data[:, 5] - 1) <= dev) & (np.abs(data[:, 6] - 1) < 0.01)
    a = data[complete & valid]
    measured = sum(q.rate > 0 for q in turns.values())
    # Inclusive tenth percentile interpolates at (N-1)/10, with indices
    # starting at zero. More misses than this ceiling make success impossible.
    limit = (measured - 1 + 9) // 10
    if dev == 0.05:
        sensitivity(a, turns, target)
    cut = p90(list(turns.values()))
    bad = a[a[:, 0] < target]
    print("strict", dev, "n", len(a), "below", len(bad), "allowed at most", limit)
    if not len(bad):
        return
    for label, part in [("under target", bad), ("slowest decile", a[a[:, 0] <= cut])]:
        if not len(part):
            continue
        means = part[:, 7:].mean(axis=0)
        print(
            label,
            len(part),
            "mean rows",
            round(float(part[:, 3].mean()), 3),
            "target, draft, transition, uncovered %",
            np.round(
                100
                * np.array(
                    [
                        means[0],
                        means[4],
                        means.sum() - means[0] - means[4],
                        1 - means.sum(),
                    ]
                ),
                3,
            ),
        )
    # Express seconds in units of the client's reported generation time.
    # The multiplier is rate * measured_span / (output_tokens - 1).
    # Drop every unaligned span, even give untrusted turns unlimited speed.
    kept = (bad[:, 7] + bad[:, 11]) * bad[:, 6]
    verify = bad[:, 7] * bad[:, 6]
    print(
        "required median span reduction pct",
        round(100 * float(np.median(1 - bad[:, 0] / target)), 3),
    )
    print("remaining misses at 0 / 2 / 5 percent additional time credit")
    for label, frac in [
        ("retain only target + draft", kept),
        ("retain only target", verify),
        ("retain only target at 90% duration + draft", kept - 0.1 * verify),
    ]:
        print(
            label,
            *[
                int(np.count_nonzero(bad[:, 0] < target * frac * (1 - margin)))
                for margin in (0, 0.02, 0.05)
            ],
        )
    print(
        "misses by D",
        *[
            int(((bad[:, 0] < target * kept) & (bad[:, 2] == r)).sum())
            for r in sorted(set(data[:, 2]))
        ],
    )
    print(
        "misses with >=6.5 streams per D",
        *[
            int(
                (
                    (bad[:, 0] < target * kept) & (bad[:, 2] == r) & (bad[:, 3] >= 6.5)
                ).sum()
            )
            for r in sorted(set(data[:, 2]))
        ],
    )
    if len(bad) > limit and np.all(verify > 0):
        # A necessary condition for reaching the percentile when all measured
        # target programs shrink by one common fraction, keeping draft fixed.
        required = np.sort((kept - bad[:, 0] / target) / verify)[::-1][limit]
        print(
            "necessary target reduction pct", round(100 * max(0.0, float(required)), 3)
        )
    if len(a) > limit and np.all((a[:, 7] + a[:, 11]) > 0):
        hyp = a[:, 0] / ((a[:, 7] + a[:, 11]) * a[:, 6])
        lo, rem = divmod(measured - 1, 10)
        observed = np.sort(hyp)
        q = (observed[lo] * (10 - rem) + observed[limit] * rem) / 10
        print(
            "fixed target + draft, all other time free, P90 ceiling", round(float(q), 3)
        )


def report(name, ev, cache, max_ms, al, target, *, timed_routes=False):
    data, turns = sample(name, ev, cache, max_ms, al, timed_routes=timed_routes)
    for dev in (0.05, 0.025, 0.10):
        strict(data, turns, target, dev)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("events", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("name")
    p.add_argument("--max-ms", type=int, default=100)
    p.add_argument("--al", type=float, default=3.06)
    p.add_argument("--target", type=float, default=300)
    p.add_argument(
        "--timed-routes",
        action="store_true",
        help="Match each router line uniquely between request start and first token.",
    )
    a = p.parse_args()
    report(
        a.name, a.events, a.cache, a.max_ms, a.al, a.target, timed_routes=a.timed_routes
    )
