"""Fixed-time sensitivity of decode placement.

Hold the observed load samples and the client and allocation times fixed.
Carry a changed pin through sticky turns to the next independent decision.
This does not model feedback or predict serving speed. Use retention53 inputs.
The cap argument counts observed client streams per D, which may differ from
instantaneous execution batch size. Compare the observed and modified arms.
The gate models the default decode_resident_kv settings on the studied jobs.
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from lrumodel29 import replay
from retention53 import CAP, PAGE, tasks
from turn_eviction import routes


def gate(pinned, peer, contribution):
    load = pinned - contribution
    return load >= 1_000_000 and load > peer * 1.25 and load - peer >= 500_000


def reroute(work, choices, weight=0.5, fraction=1.0):
    new = [[], []]
    last = {}
    stats = collections.Counter()
    for task in sorted((t for leg in work for t in leg), key=lambda x: x[0][1]):
        row = task[0]
        worker = row[0]
        item = choices[row[1]]
        key = item["key"]
        before = last.get(key)
        policy = item["policy"]
        dst = worker
        if before:
            prior, dst_last, t0, tokens, t1 = before
            if policy == "sticky" and worker == prior:
                dst = dst_last
            elif (
                policy == "fallback_overloaded"
                and item["rejection"] == "primary:load"
                and worker != prior
            ):
                samples = dict(item["sampled_references"])
                if len(samples) == 2 and item["decision"] in samples:
                    least = samples.pop(item["decision"])
                    home = next(iter(samples.values()))
                    if gate(home, least, 0):
                        cost = min(tokens, row[4]) * 2 ** (-(row[1] - t0) / 180_000_000)
                        stats["load_spills"] += 1
                        if not gate(home, least, weight * cost * fraction):
                            dst = dst_last
                            stats["held"] += 1
                            stats["recent"] += int(0 <= row[1] - t1 <= 30e6)
                            stats["candidate_pages"] += row[11]
            stats["moves"] += int(worker != prior)
            stats["replayed_moves"] += int(dst != dst_last)
        last[key] = worker, dst, row[1], row[4], row[3]
        new[dst].append(((dst, *row[1:]), *task[1:]))
        stats["changed"] += int(worker != dst)
    return new, dict(stats)


def pressure(groups, cap):
    # Count first-token to client-finish intervals above the supplied limit. A changed assignment
    # can make the original timings impossible.
    extra = 0.0
    peak = 0
    for group in groups:
        changes = []
        for r, *_ in group:
            if r[2] < r[3]:
                changes.extend([(r[2], 1), (r[3], -1)])
        live = 0
        previous = 0
        for t, d in sorted(changes):
            extra += max(live - cap, 0) * (t - previous) * 1e-6
            previous = t
            live += d
            peak = max(peak, live)
        assert not live
    return dict(excess_row_seconds=round(extra, 2), peak=peak)


def measure(work, cap):
    stats = [replay(g, CAP, 0.5, retain=True) for g in work]
    z = np.concatenate(stats)
    return dict(
        pages=int(z[:, 6].sum()),
        actual=int(z[:, 5].sum()),
        by_d=[int(s[:, 6].sum()) for s in stats],
        overcommit=int(sum(z[:, 7] > CAP // PAGE)),
        **pressure(work, cap),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("cap", type=int)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("events", type=Path)
    args = parser.parse_args()
    work, counts = tasks(args.name, args.scratch, args.events)
    decisions = routes(
        Path("perreq", args.name + ".jsonl"), args.events / args.name / "router.log"
    )
    indexed = {t * 1e6: v for t, v in decisions.items() if v}
    assert len(indexed) == sum(bool(v) for v in decisions.values())
    assert all(
        indexed[t[0][1]]["load_name"] == "decode_resident_kv"
        for leg in work
        for t in leg
    )
    baseline = measure(work, args.cap)
    print(json.dumps(dict(mapping=counts, base=baseline)), flush=True)
    identity, identity_stats = reroute(work, indexed, fraction=0.0)
    assert not identity_stats.get("changed")
    assert measure(identity, args.cap) == baseline
    for fraction in (1.0, 2.0, 10.0):
        alternative, stats = reroute(work, indexed, fraction=fraction)
        print(
            json.dumps(
                dict(fraction=fraction, **stats, model=measure(alternative, args.cap))
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
