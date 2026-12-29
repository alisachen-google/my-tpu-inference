"""Link release gaps to actual later requests. Fixed replay is optional.

--refresh simulates a threshold against the original store. See
refresh_replay29.py for environment variables and inputs. Only count extra
offers at misses where the destination held no prefix. Queueing, future
requests, push selection and arrival times are held fixed.
"""

import argparse
from collections import Counter
from pathlib import Path

from miss_ledger29 import BIG, PAGE, analyze
from paired_recency import history
from release_gap29 import measure


def report(label, pairs, gaps, offers):
    v = [(x, diff) for x, diff in pairs if x.matched and not x.seen and x.same]
    print(
        label,
        len(v),
        "cost",
        sum(d for _, d in v),
        "offer",
        dict(Counter(x.offer for x, _ in v)),
    )
    print("  states", dict(Counter(x.n for x, _ in v)))
    print("  open & no nomination", sum(x.n < 4 and not x.proposed for x, _ in v))
    between = [(x, d) for x, d in v if (x.sid, x.before, x.evicted) in gaps]
    print("  during refill delay", len(between), "cost", sum(d for x, d in between))
    print(
        "  earlier D write/later eviction",
        sum(x.later_eviction for x, _ in v),
        "prior offered",
        sum(x.later_eviction and x.offered > 0 for x, _ in v),
    )
    if offers:
        base, alt = offers
        counts = Counter()
        for x, diff in v:
            if x.offer != "not_stored" or x.room not in base or x.room not in alt:
                continue
            counts["included"] += 1
            a, b, c, d = base[x.room]
            if c or d or a > 1 or b > 1:
                continue
            counts["agree"] += 1
            hit = x.q.prompt - x.q.new
            possible = min(alt[x.room][1] * PAGE, x.q.prompt - 1) - max(hit, b * PAGE)
            if possible >= 2048:
                counts["increase"] += 1
                if (x.sid, x.before, x.evicted) in gaps:
                    counts["also_gap"] += 1
                    counts["increment_in_gap"] += possible
                counts["increment"] += possible
                counts["within_delta"] += min(possible, max(diff, 0))
        print("  counterfactual extra addressable offers", dict(counts))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--reference", action="append", default=[])
    p.add_argument(
        "--refresh", type=int, nargs=3, metavar=("PAGES", "WINDOWS", "THRESHOLD")
    )
    args = p.parse_args()
    offers = None
    if args.refresh:
        from leaf_replay import load
        from refresh_replay29 import simulate

        pages, windows, threshold = args.refresh
        assert min(pages, windows, threshold) > 0
        run = load(args.run)
        offers = [simulate(run, pages, windows, t)[1] for t in (0, threshold)]
        assert offers[0].keys() == offers[1].keys()
    gaps = measure(args.run)
    rows = analyze(args.run)
    print("gaps", len(gaps))
    broad = [(x, x.q.new) for x in rows.values() if x.projected >= BIG]
    report("all", broad, gaps, offers)
    report("strict", [(x, d) for x, d in broad if x.strict], gaps, offers)
    for label in args.reference:
        ref, prev = history(Path(label + ".r28"))
        pairs = [
            (x, x.q.new - ref[k].new)
            for k, x in rows.items()
            if k in ref
            and x.q.output == ref[k].output
            and prev.get(k, (None, 0))[0] == x.prev
            and x.projected >= BIG
        ]
        report(label, pairs, gaps, offers)
        report(label + " strict", [(x, d) for x, d in pairs if x.strict], gaps, offers)


if __name__ == "__main__":
    main()
