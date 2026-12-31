"""Observable upper bounds on extending a previous prompt using D-generated KV.

Read client lengths, the router join and explicit D FULL holds. At most
the positions between a previous prompt end and the smaller of the
previous committed page boundary and current hold can come from that
turn's generation. Even those positions could have come from a different
branch. The estimate does not look at token contents. No request IDs
leave this process. Optional anonymous checkpoint rows are for CPU replay.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from reload53 import analyze


@dataclass
class Row:
    start: int
    end: int
    dest: str
    session: str
    prompt: int
    out: int
    hold: int
    cached: int


def align(n, page):
    return n // page * page


def eligible(prev, cur, page=256, window=2047, last=1):
    """An optimistic amount for the immediately preceding turn only."""
    p = prev.prompt
    additional = max(0, prev.out - last)
    before_window = max(0, align(p + additional, page) - p)
    cap = align(max(0, cur.prompt - window), page)
    useful = min(before_window, max(0, cap - p))
    observed = min(useful, max(0, cur.hold - p))
    assert 0 <= observed <= useful <= before_window <= additional
    return Counter(
        previous_generated=additional,
        page_eligible=before_window,
        window_eligible=useful,
        observed_span=observed,
        possible=int(useful > 0),
        positive=int(observed > 0),
        potential_pages=max(0, min(cap, align(p + additional, page)) - align(p, page))
        // page,
        covered_pages=max(
            0, min(cur.hold, align(p + additional, page)) - align(p, page)
        )
        // page,
    )


def rows(client, records, mapping, page, window):
    seen = set()
    with client.open() as f:
        for line in f:
            obj = json.loads(line)
            d = obj["metadata"]
            if d["benchmark_phase"] != "profiling" or d.get("was_cancelled"):
                continue
            start = d["request_start_ns"]
            route = mapping.get(start / 1e9)

            def val(k, obj=obj):
                return int((obj["metrics"].get(k) or {}).get("value") or 0)

            p = val("usage_prompt_tokens") or val("input_sequence_length")
            o = val("output_sequence_length")
            assert p > 0 and o > 0
            if not route:
                yield Row(
                    start, d["request_end_ns"], "", d["x_correlation_id"], p, o, 0, 0
                )
                continue
            room = str(route["room"])
            assert room not in seen
            seen.add(room)
            h = 0
            if room in records:
                _, _, h, rcv = records[room]
                assert p <= h + page * rcv < p + page
            assert h % page == 0 and 0 <= h <= align(max(0, p - window), page)
            yield Row(
                start,
                d["request_end_ns"],
                route["decision"],
                d["x_correlation_id"],
                p,
                o,
                h,
                val("usage_prompt_cache_read_tokens"),
            )


def aggregate(items, page=256, window=2047):
    previous = {}
    history = {}
    groups = {
        key: Counter()
        for key in (
            "same",
            "same_hit",
            "same_miss",
            "switch",
            "unknown",
            "all",
            "same_allout",
        )
    }
    samples = {}
    for original, r in sorted(enumerate(items), key=lambda x: x[1].start):
        prev = previous.get(r.session)
        previous[r.session] = r
        boundaries = history.pop(r.session, set())
        if not r.dest:
            continue
        known = prev and prev.dest and prev.end <= r.start
        label = ("same" if r.dest == prev.dest else "switch") if known else "unknown"
        have = r.hold
        f = align(r.prompt, page)
        g = align(r.prompt + r.out - 1, page)
        cap = align(max(0, r.prompt - window), page)
        inc = Counter(
            n=1,
            held=have,
            nonzero=int(have > 0),
            at_cap=int(0 < have == cap),
            incoming=(r.prompt + page - 1) // page * page - have,
        )
        if known:
            inc += eligible(prev, r, page, window)
            inc.update(
                dict(
                    beyond_prompt=int(have > prev.prompt),
                    beyond_committed=int(have > prev.prompt + prev.out - 1),
                    window_before_prompt=int(cap <= prev.prompt),
                    client_crossed=int(r.cached > prev.prompt),
                    prompt_grows=int(r.prompt > prev.prompt),
                    at_cap_otherwise_eligible=int(
                        0 < have == cap and have > prev.prompt
                    ),
                )
            )
        groups[label] += inc
        groups["all"] += inc
        if label == "same":
            stats = eligible(prev, r, page, window, 0)
            groups["same_allout"] += stats
            groups["same_hit" if have else "same_miss"] += inc
        # Sensitivity only. Retain earlier full-page cuts on the presumed
        # common path up to this request's logged hold. A destination change,
        # an overlapping request or an unobserved route clears the estimate.
        cuts = sorted(v for v in boundaries if 0 < v < have) if label == "same" else []
        history[r.session] = {
            *cuts,
            have,
            f,
            g,
            cap,
            align(max(0, r.prompt + r.out - 1 - window), page),
        }
        samples[original] = [r.prompt, r.out, have, cuts]
    return groups, [samples[i] for i in sorted(samples)]


def main(a):
    all_groups = {}
    for i, name in enumerate(a.names):
        _, client, holds, mapping = analyze(name, a.scratch, a.events)
        groups, samples = aggregate(
            rows(client, holds, mapping, a.page, a.window), a.page, a.window
        )
        for k, v in groups.items():
            all_groups.setdefault(k, Counter()).update(v)
        depth = [len(cuts) + 1 for p, o, h, cuts in samples if h]
        print(
            name,
            len(samples),
            "cut model for holds P50/75/90/95/99/max",
            np.percentile(depth, [50, 75, 90, 95, 99, 100]).round(2).tolist(),
            flush=True,
        )
        print(json.dumps(groups), flush=True)
        if a.out:
            take = np.random.default_rng(a.seed + i).choice(
                len(samples), size=a.count, replace=False
            )
            path = a.out / (name + ".anon95.json")
            path.write_text(json.dumps([samples[i] for i in take]))
    print("all")
    print(json.dumps(all_groups))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch", type=Path)
    p.add_argument("events", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--out", type=Path)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--seed", type=int, default=3193)
    p.add_argument("--window", type=int, default=2047)
    p.add_argument("--page", type=int, default=256)
    main(p.parse_args())
