"""Relate PP8 stage-0 gaps to KV pressure. Usage as for stagewait.py.

Matches are restricted to contiguous, order-preserving spans across all stages.
Occupancy is the average of batch reports in the UTC second containing the
start of the gap. The denominators below are launches, not seconds. A gap may
extend into a different second, so do not infer causal effects from these bins.
"""

import collections
import contextlib
import gzip
import io
import re
import runpy
import statistics as st
from pathlib import Path


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        g = runpy.run_path(str(Path(__file__).with_name("stagewait.py")))
    order, idx, prev, al = (g[name] for name in ("ORDER", "idx", "prev", "al"))
    first, last = order[0], order[-1]
    total = sum(g["A"] <= x[0] for _, x in g["src"])
    occupancy = collections.defaultdict(list)
    patt = re.compile(rb"full token usage: ([0-9.]+).*?#queue-req: (\d+)")
    with gzip.open(g["f"], "rb") as stream:
        for line in stream:
            if b"Prefill batch" not in line or b" PP0 " not in line[:45]:
                continue
            second = int(g["sec"](line[12:20].decode()))
            if g["A"] <= second <= g["B"] and (m := patt.search(line)):
                occupancy[second].append((float(m[1]), int(m[2])))

    def service(k):
        start, end, _ = al[first][k]
        return end - max(prev[first][k], start)

    cases = collections.defaultdict(list)
    skipped = collections.Counter()
    for k in g["R"]:
        # Check the 10 preceding launches plus the one that closes the interval.
        if any(
            k - 10 not in idx[d]
            or idx[d][k] - idx[d][k - 10] != 10
            or any(k - i not in idx[d] for i in range(1, 10))
            for d in order
        ):
            skipped["break"] += 1
            continue
        start = prev[first][k]
        if start < g["A"] or al[last][k - 10][1] > start:
            skipped["edge_or_unbounded_depth"] += 1
            continue
        launch = al[first][k][0]
        gap = max(0.0, launch - start)
        depth = sum(al[last][k - i][1] > start for i in range(1, 10))
        if depth > 8:
            skipped["depth>8"] += 1
            continue
        wait = max(0.0, al[last][k - 8][1] - start) if depth == 8 else 0.0
        tail = min(wait, gap)
        slow = service(k - 8) >= 1.5 * st.mean(service(k - i) for i in range(1, 8))
        row = (
            gap,
            depth == 8 and gap > 0,
            gap if depth == 8 else 0.0,
            tail,
            tail if slow else 0.0,
            wait > gap + 1e-5,
        )
        cases["all"].append(row)
        samples = occupancy.get(int(start))
        if not samples:
            cases["unknown"].append(row)
            continue
        locked, q = (st.mean(x) for x in zip(*samples))
        group = (
            "queue<5"
            if q < 5
            else "low"
            if locked < 0.6
            else "60-80"
            if locked < 0.8
            else "80-90"
            if locked < 0.9
            else "90+"
        )
        cases[group].append(row)
    print("P0", total, "matched", len(g["R"]), "excluded", dict(skipped))
    print(
        "KV | launches | gap_s | gaps_at_8 | gap8_s | tail8_s | slow_tail_s | before_tail | tail_ms_per_launch"
    )
    for name in ["all", "unknown", "queue<5", "low", "60-80", "80-90", "90+"]:
        if rows := cases[name]:
            sums = [sum(z) for z in zip(*rows)]
            print(
                name,
                len(rows),
                *(round(v, 3) for v in sums),
                round(1000 * sums[3] / len(rows), 2),
                sep=" | ",
            )


if __name__ == "__main__":
    main()
