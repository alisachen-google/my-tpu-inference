"""Audit a contemporaneous group of PP8 runs at a fixed load per Decode.

Run from the private run directory. Supply one profile name per run, e.g.
ex02-pq12x-1 ex02-pr24x-1 ex02-pk25x-1. Each role uses four physical chips.
For an arrival cohort, include its full output even after the right edge.
For completions, include requests started before the left edge. Neither
cohort represents tokens actually emitted inside the wall clock interval.
"""

import argparse
import csv
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from statistics import mean

from pp_match_cc76 import read
from pp_pilot_windows import stats


def utc(ns):
    return datetime.fromtimestamp(ns / 1e9, timezone.utc).isoformat()


def windows(data, names, horizon):
    starts = [min(t[0] for t in data[n].values()) for n in names]
    lo = max(starts)
    hi = min(starts) + int(horizon * 1e9)
    if hi <= lo:
        raise ValueError("No common measurement interval")
    common = set.intersection(*(set(data[n]) for n in names))
    equal = [
        k
        for k in sorted(common, key=str)
        if len({data[n][k][2:4] for n in names}) == 1
        and all(data[n][k][5] > 0 for n in names)
    ]
    for n in names:
        p, d = map(int, n[7:9])
        chips = 4 * (p + d)
        turns = data[n]
        start = min(z[0] for z in turns.values())
        end = max(z[1] for z in turns.values())
        assert (end - start) / 1e9 > horizon - 1
        relative = []
        for i in range(2):
            a = start + round(i * horizon * 5e8)
            b = start + round((i + 1) * horizon * 5e8)
            relative.append(
                (f"half_{i + 1}", [x for x in turns.values() if a <= x[1] < b], a, b)
            )
        for label, cohort, a, b in [
            *relative,
            ("full", list(turns.values()), start, end),
            ("complete", [x for x in turns.values() if lo <= x[1] < hi], lo, hi),
            ("start", [x for x in turns.values() if lo <= x[0] < hi], lo, hi),
            ("equal_lengths", [turns[k] for k in equal], 0, 0),
        ]:
            if not cohort:
                if label == "equal_lengths":
                    continue
                raise ValueError(f"Empty {label} window")
            sec = (b - a) / 1e9
            result = stats(cohort, sec or 1, chips)
            row = dict(
                comparison=" vs ".join(names),
                name=n,
                window=label,
                chips=chips,
                P=p,
                D=d,
                begin=utc(a) if a else None,
                end=utc(b) if b else None,
                seconds=round(sec, 6) if sec else None,
                mean_input=round(mean(x[2] for x in cohort), 3),
                mean_output=round(mean(x[3] for x in cohort), 3),
                common_turns=len(common),
                equal_lengths=len(equal),
            )
            row.update({k: round(v, 6) for k, v in result.items()})
            if not sec:
                row["total"] = row["output"] = None
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--horizon", type=int, default=1200)
    a = parser.parse_args()
    assert len(set(a.names)) == len(a.names) >= 2
    data = {n: read(Path("perreq", n + ".jsonl")) for n in a.names}
    with a.out.open("w") as f:
        writer = None
        for size in sorted({2, len(a.names)}):
            for names in combinations(a.names, size):
                for row in windows(data, names, a.horizon):
                    if writer is None:
                        writer = csv.DictWriter(
                            f, fieldnames=list(row), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)


if __name__ == "__main__":
    main()
