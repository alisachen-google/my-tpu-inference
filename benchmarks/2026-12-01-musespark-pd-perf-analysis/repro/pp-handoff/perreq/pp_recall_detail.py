"""Per-hop times from one complete selected PP pod and the same cohort as
pp_recall_slots. The optional output from records is not persisted here.
All timings include host log delay and do not isolate accelerator work.
"""

import csv
import sys
from pathlib import Path

import numpy as np

from pp_recall_clock import EVENTS, records
from pp_recall_slots import match

LABELS = (
    "offer_visible",
    "visible_eval",
    "eval_decision",
    "decision_landed",
    "landed_done",
    "done_boot",
    "boot_first",
    "first_final",
    "final_token",
)


def measure(data, x, a, cuts):
    by_time = {}
    for events in data.values():
        if len(events.get("admit", ())) != 1:
            continue
        ts = events["admit"][0][0]
        by_time[ts] = None if ts in by_time else events
    values = []
    for i in np.flatnonzero(cuts[:, 0] > 0):
        row = by_time.get(x[i, 4])
        if not row or not all(len(row.get(k, ())) == 1 for k in EVENTS):
            continue
        if int(row["admit"][0][1]["prompt"]) != x[i, 7]:
            continue
        if not all(
            row[k][0][0] == t
            for k, t in (
                ("recall_decision", cuts[i, 0]),
                ("recall_done", cuts[i, 1]),
                ("bootstrap", x[i, 3]),
            )
        ):
            continue
        ts = [x[i, 2], *(row[k][0][0] for k in EVENTS[:-1]), a[i, 2], a[i, 5], x[i, 5]]
        times = np.diff(ts)
        if len(times) != len(LABELS) or min(times) < 0:
            continue
        values.append([*times, cuts[i, 5]])
    if not values:
        raise ValueError("No complete matched rows")
    for k, v in zip((*LABELS, "ask_landed_timer"), np.array(values).T):
        yield dict(
            phase=k,
            n=len(v),
            mean=round(float(v.mean()), 6),
            p50=round(float(np.median(v)), 6),
            p90=round(float(np.quantile(v, 0.9)), 6),
            p99=round(float(np.quantile(v, 0.99)), 6),
            total_s=round(float(v.sum()), 6),
        )


if __name__ == "__main__":
    n = sys.argv[1]
    pod, compact, clock, track = map(Path, sys.argv[2:])
    x, a, g, c = match(n, compact, clock, track)
    w = None
    for item in measure(records(pod), x, a, c):
        row = dict(run=n, **item)
        if w is None:
            w = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            w.writeheader()
        w.writerow(row)
