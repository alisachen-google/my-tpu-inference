"""Break down the time to first token by the chosen decode worker.

Run in the private run directory. The CRI extraction must enrich each event
with the corresponding per-role ordinal of its real worker from the pod name.
Use pp_room_clocks.record on all rotations of the successful attempt.
These host events delimit stages, not isolated transfers or device waits.
"""

import csv
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from pp_route_bracket import bounded_routes
from pp_pilot_windows import events
from pp_room_phases import events as read_rooms, interval, MARKERS
from pp_busy_ranks import edges, queue


def paths(name, router, cri, p, d, tolerance):
    rooms = read_rooms(cri)
    prof = Path("perreq", name + ".jsonl")
    mapped = bounded_routes(prof, router, include_time=True)
    raw = events(prof)
    left, right = [x // 10**6 for x in edges(name)]
    sampling = np.array([queue(name, left, right, i) for i in range(p)])
    global_queue = np.where(sampling.min(0) < 0, -1, sampling.sum(0))
    errors = Counter()
    dest = {}
    used = set()
    rows = []
    for start, end, prompt, out, ttft, _ in raw:
        stamp = start / 1e9
        if stamp not in mapped:
            errors["no_route"] += 1
            continue
        entry = mapped[stamp]
        room = str(entry["room"])
        assert room not in used
        used.add(room)
        v = rooms[room]
        if not all(v.get(k) for k in MARKERS):
            errors["incomplete"] += 1
            continue
        a, b, c = [v[k] for k in MARKERS]
        side = a[2]["ordinal"]
        assert dest.setdefault(entry["decision"], side) == side
        assert 0 <= side < d and b[2]["ordinal"] == c[2]["ordinal"] < p
        if not all(int(z[2]["prompt"]) == prompt for z in (b, c)):
            errors["length"] += 1
            continue
        r = entry["decision_ns"] / 1e9
        delta = interval(stamp, ttft / 1000, [r, a[0], b[0], c[0]], tolerance)
        if delta is None:
            errors["clock"] += 1
            continue
        hbm = int(c[2]["device"])
        host = int(c[2]["host"])
        assert hbm + host <= prompt
        rows.append(
            [
                side,
                global_queue[int(r) - left],
                global_queue[int(stamp + ttft / 1000) - left],
                *delta,
                prompt,
                prompt - hbm - host,
                host,
                out,
                int(b[2]["recalled"]),
                r,
                b[2]["ordinal"],
                b[0],
            ]
        )
    assert len(rows) + sum(errors.values()) == len(raw)
    if not rows:
        raise ValueError("no valid clock paths")
    return np.array(rows), errors, len(raw)


def stats(name, router, cri, p, d, tolerance):
    y, errors, total = paths(name, router, cri, p, d, tolerance)
    for group, mask in [
        ("all", np.ones(len(y), dtype=bool)),
        ("routed_hot", y[:, 1] >= 5),
        ("first_hot", y[:, 2] >= 5),
    ]:
        for j in range(d):
            sub = y[mask & (y[:, 0] == j)]
            if not len(sub):
                continue
            z = dict(
                name=name,
                group=group,
                role="D" + str(j),
                tolerance_ms=tolerance * 1e3,
                total=total,
                usable=len(y),
                missing_route=errors["no_route"],
                missing_clock=errors["incomplete"],
                length=errors["length"],
                inverted=errors["clock"],
                n=len(sub),
            )
            for key, column in zip(
                (
                    "before_route",
                    "route_offer",
                    "offer_bootstrap",
                    "bootstrap_admit",
                    "admit_first",
                    "ttft",
                ),
                [*sub[:, 3:8].T, sub[:, 3:8].sum(1)],
            ):
                z[key + "_avg_s"] = round(np.mean(column), 6)
                z[key + "_p90_s"] = round(np.quantile(column, 0.9), 6)
            for k, val in zip(
                ("prompt", "uncached", "host", "output", "recalls"), sub[:, 8:13].T
            ):
                z[k] = int(sum(val))
            tail = sub[:, 6] > 15
            z["gt15"] = int(tail.sum())
            z["gt15_s"] = round(sum(sub[tail, 6]), 6)
            z["le15_s"] = round(sum(sub[~tail, 6]), 6)
            z["gt15_uncached"] = int(sum(sub[tail, 9]))
            z["gt15_host"] = int(sum(sub[tail, 10]))
            yield z


def main():
    x = argparse.ArgumentParser(description=__doc__)
    x.add_argument("name")
    x.add_argument("router", type=Path)
    x.add_argument("cri", type=Path)
    x.add_argument("out", type=Path)
    x.add_argument("--prefills", type=int, default=1)
    x.add_argument("--decodes", type=int, default=2)
    a = x.parse_args()
    with a.out.open("w") as f:
        w = None
        for tol in (0.0, 0.01):
            for rec in stats(a.name, a.router, a.cri, a.prefills, a.decodes, tol):
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(rec), lineterminator="\n")
                    w.writeheader()
                w.writerow(rec)


if __name__ == "__main__":
    main()
