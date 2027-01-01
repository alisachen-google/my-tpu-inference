"""Measure D wait after transfer processing from the trace-only join event.

Run in the private analysis directory. Print aggregate values only. Each
row has a unique turn, route and room. Clock validation preserves signed
checkpoint-to-wait-entry gaps. A checkpoint can be logged while a D
already owns a reusable prefix. Entry into the waiting queue is not proof
of device readiness with a staged host receive.
"""

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from phase_tail30 import route_index
from pp_room_phases import build
from pp_route_bracket import bounded_routes


@dataclass(frozen=True)
class Join:
    send: float
    queue: float
    issue: float
    prompt: int
    arrival: int
    running: int
    admitted: int
    waiting: int


def decode(record):
    data = {
        k: int(record[k])
        for k in (
            "join_ns",
            "transfer_us",
            "wait_us",
            "arrival",
            "running",
            "admitted",
            "waiting",
            "prompt",
        )
    }
    if min(data.values()) < 0 or not data["admitted"] or not data["prompt"]:
        raise ValueError("Invalid admission counts")
    issue = data["join_ns"] / 1e9
    queue = issue - data["wait_us"] / 1e6
    send = queue - data["transfer_us"] / 1e6
    if not 0 < send <= queue <= issue or not math.isfinite(issue):
        raise ValueError("Invalid scheduler times")
    return Join(
        send,
        queue,
        issue,
        *[data[k] for k in ("prompt", "arrival", "running", "admitted", "waiting")],
    )


def read(path):
    result = {}
    counts = Counter()
    for l in path.read_text().splitlines():
        room, event, stamp, _, fields = json.loads(l)
        if event != "decode_join":
            continue
        if room in result:
            result[room] = None
            counts["duplicates"] += 1
            continue
        try:
            j = decode(fields)
        except (ValueError, KeyError, TypeError, OverflowError):
            counts["invalid"] += 1
            result[room] = None
            continue
        if abs(stamp - j.issue) > 1:
            counts["log_lag_over_one_second"] += 1
        result[room] = j
    return result, counts


def joined(name, clocks, routes, scratch, tolerance=0.025):
    profiles = Path("perreq", name + ".jsonl")
    index = route_index(routes / name)
    mapping = bounded_routes(profiles, routes / name / "router.log", include_time=True)
    t, obs = build(name, (clocks, routes, scratch), tolerance)
    events, errors = read(clocks / (name + ".cri"))
    result = {}
    for k, (ph, v, dev, host, recall) in obs.items():
        q = t[k]
        r = mapping[q.start]
        j = events.get(str(r["room"]))
        if j is None:
            errors["unmatched"] += 1
            continue
        if v.prompt != j.prompt:
            errors["prompt_mismatch"] += 1
            continue
        first = q.start + q.ttft
        if first + tolerance < j.issue or q.start - tolerance > j.send:
            errors["inverted"] += 1
            continue
        result[k] = [index[r["decision"]], j, q, q.start + sum(ph[:4]), v.received]
    print(
        name,
        "client",
        len(t),
        "phases",
        len(obs),
        "observed",
        len(events),
        "paired",
        len(result),
        dict(errors),
    )
    return result


def summarize(rows):
    a = np.asarray(
        [
            [
                j.send - q.start,
                j.queue - j.send,
                j.issue - j.queue,
                q.start + q.ttft - j.issue,
                q.ttft,
                j.queue - check,
                j.running,
                j.admitted,
                j.waiting,
                received,
            ]
            for _, j, q, check, received in rows
        ],
        float,
    )
    if not len(a):
        return {"n": 0}
    if not np.isfinite(a).all() or not np.allclose(
        a[:, :4].sum(1), a[:, 4], rtol=0, atol=2e-6
    ):
        raise ValueError("Incomplete TTFT decomposition")
    return dict(
        n=len(a),
        mean=np.round(np.mean(a, axis=0), 5).tolist(),
        p90=np.round(np.quantile(a, 0.9, axis=0), 5).tolist(),
        waiting_share=float(a[:, 2].sum() / a[:, 4].sum()),
        backlog_fraction=float((a[:, 8] > 0).mean()),
        over_one_second=float((a[:, 2] > 1).mean()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clocks", "routes", "scratch"):
        p.add_argument(k, type=Path)
    p.add_argument("names", nargs="+")
    a = p.parse_args()
    print(
        "send_offset,transfer_to_wait_entry,wait,prebuilt_to_first,ttft,checkpoint_to_wait_entry,running,admitted,waiting,received"
    )
    for name in a.names:
        values = list(joined(name, a.clocks, a.routes, a.scratch).values())
        if not values:
            raise ValueError("No clock records")
        for rank in [None, *sorted({r[0] for r in values})]:
            print(
                name,
                rank,
                json.dumps(
                    summarize([r for r in values if rank is None or r[0] == rank]),
                    allow_nan=False,
                ),
            )
