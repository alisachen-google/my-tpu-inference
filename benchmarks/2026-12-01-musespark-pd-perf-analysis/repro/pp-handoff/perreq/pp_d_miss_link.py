"""Join per-admission replay to sticky routes and observed transfer sizes.

Require a unique match on D, prompt, generated tokens and completion time.
Keep model mismatches in coverage, but attribute only exact page counts.
Do not infer server-side eviction timestamps from the reconstruction.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from phase_tail30 import route_index
from pp_matched_landing import data
from pp_route_bracket import bounded_routes

PARTS = ("first", "pending", "forced", "miss_full", "miss_swa", "miss_replace")


AGES = tuple(f"lost_within_{i}" for i in (1, 5, 10, 30, 60, 120))


def records(path, seq):
    workers = {}
    for line in path.read_text().splitlines():
        if not line.startswith("REPLAY "):
            continue
        _, worker, text = line.split(" ", 2)
        i = int(worker)
        if i in workers:
            raise ValueError("Repeated worker")
        workers[i] = json.loads(text)
    if len(seq) != 2 or set(workers) != {0, 1}:
        raise ValueError("Need both D workers")
    matched = {}
    for i, (_, raw) in enumerate(seq):
        worker = workers[i]
        keys = worker["labels"]
        if keys != ["total", *PARTS, *AGES] or worker["stats"]["requests"] != len(raw):
            raise ValueError("Invalid replay")
        for (_, _, end, p, o, actual, _), rec in zip(raw, worker["rows"], strict=True):
            key = (i, round(end), p, o)
            item = dict(zip(keys, rec, strict=True))
            ages = [item[k] for k in AGES]
            if (
                min(actual, *rec) < 0
                or ages != sorted(ages)
                or ages[-1] > item["miss_full"] + item["miss_swa"]
            ):
                raise ValueError("Invalid page counts or eviction ages")
            if key in matched or item["total"] != sum(item[x] for x in PARTS):
                raise ValueError("Repeated arrival or page count error")
            matched[key] = (actual, item)
    return matched


def summarize(source, name, log, routes, scratch):
    records_by_key = records(log, json.loads(source.read_bytes()))
    roles = route_index(routes / name)
    turns, arrivals = data(name, routes, scratch, 256)
    mapping = bounded_routes(
        Path("perreq", name + ".jsonl"), routes / name / "router.log"
    )
    totals = defaultdict(Counter)
    for k, x in arrivals.items():
        t = turns[k]
        d = mapping[t.start]
        key = (roles[d["decision"]], round(t.end * 1e6), x.prompt, x.output)
        actual, parts = records_by_key.pop(key)
        if actual * 256 != x.received:
            raise ValueError("Disagrees with landing record")
        labels = ["all"]
        if d["policy"] == "sticky":
            labels.append("sticky")
            if x.received >= 65536:
                labels.append("large")
                labels.append("held" if x.held else "no_positive_hold")
        for label in labels:
            a = totals[label]
            a.update(n=1, actual=actual, model=parts["total"])
            if actual == parts["total"]:
                a.update(exact_n=1, **parts)
    if records_by_key:
        raise ValueError("Unused replay rows")
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("routes", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument("specs", nargs="+")
    args = p.parse_args()
    summary = defaultdict(Counter)
    known = set()
    for spec in args.specs:
        name, log = spec.split("=", 1)
        if name in known:
            raise ValueError("Repeated profile")
        known.add(name)
        rows = summarize(
            args.inputs / (name + ".d98"), name, Path(log), args.routes, args.scratch
        )
        print(name, json.dumps(rows, sort_keys=True))
        for key, v in rows.items():
            summary[key].update(v)
    print("combined", json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
