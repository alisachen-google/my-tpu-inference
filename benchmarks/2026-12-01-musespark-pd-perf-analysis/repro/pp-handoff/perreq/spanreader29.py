"""Align bounded PP0 scheduler spans with gaps between TC0 forward intervals.

Run after ppstep_parse, ppstep_join and loop_gaps29 validation. Intersect
time intervals explicitly. Never assign an uncovered gap to the preceding
span or allocate an entire host wait that overlapped a forward.
"""

import argparse
import gzip
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from loop_gaps29 import rows


def records(lines):
    prior = None
    stamp = None
    for line in lines:
        if b" PP0 " not in line[:72]:
            continue
        if b"PPSPAN launch " in line:
            if stamp is not None:
                raise ValueError("unpaired span")
            stamp = dict(
                z.split("=", 1)
                for z in line.split(b"PPSPAN launch ", 1)[1].decode().split()
            )
        elif b"PPFORM error " in line:
            raise ValueError("host diagnostic failure")
        elif b"PPFORM launch " in line:
            if stamp is None:
                raise ValueError("no span")
            x = dict(
                z.split("=", 1)
                for z in line.split(b"PPFORM launch ", 1)[1].decode().split()
            )
            assert x["mb"] == stamp["mb"]
            wall = int(stamp["wall_us"]) % 86400000000
            dur = round(float(x["dt_ms"]) * 1000)
            residual = 0 if prior is None else wall - prior - dur
            assert prior is None or wall >= prior
            spans = []
            src = stamp["spans"]
            if src != "none":
                for item in src.split(","):
                    seg, age, length = item.split(":")
                    stop = wall - int(age)
                    start = stop - int(length)
                    assert start < stop <= wall and start >= wall - dur - 55
                    if spans:
                        assert start >= spans[-1][1] - 1
                        start = max(start, spans[-1][1])
                    spans.append((start, stop, seg))
            yield dict(
                wall=wall,
                residual=residual,
                spans=spans,
                missed=int(stamp["discarded_us"]),
                new=int(x["new"]),
                bs=int(x["bs"]),
                empty=int(x["empty"]),
                why=x["why"],
            )
            prior = wall
            stamp = None


def intersection(start, stop, segments, ends):
    consumed = Counter()
    pos = start
    for i in range(bisect_right(ends, start), len(segments)):
        a, b, label = segments[i]
        if a >= stop:
            break
        if a > pos:
            consumed["unknown_us"] += min(stop, a) - pos
        if b > max(a, pos):
            consumed[label] += min(stop, b) - max(a, pos)
        pos = max(pos, min(b, stop))
        if pos >= stop:
            break
    if pos < stop:
        consumed["unknown_us"] += stop - pos
    assert sum(consumed.values()) == stop - start
    return consumed


def summarize(name, source):
    with gzip.open(source, "rb") as stream:
        log = list(records(stream))
    steps = [s.split() for s in Path(name + ".steps").read_text().splitlines()]
    assert steps and log
    # Match all host launch fields to the identical sequence of new token
    # counts and row counts on device. Repeated token buckets are common.
    profile = [(int(s[1]), int(s[2])) for s in steps]
    actual = [(row["bs"], row["new"]) for row in log]
    locs = [
        i
        for i in range(len(actual) - len(profile) + 1)
        if actual[i : i + 6] == profile[:6] and actual[i : i + len(profile)] == profile
    ]
    if len(locs) != 1:
        raise ValueError(f"{len(locs)} matching launch offsets")
    chosen = log[locs[0] : locs[0] + len(steps)]
    offset = [p["wall"] - round(float(s[0]) * 1e6) for p, s in zip(chosen, steps)]
    print(
        "launch n and lag us min/median/p99/max",
        len(steps),
        min(offset),
        median(offset),
        sorted(offset)[int(0.99 * len(offset))],
        max(offset),
    )
    residual = [abs(z["residual"]) for z in chosen[1:]]
    print(
        "wall vs monotonic error us p99/max",
        sorted(residual)[int(0.99 * len(residual))],
        max(residual),
    )
    if min(offset) < -2000 or max(residual) > 2500:
        raise ValueError("clock mismatch")
    segments = []
    for record in chosen:
        for a, b, seg in record["spans"]:
            if segments:
                assert a >= segments[-1][1] - 2500
                a = max(a, segments[-1][1])
            if a < b:
                segments.append((a, b, seg))
    ends = [q[1] for q in segments]
    assert ends == sorted(ends)
    by = defaultdict(Counter)
    samples = list(rows(name))
    assert len(samples) + 1 == len(chosen)
    for device, host in zip(samples, chosen[1:]):
        a, b = (round(device[x] * 1e6) for x in ("begin", "end"))
        after = min(b, a + round(device["tail"] * 1e6))
        assert a <= after <= b and 0 <= device["residual"] <= device["slot"]
        kind = "queued" if device["queue"] or device["todo"] else "drained queue"
        for left, right, region in (
            (a, after, "before return"),
            (after, b, "after return"),
        ):
            if left >= right:
                continue
            result = intersection(left, right, segments, ends)
            keys = ["all", kind, kind + " " + region]
            if kind == "queued" and region == "after return":
                keys.append(
                    "after return with empty passes"
                    if host["empty"]
                    else "after return without empty passes"
                )
            for k in keys:
                by[k].update(result)
    print(
        "eligible duration omitted in host log s",
        round(sum(q["missed"] for q in chosen) / 1e6, 3),
    )
    for key, d in sorted(by.items()):
        total = sum(d.values())
        print(
            key,
            "s",
            round(total / 1e6, 3),
            "known %",
            round((1 - d["unknown_us"] / total) * 100, 2),
            [(n, round(v / 1e6, 3)) for n, v in d.most_common()],
        )
    return by


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("source", type=Path)
    args = ap.parse_args()
    summarize(args.name, args.source)
