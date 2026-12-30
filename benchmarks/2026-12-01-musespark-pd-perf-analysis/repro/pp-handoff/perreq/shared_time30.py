"""Measure per-chip costs over overlapping UTC windows of AgentX runs.

The trace must have eight execution tracks per server, each a single
non-overlapping sequence. Inputs for P/D use normalized server role names.
A partial-window count can move with the choice of assignment. Report three
assignments and do not treat them as another point on the dashboard.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
from pathlib import Path
import re

import orjson
import numpy as np
from chip_time29 import label
from target_mix import extract


def span(rows):
    return min(r.start for r in rows), max(r.end for r in rows)


def traffic(rows, start, end):
    """Assign whole turns by first/last time and spread across generation."""
    totals = np.zeros((3, 4))
    for r in rows:
        first = min(r.start + r.ttft, r.end)
        share = (
            max(0, min(r.end, end) - max(first, start)) / (r.end - first)
            if r.end > first
            else float(start < r.end <= end)
        )
        weights = np.array([start <= r.start < end, start < r.end <= end, share])
        totals += weights[:, None] * np.array([1, r.output, r.total, r.new])
    return totals


def tracks(path, role, full):
    with gzip.open(path, "rb") as f:
        data = orjson.loads(f.read())
    if isinstance(data, dict):
        data = data["traceEvents"]
    ids = {}
    for e in data:
        if e.get("name") != "thread_name" or not re.fullmatch(
            r"tpu-execution:.*_TC[01]", e["args"]["name"]
        ):
            continue
        key = e["pid"], e["tid"]
        assert key not in ids
        if role == "agg":
            ids[key] = "U"
        else:
            found = re.search(r"(?:^|[-/])sglang-server-(\d+)-(\d+)-", str(key[0]))
            assert found
            ids[key] = "P" if found.groups() == ("0", "0") else "D"
    workers = Counter(k[0] for k in ids)
    assert workers and set(workers.values()) == {8}
    if role == "agg":
        assert len(workers) == 1
    else:
        assert list(ids.values()).count("P") == 8 and len(workers) >= 2
    times = defaultdict(list)
    for e in data:
        if e.get("ph") != "X":
            continue
        k = e["pid"], e["tid"]
        if k not in ids:
            continue
        if e["ts"] + e["dur"] <= full[0] * 1e6 or e["ts"] >= full[1] * 1e6:
            continue
        name = e["name"]
        if role == "agg" and name.startswith("ops_L1933_split"):
            part = int(name.split("split")[1].split("_")[0])
        else:
            part = label(ids[k], name)
        if part == "other" and name.startswith("tt_jit_copy"):
            part = "copy"
        times[k].append((e["ts"], e["dur"], part))
    assert set(times) == set(ids)
    return ids, times


def account(times, start, end):
    a, b = start * 1e6, end * 1e6
    out = Counter()
    calls = Counter()
    prev = a
    for ts, dur, op in times:
        if ts + dur <= a or ts >= b:
            continue
        x, y = max(a, ts), min(ts + dur, b)
        assert y >= x >= prev, (x, y, prev)
        out[op] += y - x
        calls[op] += int(x == ts)
        prev = y
    assert 0 < sum(out.values()) <= b - a + 1e-3
    out["outside"] = b - a - sum(out.values())
    return out, calls


def normalize_unified(times):
    """Align the program numbers by launch order, separately for each trace.

    Seven tracks have the same numbering. An eighth track numbers *every*
    launch one lower, including both prefill buckets. Require a constant
    offset over the entire known sequence and verify draft/target counts.
    """
    assert len(times) == 8
    index = [
        [i for i, (_, _, kind) in enumerate(seq) if isinstance(kind, int)]
        for seq in times.values()
    ]
    raw = np.stack(
        [[seq[i][2] for i in ix] for seq, ix in zip(times.values(), index, strict=True)]
    )
    reference = np.median(raw, axis=0)
    offsets = raw - reference
    assert len(reference) and (np.ptp(offsets, axis=1) == 0).all()
    assert np.all((offsets == 0).sum(0) >= 5)
    assert np.all(np.isin(reference, list(range(1, 17)) + [23, 24]))
    prefill = reference >= 23
    assert prefill.any()
    for seq, ix in zip(times.values(), index, strict=True):
        assert sum(k == "draft" for _, _, k in seq) == int((~prefill).sum())
        for i, is_prefill in zip(ix, prefill, strict=True):
            t, d, _ = seq[i]
            seq[i] = t, d, "P" if is_prefill else "target"
    print(
        "balanced target and draft across all ranks, programs",
        len(reference),
        "prefill",
        prefill.sum(),
        "offsets",
        sorted(offsets[:, 0].tolist()),
    )


def selected(windows, overlap_only):
    full = windows["full"]
    if not overlap_only:
        return windows
    subsets = {k: v for k, v in windows.items() if k != "full"}
    if not subsets or any(
        not (full[0] <= a < b <= full[1]) or (a, b) == full for a, b in subsets.values()
    ):
        raise ValueError("Require a proper overlap with a different run")
    return subsets


def combined(path, role, windows, *, overlap_only=False):
    ids, times = tracks(path, role, windows["full"])
    result = {}
    for events in times.values():
        events.sort()
    if role == "agg":
        normalize_unified(times)
    for key, (start, end) in selected(windows, overlap_only).items():
        raw = Counter()
        n = Counter()
        by_rank = defaultdict(list)
        for k, worker in ids.items():
            values, calls = account(times[k], start, end)
            for field, dt in values.items():
                raw[worker + "." + field] += dt / 2
            by_rank[k[0]].append([calls[v] for v in ("P", "draft", "target")])
            n.update(calls)
        for sample in by_rank.values():
            delta = np.ptp(sample, axis=0)
            print("rank counts min/max", np.min(sample, axis=0), np.max(sample, axis=0))
            # PP launches can span the ends of a sliced UTC interval.
            # The per-stage cost below clips each interval at both edges.
            if key == "full":
                assert np.all(delta == 0), delta
            else:
                assert delta[1] <= 2 and delta[2] <= 2, delta
        chips = len(ids) // 2
        assert abs(sum(raw.values()) - (end - start) * chips * 1e6) < 10
        assert n["P"] > 0 and n["draft"] > 0 and n["target"] > 0
        result[key] = chips, raw, n
    return result


def stamp(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%m-%d %H:%M:%S.%f")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("name")
    ap.add_argument("--role", choices=["agg", "pd"], required=True)
    ap.add_argument("--with-run", nargs="+", default=[])
    ap.add_argument(
        "--overlap-only",
        action="store_true",
        help="Report only proper intersections. Omit full-window device accounting.",
    )
    p = ap.parse_args()

    def rows(name):
        group, omitted = extract(p.folder / (name + ".jsonl"))
        print("client", name, len(group), dict(omitted))
        return list(group.values())

    values = rows(p.name)
    start, end = span(values)
    windows = {"full": (start, end)}
    for other in p.with_run:
        a, b = span(rows(other))
        w = max(start, a), min(end, b)
        if w[1] <= w[0]:
            raise ValueError("Empty intersection")
        windows[other] = w
    stats = combined(
        p.folder / (p.name + ".trace.json.gz"),
        p.role,
        windows,
        overlap_only=p.overlap_only,
    )
    for key, (chips, raw, n) in stats.items():
        a, b = windows[key]
        scale = (b - a) * chips
        traffic_rows = traffic(values, a, b)
        print("window", p.name, key, stamp(a), stamp(b), round(b - a, 4), chips)
        for tag, (count, generated, total, new) in zip(
            ("start", "end", "stream"), traffic_rows
        ):
            print(
                tag,
                *(
                    round(x, 3)
                    for x in (count, generated / scale, total / scale, new / count)
                ),
            )
        for title, nout in (
            ("total", traffic_rows[1, 2]),
            ("output", traffic_rows[1, 1]),
        ):
            print(
                "chip-us",
                title,
                "sum",
                round(sum(raw.values()) / nout, 5),
                *[f"{k}={v / nout:.5f}" for k, v in sorted(raw.items())],
            )
        print("calls/8", *(f"{k}={v / 8}" for k, v in sorted(n.items())))
        print(
            "activity", *(f"{k}={v / 1e6 / scale:.6f}" for k, v in sorted(raw.items()))
        )
        print("done", flush=True)


if __name__ == "__main__":
    main()
