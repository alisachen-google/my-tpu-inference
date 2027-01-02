"""Compare TTFT for paired requests at equal prefix hits, without raw IDs.
Read the same CC66 inputs as pp8_stage_occupancy and pp8_rehome_replay.
Both measurements are associations on independent serving timelines.
"""

import argparse
import gzip
import math
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import orjson
from pp8_decode_supply import active, decode, names
from pp8_rehome_replay import output, read_client, read_run
from pp8_stage_occupancy import timing


def get_client(n):
    starts = {}
    with open("perreq/" + n + ".jsonl", "rb") as f:
        for raw in f:
            m = orjson.loads(raw)["metadata"]
            if m["benchmark_phase"] == "profiling" and not m["was_cancelled"]:
                k = tuple(
                    m[x]
                    for x in (
                        "conversation_id",
                        "turn_index",
                        "source_trace_id",
                        "source_outer_idx",
                        "agent_depth",
                    )
                )
                starts[k] = m["request_start_ns"] / 1e9
    return starts


def integral(x, begin, end, w):
    """Piecewise constant signal from breakpoints x. Values outside are zero."""
    if not np.isfinite(w).all() or len(w) != len(x) - 1 or (np.diff(x) <= 0).any():
        raise ValueError("bad intervals")
    acc = np.r_[0, (np.diff(x) * w).cumsum()]
    return np.interp(end, x, acc) - np.interp(begin, x, acc)


def measure(n, pairs, window, p, ref, miss_limit):
    starts = get_client(n)
    s = np.array([starts[k] for k in pairs])
    end = s + np.array([p[k][5] / 1000 for k in pairs])
    if np.any(end <= s):
        raise ValueError("nonpositive first token latency")
    with np.load("timeline/" + n + ".client.npz") as f:
        events = f["events"].view(np.recarray)
    bytime = {t: i for i, t in enumerate(events.start)}
    if len(events) != len(bytime):
        raise ValueError("ambiguous client timestamp")
    matched = [bytime.get(t) for t in s]
    delay = np.array(
        [
            (events.dispatch[i] - t) if i is not None else np.nan
            for t, i in zip(s, matched, strict=True)
        ]
    )
    # Use only *other* keys with a large prefix deficit. These sets are disjoint.
    misses = [k for k in (p.keys() & ref.keys()) if ref[k][2] - p[k][2] >= miss_limit]
    starts_miss = np.array([starts[k] for k in misses])
    ends_miss = starts_miss + np.array([p[k][5] / 1000 for k in misses])
    exposed = active(starts_miss, ends_miss, s) > 0
    with np.load("timeline/" + n + ".seconds.npz") as f:
        utc = f["utc"]
        queue = f["queue"]
        busy = (f["D0_busy"] + f["D1_busy"]) / 2
    lo = utc[0]
    hi = utc[-1] + 1
    dec = np.stack([decode(n, d, lo, hi) for d in ["D0", "D1"]])
    valid = np.isfinite(dec[:, 1, :]).all(axis=0)
    # Same-second means of TP0 reported preallocation queue sizes, no fill.
    waiting = dec[:, 1, :].sum(axis=0)
    ranks, ends, _ = timing(n)
    P = ranks[:, 0] / 1e6
    E = ends[:, 0] / 1e6
    heavy = E - P >= 0.2
    times = np.unique(
        np.clip(
            np.r_[
                lo,
                hi,
                utc,
                P[heavy],
                E[heavy],
                starts_miss,
                ends_miss,
                events.first,
                events.end,
            ],
            lo,
            hi,
        )
    )
    left = times[:-1]
    idx = (left - lo).astype(int)
    lost = [
        np.maximum(
            0,
            4
            - active(
                events.first[events.decoder == i], events.end[events.decoder == i], left
            ),
        )
        for i in range(2)
    ]
    on = active(starts_miss, ends_miss, left) > 0
    long = active(P[heavy], E[heavy], left) > 0
    deep = queue[idx] >= 5
    both = 2 * np.minimum(*lost)
    v = valid[idx]
    fields = {
        "deficit_active": on,
        "no_deficit": ~on,
        "p0_200ms": long,
        "deep": deep,
        "deep_and_long": deep & long,
        "deficit_and_long": on & long,
        "prealloc_observed": v,
        "prealloc_8plus": v & (waiting[idx] >= 8),
        "known_p_queue": queue[idx] >= 0,
        "both_short": both > 0,
        "both_short_and_long": (both > 0) & long,
        "all": np.ones_like(on),
    }
    out = []
    for label, mask in fields.items():
        dt = np.diff(times) * mask
        cost = integral(times, s, end, mask)
        if label == "all" and abs(cost.sum() - (end - s).sum()) > 5:
            raise ValueError("large coverage loss")
        # Independent check using the count of waiting clients in each interval.
        if len(s) > 0 and label in ("all", "deficit_active", "deep", "both_short"):
            union = np.unique(np.r_[times, s, end])
            integral_check = np.sum(
                np.diff(union)
                * active(s, end, union[:-1])
                * np.r_[mask, False][
                    np.where(
                        (union[:-1] < lo) | (union[:-1] >= hi),
                        -1,
                        np.searchsorted(times, union[:-1], side="right") - 1,
                    )
                ]
            )
            if abs(integral_check - cost.sum()) > 0.01:
                raise ValueError("integral disagreement")

        def mean(w, mask_time=dt):
            return (
                float(np.sum(mask_time * w) / mask_time.sum())
                if mask_time.sum() > 0
                else ""
            )

        out.append(
            {
                "run": n,
                "reference": window,
                "hit_deficit_min": miss_limit,
                "source_count": len(misses),
                "view": label,
                "wall_s": dt.sum(),
                "client_wait_s": cost.sum(),
                "d_busy": mean(busy[idx]),
                "both_short_slot_s": (dt * both).sum(),
                "p0_heavy_s": (dt * long).sum(),
                "deep_queue_s": (dt * deep).sum(),
                "d_prealloc_sample_s": (dt * v).sum(),
                "d_prealloc_requests": mean(np.nan_to_num(waiting[idx]), dt * v),
            }
        )
    return out, {"delay": delay, "exposed": exposed, "wait": end - s}


def batch_counts(n, spans):
    """Read PP0 batch lines. Partial seconds on a deficit boundary stay unclassified."""
    with np.load("timeline/" + n + ".seconds.npz") as f:
        utc = f["utc"]
    fields = (
        b"new-seq",
        b"new-token",
        b"cached-token",
        b"queue-req",
        b"host-hit-token",
    )
    batches = []
    with gzip.open("stall/" + n + ".prefill.gz", "rb") as f:
        for line in f:
            if b"Prefill batch," not in line or b"PP0 " not in line[:50]:
                continue
            t = int(
                datetime.fromisoformat(line[1:20].decode())
                .replace(tzinfo=UTC)
                .timestamp()
            )
            if not utc[0] <= t <= utc[-1]:
                continue
            vals = {k: int(v) for k, v in re.findall(rb"#([a-z0-9-]+): (\d+)", line)}
            batches.append([t] + [vals[k] for k in fields])
    t, num, q, cached, depth, host = np.asarray(batches, dtype=np.int64).T
    if np.any(q <= 0) or np.any(num <= 0) or np.any(host > cached):
        raise ValueError("bad PP0 batch fields")
    masks = {"all": np.ones(len(t), bool)}
    if spans:
        move, first = [active(z[0], z[1] - 1, t) > 0 for z in spans.values()]
        masks.update(
            move_only=move & ~first,
            first_only=~move & first,
            both=move & first,
            either=move | first,
        )
    for label, mask in masks.items():
        for queue in (0, 5):
            selected = mask & (depth >= queue)
            single = selected & (num == 1)
            yield {
                "name": n,
                "observed": label,
                "min_queue": queue,
                "batches": int(selected.sum()),
                "single": int(single.sum()),
                "multi": int(selected.sum() - single.sum()),
                "single_1024": int((single & (q == 1024)).sum()),
                "single_2048": int((single & (q == 2048)).sum()),
                "single_3072": int((single & (q == 3072)).sum()),
                "single_4096": int((single & (q == 4096)).sum()),
                "single_8192": int((single & (q == 8192)).sum()),
                "single_known_long_prefix": int((single & (cached >= 131072)).sum()),
                "new_tokens": int(q[selected].sum()),
                "host_hits": int(host[selected].sum()),
            }


def source_routes(n, a, b, pairs):
    _, _, observed = read_run(n)
    by_turn = {v["turn"]: v for v in observed}
    start = get_client(n)
    t = np.array([start[k] for k in pairs])
    keys = [k for k in a if k in b and b[k][2] - a[k][2] >= 262144]
    spans = {}
    for name, rule in (
        ("move", "fallback_overloaded"),
        ("first", "fallback_no_affinity"),
    ):
        chosen = [k for k in keys if by_turn[k]["policy"] == rule]
        if len(chosen) != 2:
            raise ValueError("unexpected cold-event group")
        begin = np.array([start[k] for k in chosen])
        finish = begin + np.array([a[k][5] / 1000 for k in chosen])
        spans[name] = begin, finish
    # Include shifted windows as a locality check, with no causal interpretation.
    results = []
    for delta in (-120, -60, 0, 60, 120):
        m, f = [active(z[0] + delta, z[1] + delta, t) > 0 for z in spans.values()]
        for label, mask in [
            ("move_only", m & ~f),
            ("first_only", ~m & f),
            ("both", m & f),
            ("neither", ~m & ~f),
            ("either", m | f),
        ]:
            members = [k for k, i in zip(pairs, mask, strict=True) if i]
            pp = math.fsum(a[k][5] for k in members) / 1000
            sp = math.fsum(b[k][5] for k in members) / 1000
            results.append(
                {
                    "shift_seconds": delta,
                    "active": label,
                    "num_pairs": len(members),
                    "pp_ttft_seconds": pp,
                    "sp_ttft_seconds": sp,
                    "delta_seconds": pp - sp,
                }
            )
    return results, spans


def run(dest, limits):
    snapshots = {n: read_client(n) for n in names}
    allrows = []
    cohorts = []
    for left, right in (
        (names[2], names[3]),
        (names[0], names[3]),
        (names[1], names[3]),
        (names[2], names[0]),
        (names[2], names[1]),
    ):
        a = snapshots[left]
        b = snapshots[right]
        same = [k for k in a if k in b and a[k][2] == b[k][2]]
        if left == names[2] and right == names[3]:
            route_rows, spans = source_routes(left, a, b, same)
        for limit in limits:
            r, L = measure(left, same, right, a, b, limit)
            t, R = measure(right, same, left, b, a, limit)
            allrows.extend(r + t)
            slices = (
                ("all", np.ones(len(same), bool)),
                ("left", L["exposed"] & ~R["exposed"]),
                ("right", ~L["exposed"] & R["exposed"]),
                ("both", L["exposed"] & R["exposed"]),
                ("neither", ~L["exposed"] & ~R["exposed"]),
            )
            for view, m in slices:
                row = {
                    "left": left,
                    "right": right,
                    "hit_deficit_min": limit,
                    "at_arrival": view,
                    "count": int(m.sum()),
                }
                for tag, Y in [("left", L), ("right", R)]:
                    row[tag + "_wait_s"] = Y["wait"][m].sum()
                    row[tag + "_client_to_route_s"] = np.nansum(Y["delay"][m])
                    row[tag + "_observed"] = int(np.isfinite(Y["delay"][m]).sum())
                cohorts.append(row)
    dest.mkdir(exist_ok=True, parents=True)
    batches = [
        row
        for n in names[:3]
        for row in batch_counts(n, spans if n == names[2] else None)
    ]
    output(batches, dest / "PP8_TTFT_BATCHES_JAN02.csv")
    output(route_rows, dest / "PP8_TTFT_ROUTES_JAN02.csv")
    output(allrows, dest / "PP8_TTFT_OVERLAP_JAN02.csv")
    output(cohorts, dest / "PP8_TTFT_ARRIVAL_JAN02.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    run(args.dest, [8192, 65536, 262144])
