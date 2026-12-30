"""Pair client turn keys and split TTFT using whole-second server events.

Give two client exports and an --events directory containing a child with
the stem of each export. Each child contains the route map and filtered
offload event files described in turn_eviction.py. Run one pair of
simultaneous jobs at a time. All columns describe measured requests.
"""

import argparse
from pathlib import Path

import numpy as np

from target_mix import extract
from turn_eviction import events, routes
from vacancy29 import ledger, recover

NAMES = (
    "client_to_offer",
    "offer_to_bootstrap",
    "bootstrap_to_checkpoint",
    "checkpoint_to_first_token",
    "ttft",
)


def arm(path, directory):
    folder = directory / path.stem
    turns, omitted = extract(path)
    room_events, _, _ = events(folder)
    mapping = routes(path, folder / "router.log")
    mapping.update(recover(path, folder, turns, mapping, room_events))
    table = ledger(turns, mapping, room_events)
    rows = {}
    for key, q in turns.items():
        _, room = table[q.start]
        if room is None:
            continue
        stamps = np.array(
            [room[k]["time"] for k in ("store_offer", "bootstrap", "admit")]
        )
        if any(int(room[k]["prompt"]) != q.prompt for k in ("bootstrap", "admit")):
            continue
        lo = np.clip(stamps - q.start, 0, q.ttft)
        hi = np.clip(stamps - q.start + 1, 0, q.ttft)
        mid = np.clip(stamps - q.start + 0.5, 0, q.ttft)
        assert np.all(np.diff(lo) >= 0) and np.all(np.diff(hi) >= 0)
        # Individual interval extrema, under the observed event order.
        a = np.maximum(0, np.r_[lo, q.ttft] - np.r_[0, hi])
        b = np.r_[hi, q.ttft] - np.r_[0, lo]
        v = np.diff(np.r_[0, mid, q.ttft])
        assert np.all(v >= a - 1e-5) and np.all(v <= b + 1e-5)
        assert np.isclose(sum(v), q.ttft)
        host = int(room["admit"]["host"])
        cached = int(room["admit"]["device"]) + host
        rows[key] = (
            q,
            np.r_[v, q.ttft],
            np.r_[a, q.ttft],
            np.r_[b, q.ttft],
            host,
            cached,
        )
    print(path.stem, "turns", len(turns), "linked", len(rows), "omitted", dict(omitted))
    return (
        rows,
        min(q.start for q in turns.values()),
        max(q.end for q in turns.values()),
    )


def mean_ci(delta, ids):
    # Resample whole conversations, keeping numerator and denominator paired.
    _, groups = np.unique(ids, return_inverse=True)
    n = np.bincount(groups)
    acc = np.zeros((len(n), delta.shape[1]))
    np.add.at(acc, groups, delta)
    rng = np.random.default_rng(3172)
    quant = []
    for _ in range(30):
        sample = rng.integers(len(n), size=(100, len(n)))
        quant.append(acc[sample].sum(axis=1) / n[sample].sum(axis=1)[:, None])
    return np.percentile(np.concatenate(quant), [2.5, 97.5], axis=0)


def report(label, keys, aa, bb):
    if len(keys) < 2:
        return
    a, b = ([d[k] for k in keys] for d in (aa, bb))
    ids = [str(k[0]) for k in keys]
    print(label, len(keys), "turns", len(set(ids)), "conversations")
    x, xl, xh, y, yl, yh = (
        np.array([z[i] for z in r]) for r in (a, b) for i in [1, 2, 3]
    )
    d = y - x
    assert np.isclose(d[:, :4].sum(), d[:, 4].sum())
    p = mean_ci(d, ids)
    for i, name in enumerate(NAMES):
        vals = [
            x[:, i].mean(),
            y[:, i].mean(),
            d[:, i].mean(),
            p[0, i],
            p[1, i],
            (yl[:, i] - xh[:, i]).mean(),
            (yh[:, i] - xl[:, i]).mean(),
        ]
        print(name, *[round(float(v), 4) for v in vals])


def run(left, right, folder):
    a, al, ah = arm(left, folder)
    b, bl, bh = arm(right, folder)
    start, stop = max(al, bl), min(ah, bh)
    if stop <= start:
        raise ValueError("disjoint windows")
    keys = sorted(a.keys() & b.keys(), key=lambda k: a[k][0].start)
    common = [k for k in keys if a[k][0].prompt == b[k][0].prompt]
    print(
        "shared",
        len(keys),
        "same input length",
        len(common),
        "overlap s",
        round(stop - start, 3),
    )
    print(
        "seconds", left.stem, right.stem, "right-left ci_low ci_high time_low time_high"
    )
    # The same AgentX turn may have a different number of input tokens.
    # Keep the full join and explicit length restrictions side by side.
    sizes = np.array([abs(a[k][0].prompt - b[k][0].prompt) for k in keys])
    print("prompt length difference", *np.percentile(sizes, [50, 90, 99, 100]).tolist())
    report("all_keyed", keys, a, b)
    report("within_page", [k for k, v in zip(keys, sizes) if v < 256], a, b)
    report("same_length", common, a, b)
    report(
        "same_length_fresh_and_output",
        [
            k
            for k in common
            if a[k][0].new == b[k][0].new and a[k][0].output == b[k][0].output
        ],
        a,
        b,
    )
    report(
        "matched_lengths_and_fresh_within_page",
        [
            k
            for k, v in zip(keys, sizes)
            if v < 256 and abs(a[k][0].new - b[k][0].new) < 256
        ],
        a,
        b,
    )
    in_window = [
        k
        for k in common
        if all(start <= d[k][0].start and d[k][0].end <= stop for d in (a, b))
    ]
    report("same_length_complete_in_overlap", in_window, a, b)
    for name, predicate in (
        ("same_device_hits", lambda x, y: x[4] == y[4] == 0 and x[5] == y[5] > 0),
        ("same_host_hits", lambda x, y: min(x[4], y[4]) > 0 and x[5] == y[5]),
        ("both_cold", lambda x, y: x[5] == y[5] == 0),
        ("small_fresh", lambda x, y: max(x[0].new, y[0].new) < 8192),
    ):
        report(name, [k for k in common if predicate(a[k], b[k])], a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--events", type=Path, required=True)
    args = parser.parse_args()
    run(args.left, args.right, args.events)
