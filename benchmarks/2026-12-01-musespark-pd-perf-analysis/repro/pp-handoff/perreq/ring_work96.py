"""Estimate page-copy requests inside active TP8 verification from stable cycles.

Use prompt length as a proxy for the first query position. Also sweep
the position to the last output as a sensitivity check. These counts
are not XProf counters. Loads of weights, draft, KV writes, and incoming
P-to-D transfers are outside this model.
"""

from pathlib import Path
import argparse
import numpy as np
from stable30 import routed


def per_request(
    positions,
    *,
    page=256,
    full_layers=16,
    window_layers=46,
    window=2048,
    full_chunk=1024,
    swa_chunk=512,
):
    if np.any(positions < 0) or full_chunk % page or swa_chunk % page:
        raise ValueError("bad position or page layout")
    n_full = (positions + full_chunk - 1) // full_chunk
    first = np.maximum(positions - window + 1, 0) // swa_chunk
    n_window = (positions + swa_chunk - 1) // swa_chunk - first
    return n_full * (full_chunk // page) * full_layers, n_window * (
        swa_chunk // page
    ) * window_layers


def table(rows, worker, cycles):
    ids = rows[:, 1] > rows[:, 0]
    r = rows[ids]
    prompt = r[:, 2].astype(np.int64)
    end = prompt + np.maximum(0, r[:, 3].astype(np.int64) - 1)
    counts = np.column_stack(
        (np.ones_like(prompt), prompt, *per_request(prompt), *per_request(end))
    )
    events = np.concatenate((r[:, 0], r[:, 1]))
    t = events.argsort(kind="stable")
    v = np.concatenate((counts, -counts), axis=0)[t]
    x = np.cumsum(v, axis=0)
    assert np.all(x[-1] == 0)
    a = cycles[cycles[:, 0] == worker]
    i = np.searchsorted(events[t], a[:, 1], side="right") - 1
    valid = (i >= 0) & (x[i, 0] == a[:, 2]) & (x[i, 1] == a[:, 3])
    assert np.all(valid), (worker, len(a), int(valid.sum()))
    return np.column_stack([a[:, 2], a[:, 3], a[:, 5], x[i, 2:]])


def report(a):
    n = int(1 + np.bincount(a[:, 0].astype(int), weights=a[:, 2])[1:].argmax())
    z = a[a[:, 0] == n]
    pages = z[:, 3] + z[:, 4]
    last = z[:, 5] + z[:, 6]
    gib = pages * 256 * 256 / 2**30
    quantiles = [10, 50, 90]
    print(
        "rows",
        n,
        "stable",
        len(z),
        "prompt",
        int(np.median(z[:, 1])),
        "main ms",
        round(float(np.median(z[:, 2])), 4),
    )
    print(
        "full",
        int(np.median(z[:, 3])),
        "swa",
        int(np.median(z[:, 4])),
        "total P10/50/90",
        np.percentile(pages, quantiles).tolist(),
        "end P50",
        float(np.median(last)),
        "GiB",
        np.percentile(gib, quantiles).round(3).tolist(),
        "full share",
        round(float(z[:, 3].sum() / pages.sum()), 4),
        "mean tail vs prompt",
        round(float(last.sum() / pages.sum() - 1), 4),
    )
    return n, pages


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("events", type=Path)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    for name in args.names:
        print(name)
        cyc = np.load(args.cache / (name + ".stable.npy"))
        groups, midnight = routed(name, args.events, omitted_intervals=[])
        assert set(groups) == {0, 1}
        full = np.concatenate(
            [
                table(
                    np.array(
                        [
                            [
                                t.start + t.ttft - midnight,
                                t.end - midnight,
                                t.prompt,
                                t.output,
                            ]
                            for t in turns
                        ]
                    ),
                    worker,
                    cyc,
                )
                for worker, turns in groups.items()
            ]
        )
        assert len(cyc) == len(full)
        report(full)
