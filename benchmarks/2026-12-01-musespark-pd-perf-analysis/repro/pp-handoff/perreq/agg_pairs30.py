"""Paired turns and TP0 lookahead counters for two single-host runs."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re

import numpy as np
from target_mix import extract

PAT = re.compile(
    r"^\[(.*?) TP0 .*?HiCache lookahead/defer: starts=(\d+)\(defer_tick=(\d+)\)"
    r" host_tok=(\d+) sync_admit=(\d+).*?gate_wait\(sync=(\d+) ([.\d]+)ms .*?"
    r"la_skip\[.*?late=(\d+)\]"
)


def read(f):
    out = {}
    for line in f:
        m = PAT.match(line)
        if not m:
            continue
        stamp = int(
            datetime.fromisoformat(m[1]).replace(tzinfo=timezone.utc).timestamp()
        )
        assert stamp not in out and m[5] == m[6]
        out[stamp] = [float(m[i]) for i in (2, 3, 4, 5, 7, 8)]
    if not out:
        raise ValueError("Missing rank-zero counters")
    return out


def counters(a, b, start, stop):
    ticks = sorted(t for t in a.keys() & b.keys() if start <= t and t + 1 < stop)
    if len(ticks) < 3:
        raise ValueError("No shared counter window")
    print(
        len(ticks),
        "samples",
        *[datetime.fromtimestamp(t, timezone.utc) for t in (ticks[0], ticks[-1])],
    )
    for arm in (a, b):
        z = np.array([arm[t] for t in ticks])
        assert (np.diff(z, axis=0) >= 0).all()
        print(
            "starts defer-tick host-tokens sync-admit wait-ms late",
            *(z[-1] - z[0]).round(1),
        )


def percentile(data, weights):
    """Inclusive lower decile of a multiset without materializing its copies."""
    a = np.cumsum(weights)
    s = int(a[-1])
    left, f = divmod(s - 1, 10)
    i, j = np.searchsorted(a, [left, left + int(f > 0)], side="right")
    return data[i] + (data[j] - data[i]) * f / 10


def paired(a, b, reps):
    keys = sorted(a.keys() & b.keys(), key=str)
    valid = [
        k
        for k in keys
        if a[k].output == b[k].output
        and a[k].prompt == b[k].prompt
        and min(a[k].rate, b[k].rate) > 0
    ]
    group = {}
    ids = np.array([group.setdefault(k[0], len(group)) for k in valid])
    n = len(group)
    assert n >= 10
    print("common / exact lengths and rates / conversations", len(keys), len(valid), n)

    def make(arm):
        table = np.array(
            [[arm[k].rate, arm[k].ttft, arm[k].new, arm[k].generation] for k in valid]
        )
        order = table[:, 0].argsort()
        return table, order

    baseline = make(a)
    y = make(b)

    def calc(arm, w):
        table, order = arm
        return np.r_[
            percentile(table[order, 0], w[order]), (table[:, 1:].T @ w) / w.sum()
        ]

    ref, trial = [calc(g, np.ones(len(ids), dtype=np.int64)) for g in (baseline, y)]
    print(
        "paired P90, mean TTFT, mean new, mean generation", ref.round(4), trial.round(4)
    )
    rng = np.random.default_rng(611)
    delta = []
    for _ in range(reps):
        w = np.bincount(rng.integers(n, size=n), minlength=n)[ids]
        delta.append(calc(y, w) - calc(baseline, w))
    print("trial minus control", (trial - ref).round(4))
    print(
        "paired cluster bootstrap percentile interval",
        np.percentile(delta, [2.5, 97.5], axis=0).round(4),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folders", nargs=2, type=Path)
    ap.add_argument("--reps", type=int, default=5000)
    opts = ap.parse_args()
    clocks = []
    logs = []
    clients = []
    for folder in opts.folders:
        rows, omitted = extract(folder / "profile_export.jsonl")
        clients.append(rows)
        clocks.append(
            (min(t.start for t in rows.values()), max(t.end for t in rows.values()))
        )
        print(len(rows), omitted)
        with (folder / "sglang_server.log").open() as f:
            logs.append(read(f))
    counters(*logs, max(x[0] for x in clocks), min(x[1] for x in clocks))
    paired(*clients, opts.reps)


if __name__ == "__main__":
    main()
