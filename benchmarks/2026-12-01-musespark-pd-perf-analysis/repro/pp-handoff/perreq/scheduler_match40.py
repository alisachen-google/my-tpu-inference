"""Compare matched, stable decoder seconds from AgentX, Perfetto and PJRT.

Run in the private working directory. Pass a folder of aligned rank29.npy
and PJRT files and the folder of TP0-only *.dlogs samples. A token estimate
is allocated FULL occupancy after subtracting the preallocated fraction.
It includes cached pages and rounding. It is not the attention context.
Same UTC bounds alone do not pair turns or pin the host. Each second goes
in one stratum, using the smaller observation count as its common weight.
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from fused_pd29 import HEADER, match
from host_phases29 import phases
from pjrt_submission29 import normalized, timings
from stable30 import strength


LOG = re.compile(
    r"(\d\d):(\d\d):(\d\d).*? TP0 [^\n]*?Decode batch, #running-req: (\d+), "
    r"#full token: (\d+), full token usage: ([.\d]+).*?"
    r"pre-allocated usage: ([.\d]+).*?#prealloc-req: (\d+), "
    r"#transfer-req: (\d+).*?#queue-req: (\d+)"
)
METRICS = (
    "bs nt pend tr ready wall main draft transitions before_d d_before_scheduling "
    "d_scheduling d_submitted before_t t_before_scheduling t_scheduling t_submitted "
    "d_skew t_skew late_d late_t takeoff"
).split()


def samples(lines):
    observations = defaultdict(list)
    for line in lines:
        result = LOG.search(line)
        if result is None:
            continue
        h, m, s, rows, tokens, full, pre, pending, transfer, ready = map(
            float, result.groups()
        )
        if full < pre or full <= 0 or full > 1 or h >= 24 or m >= 60 or s >= 60:
            continue
        estimate = tokens * (1 - pre / full)
        observations[int(3600 * h + 60 * m + s)].append(
            (int(rows), estimate, pre, pending, transfer, ready)
        )
    return observations


def labels_by_program(programs, seconds, observations):
    sizes = {t: [v[0] for v in rows] for t, rows in observations.items()}
    votes = strength(programs, seconds, sizes)
    return {
        key: next(iter(value))
        for key, value in votes.items()
        if len(value) == 1 and sum(value.values()) >= 5
    }


def worker(prefix, log, window):
    with log.open(errors="replace") as source:
        observations = samples(source)
    tr, sd, fd, k, st, ft, u, valid = normalized(str(prefix))
    good = tr[:, 0, 2] > 0
    sec = tr[good, 0, 2] // 1_000_000
    if np.any(np.diff(sec) < 0):
        raise ValueError("Expected a single ordered UTC day")
    labels = labels_by_program(u[good], sec, observations)
    print(prefix.name, "confirmed", {int(i): r for i, r in labels.items()})
    index = np.flatnonzero(good)
    data = []
    for t, obs in sorted(observations.items()):
        if not (window[0] <= t < window[1] and len(obs) >= 2):
            continue
        counts = {x[0] for x in obs}
        if len(counts) != 1 or min(counts) <= 0:
            continue
        lo, hi = np.searchsorted(sec, [t, t + 1])
        ix = index[lo:hi]
        if len(ix) < 40 or np.any(np.diff(ix) != 1) or not np.all(valid[ix]):
            continue
        if np.ptp(u[ix]) or np.ptp(k[ix]) or labels.get(u[ix[0]]) != obs[0][0]:
            continue
        pending = np.mean(obs, axis=0)
        if pending[1] <= 0:
            continue
        data.append((t, len(obs), pending, ix[:-1]))
    if not data:
        raise ValueError("No supported decoder seconds")
    i = np.concatenate([ix for _, _, _, ix in data])
    metrics = np.column_stack((timings(tr, fd, ft, i), phases(tr, sd, fd, st, ft, i)))
    offset = 0
    result = []
    for t, count, values, ix in data:
        vals = metrics[offset : offset + len(ix)].mean(0)
        offset += len(ix)
        result.append([t, *values[:2], count, len(ix), *vals, *values[2:]])
    rows = np.array(result)
    if not np.all(np.isfinite(rows)) or rows.shape[1] != len(HEADER):
        raise ValueError("Incomplete phase or queue data")
    return rows


def window(name):
    from datetime import datetime

    def as_seconds(x):
        a = datetime.strptime(x, "%H:%M:%S")
        return a.hour * 3600 + a.minute * 60 + a.second

    fields = Path("stall", name + ".collect.txt").read_text().split()
    a, b = map(as_seconds, fields[2:5:2])
    if a >= b:
        raise ValueError("Expected same-day clocks")
    return a + 1, b - 1


def report(arms, states, span, rows, width):
    w, results = match(arms, *rows, span, width=width, queue_keys=states)
    if w:
        for i, metrics in enumerate(results):
            print(
                "arm",
                i,
                *rows,
                states,
                width,
                w,
                *(round(float(metrics[name]), 4) for name in METRICS),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("logs", type=Path)
    p.add_argument("names", nargs=2)
    p.add_argument("--decoders", type=int, default=2)
    p.add_argument("--trim", type=int, default=0)
    p.add_argument("--elapsed", action="store_true")
    p.add_argument("--local", type=Path)
    args = p.parse_args()
    frames = [window(name) for name in args.names]
    if args.elapsed:
        print("Elapsed time only. Host and cluster conditions may differ.")
        span = (0, min(b - a for a, b in frames))
    else:
        span = max(a for a, _ in frames), min(b for _, b in frames)
    span = (span[0] + args.trim, span[1] - args.trim)
    if span[0] >= span[1] or args.trim < 0:
        raise ValueError("No common observation window")
    arms = []
    for name, frame in zip(args.names, frames, strict=True):
        servers = []
        for i in range(args.decoders):
            prefix = name + ".decode" + (str(i + 1) if i else "")
            saving = args.local / (prefix + ".scheduler40.npy") if args.local else None
            if saving and saving.exists():
                table = np.load(saving)
            else:
                table = worker(
                    args.cache / prefix, args.logs / (prefix + ".dlogs"), frame
                )
                if saving:
                    np.save(saving, table)
            if args.elapsed:
                table[:, 0] -= frame[0]
            print(prefix, len(table), int(table[:, 4].sum()))
            servers.append(table)
        arms.append(np.vstack(servers))
    print("window", span, "arm lo hi queue_keys token_width common_seconds", *METRICS)
    top = int(max(arm[:, 1].max() for arm in arms))
    for rows in sorted({(1, 3), (4, 5), (6, 8), (1, top), (top, top)}):
        for states in [0, 2]:
            for width in (131072, 262144):
                report(arms, states, span, rows, width)


if __name__ == "__main__":
    main()
