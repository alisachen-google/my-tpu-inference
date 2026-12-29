"""Balance two 1P2D profiles on row count, estimated active context and
transfer queue depth. Supply both worker event/second/log triplets on
the left, then both on the right. The event and second records come from
first_track.py and load_programs.py. Use only complete seconds. The queue
is a pending count. It does not measure transfer bandwidth.
"""

import argparse
from collections import defaultdict
import gzip
import json
import re
import statistics as st
from pathlib import Path
from load_programs import read_events
from paired_cycles import cycles


def queues(path):
    out = defaultdict(list)
    pattern = re.compile(
        rb"(\d\d):(\d\d):(\d\d).*? TP0 .*?Decode batch, .*?pre-allocated usage: ([0-9.]+).*?#prealloc-req: (\d+), #transfer-req: (\d+).*?#queue-req: (\d+)"
    )
    with gzip.open(path, "rb") as src:
        for b in src:
            if b"Decode batch," not in b or b" TP0 " not in b[:60]:
                continue
            m = pattern.search(b)
            if m:
                h, mi, s, pre, pending, transfer, queue = map(float, m.groups())
                out[int(h * 3600 + mi * 60 + s)].append((pre, pending, transfer, queue))
    return out


def read(files, role, minimum):
    events, seconds, log = files
    q = queues(log)
    samples = cycles(read_events(events), False)
    out = []
    for sec, run, nt, distinct, split, purity, count, _, *rest in json.loads(
        Path(seconds).read_bytes()
    ):
        bs = round(run)
        if (
            nt <= 0
            or bs < 1
            or distinct != 1
            or purity != 1
            or count < 30
            or split != 2 * bs + 1
        ):
            continue
        if rest[-1] < minimum or len(q[sec]) != rest[-1]:
            continue
        data = [r[1:] for r in samples[sec] if r[0] == split]
        if len(data) < 28:
            continue
        pre, pending, transfer, queue = [st.fmean(x) for x in zip(*q[sec])]
        means = [st.fmean(x) / 1000 for x in zip(*data)]
        assert means[-2] == 0
        slow = st.fmean(x[-1] >= 12000 for x in data)
        out.append(
            (
                sec,
                role,
                (
                    bs,
                    nt / 1e6,
                    transfer,
                    pre,
                    pending,
                    queue,
                    *means[:5],
                    means[-1],
                    slow,
                ),
            )
        )
    return out


def compare(a, b, grain, treatment, low, high, start, end, role):
    dist = []
    for sequence in (a, b):
        groups = defaultdict(list)
        for sec, worker, v in sequence:
            if (
                not start <= sec < end
                or not low <= v[0] <= high
                or role not in ("both", worker)
            ):
                continue
            key = [v[0], int(v[1] * 1e6 / grain)]
            if treatment >= 1:
                key.append(round(v[2]))
            if treatment >= 2:
                key.append(round(v[3] * 10))
            groups[tuple(key)].append(v)
        dist.append(groups)
    common = sorted(dist[0].keys() & dist[1].keys())
    w = {k: min(len(g[k]) for g in dist) for k in common}
    total = sum(w.values())
    if not total:
        return
    print(grain, treatment, start, end, role, total, end="")
    for g in dist:
        averages = {k: [st.fmean(x) for x in zip(*g[k])] for k in common}
        print(
            " |",
            *(
                round(sum(w[k] * averages[k][idx] for k in common) / total, 5)
                for idx in range(13)
            ),
            end="",
        )
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs=12)
    parser.add_argument("--low", type=int, default=6)
    parser.add_argument("--high", type=int, default=6)
    parser.add_argument("--min-samples", type=int, default=2)
    parser.add_argument("--shared", type=int, nargs=2)
    args = parser.parse_args()
    groups = [
        read(args.files[i : i + 3], str(i // 3 % 2), args.min_samples)
        for i in range(0, 12, 3)
    ]
    a, b = groups[0] + groups[1], groups[2] + groups[3]
    print("eligible seconds", *(len(g) for g in groups))
    print(
        "context_bin, queue_adjustment, first, stop, worker, matched_seconds | rows context_M transfers prealloc_fraction pending queue target_ms draft_ms verify_ms other_ms gap_ms cycle_ms share_at_least_12_ms"
    )
    windows = [(0, 86400)]
    if args.shared:
        windows.append(tuple(args.shared))
    for start, end in windows:
        for grain in [131072, 262144, 524288]:
            for depth in range(3):
                for role in ["both", "0", "1"]:
                    compare(a, b, grain, depth, args.low, args.high, start, end, role)


if __name__ == "__main__":
    main()
