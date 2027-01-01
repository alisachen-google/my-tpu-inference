"""Where would an extra window have to end? Bounds from earlier client turns.

Restrict prior starts to requests in the same source family for which the
first token was returned before this start. A source hash match is a proxy.
No prompt, hash, ID or per-request index leaves the process.
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import kvcauses as model
import numpy as np


def one(n, matched, clients, source, idx):
    m = np.load(matched / (n + ".matched.npy"))
    y = np.load(clients / (n + ".clients.npy"))
    data = []
    with (source / (n + ".jsonl")).open() as rows:
        for line in rows:
            z = json.loads(line)
            meta = z["metadata"]
            q = z.get("metrics") or {}
            t = int((q.get("input_sequence_length") or {}).get("value") or 0)
            if (
                meta.get("was_cancelled")
                or t <= 256
                or meta["benchmark_phase"] != "profiling"
            ):
                continue
            data.append(
                (
                    meta["request_start_ns"] / 1e9,
                    t,
                    meta["source_trace_id"],
                    idx.entry(meta),
                )
            )
    data.sort(key=lambda x: x[0])
    np.testing.assert_array_equal([[t, w] for t, w, _, _ in data], y[:, [1, 5]])
    family = defaultdict(list)
    watch = {x[0]: x for x in m if x[4] > x[3]}
    rows = []
    for j, (t, w, track, entry) in enumerate(data):
        if j in watch:
            _, _, isl, p, f, *_ = watch[j]
            assert w == isl
            history = [v for v in family[track] if y[v, 3] < t and data[v][1] >= f]
            best = [2**30] * 5
            for v in history:
                _, length, _, prev = data[v]
                end = (length // 256) * 256
                tail = end - f
                best[0] = min(best[0], tail)
                if not (
                    prev
                    and entry
                    and prev.get("h")
                    and entry.get("h")
                    and entry["in"]
                    and prev["in"]
                ):
                    continue
                span = 64 * model.shared(prev["h"], entry["h"])
                for k, u in enumerate(
                    [
                        span,
                        span * w / entry["in"],
                        span * length / prev["in"],
                        max(span * w / entry["in"], span * length / prev["in"], span),
                    ],
                    1,
                ):
                    if u >= f:
                        best[k] = min(best[k], tail)
            rows.append([f - p, f, p, *best])
        family[track].append(j)
    assert len(rows) == len(watch)
    a = np.asarray(rows, dtype=np.int64)
    for i, label in enumerate(["family", "raw", "new_scale", "old_scale", "either"]):
        for threshold in (0, 32768):
            q = a[a[:, 0] >= threshold]
            tail = q[:, 3 + i]
            for bound in (
                0,
                256,
                512,
                1024,
                2048,
                4096,
                8192,
                16384,
                32768,
                65536,
                131072,
                1048576,
            ):
                k = tail <= bound
                yield dict(
                    name=n,
                    source=label,
                    min_gap=threshold,
                    bound=bound,
                    branches=len(q),
                    gap=q[:, 0].sum(),
                    near=k.sum(),
                    mass=q[k, 0].sum(),
                    zero=q[k & (q[:, 2] == 0), 0].sum(),
                )


if __name__ == "__main__":
    idx = model.Trace()
    w = None
    for n in sys.argv[4:]:
        for x in one(n, *map(Path, sys.argv[1:4]), idx):
            if w is None:
                w = csv.DictWriter(sys.stdout, list(x), lineterminator="\n")
                w.writeheader()
            w.writerow(x)
