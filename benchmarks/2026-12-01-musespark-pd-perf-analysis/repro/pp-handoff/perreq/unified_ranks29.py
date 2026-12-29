"""Normalize AGG TPU intervals as draft -> target pairs on all eight ranks.

Use only the specified Dec 29 single-host program names and clock.
Outputs align to rank_landing.extract's first four columns and include the
following target program index. Flag any prefill before the next target by negating its draft split.
The matcher excludes cycles that include this prefill. Never sort by duration or match only synchronous samples.
"""

import gzip
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import orjson


def capture(f):
    with gzip.open(f) as g:
        x = orjson.loads(g.read())
    if isinstance(x, dict):
        x = x["traceEvents"]
    labels = {
        (e["pid"], e["tid"]): e["args"]["name"].split(":", 1)[1]
        for e in x
        if e.get("name") == "thread_name"
        and e["args"]["name"].startswith("tpu-execution:")
    }
    tracks = defaultdict(list)
    print("tracks", len(labels), flush=True)
    for e in x:
        if e.get("ph") != "X":
            continue
        name = e["name"]
        draft = name.startswith("ops_L483_split")
        if not draft and not name.startswith("ops_L1933_split"):
            continue
        key = (e["pid"], e["tid"])
        if key not in labels:
            continue
        t = e["ts"] % 86400000000
        start = int(t)
        split = int(name.split("split", 1)[1].split("_", 1)[0])
        tracks[labels[key]].append(
            (start, int(t + e["dur"]), -split if draft else split)
        )
    del x
    assert len(tracks) == 8
    return tracks


def pair(seq):
    seq.sort()
    out = []
    for i, (a, b, k) in enumerate(seq):
        if k >= 0:
            continue
        j = i + 1
        while j < len(seq) and seq[j][2] >= 17:
            j += 1
        if j < len(seq) and 0 < seq[j][2] < 17:
            c, d, q = seq[j]
            out.append((a, b, c, d, q, -k if j == i + 1 else k))
        else:
            out.append((a, b, 0, 0, 0, -k))
    return np.asarray(out, dtype=np.int64)


def normalize(f):
    tracks = capture(f)
    keys = sorted(tracks)
    assert keys[0] == "0x0x0_TC0"
    records = [pair(tracks[k]) for k in keys]
    ref = records[0]
    offsets = []
    for z in records:
        scores = []
        for off in range(-6, 7):
            a = max(0, -off)
            b = min(len(ref), len(z) - off)
            err = np.median(abs(ref[a:b:19, 0] - z[a + off : b + off : 19, 0]))
            scores.append((err, off))
        err, off = min(scores)
        assert err < 3000
        offsets.append(off)
    lo = max(0, -min(offsets))
    hi = min(len(z) - off for z, off in zip(records, offsets))
    cube = np.stack(
        [z[lo + off : hi + off] for z, off in zip(records, offsets)], axis=1
    )
    ok = np.ptp(cube[:, :, 5], axis=1) == 0
    print(
        "align",
        offsets,
        len(cube),
        int(ok.sum()),
        "complete",
        int(np.all(cube[:, :, 2] > 0, axis=1).sum()),
    )
    print(
        "skew_us", np.percentile(np.ptp(cube[:, :, 0], axis=1), [50, 90, 99, 99.9, 100])
    )
    assert ok.all()
    return cube


if __name__ == "__main__":
    c = normalize(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("xb") as out:
        np.save(out, c)
