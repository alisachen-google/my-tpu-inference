"""Review private GSM8K captures and time adjacent TP decode programs.

Reads sanitized prediction records and an answer map locally. Never emits a
question, model response, or prompt key. Only strict-match extracts are
available, so flexible extraction cannot be evaluated from these captures.
Use --profiles with the eight-rank rank29 and PJRT arrays described in
rank_landing.py and pjrt_submission29.py. The two inputs use the same
checkpoint and model geometry. Program numbers are local to a build.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np


def clean(value):
    if not value:
        return None
    for pattern in (r",", r"\$", r"(?s).*#### ", r"\.$"):
        value = re.sub(pattern, "", value.lower())
    return value


def score(path, gold):
    with path.open("rb") as f:
        rows = [json.loads(line) for line in f]
    keys = [r["key"] for r in rows]
    if len(keys) != 1319 or set(keys) != gold.keys() or len(set(keys)) != len(keys):
        raise ValueError("Require 1,319 unique scored requests")
    if any(r["attempts"] != 1 or "error" in r for r in rows):
        raise ValueError("Check failed or retried requests before reporting")
    return {r["key"]: r for r in rows}


def compare(left, right, gold):
    rows = []
    for key, a in left.items():
        b = right[key]
        if a["isl"] != b["isl"]:
            raise ValueError("Mismatched input lengths")
        rows.append([int(clean(v["pick"]) == gold[key]) for v in (a, b)])
    arr = np.array(rows)
    changes = arr[:, 1] - arr[:, 0]
    n = len(changes)
    # Sample a paired accuracy difference by its three sufficient counts.
    probs = np.bincount(changes + 1, minlength=3) / n
    counts = np.random.default_rng(35).multinomial(n, probs, size=100000)
    diff = (counts[:, 2] - counts[:, 0]) * 100 / n
    return dict(
        correct=arr.sum(axis=0).tolist(),
        capped=[sum(r["finish"] == "length" for r in arm.values()) for arm in (left, right)],
        lost=int((changes < 0).sum()),
        gained=int((changes > 0).sum()),
        delta_pp=float(changes.mean() * 100),
        ci95_pp=np.quantile(diff, [0.025, 0.975]).tolist(),
    )


def steady_cycles(tr, draft, target, ok, maximum_ms):
    """Filter to two consecutive fully matched steps running the same programs."""
    starts = tr[:, :, 2].max(axis=1)
    same = (draft[1:] == draft[:-1]) & (target[1:] == target[:-1])
    duration = np.diff(starts)
    m = (duration > 0) & (duration < maximum_ms * 1000)
    i = np.flatnonzero(ok[:-1] & ok[1:] & same & m)
    j = i + 1
    a, e = starts[i], starts[j]
    b = tr[i, :, 3].max(axis=1)
    c, d = tr[j, :, 0].max(axis=1), tr[j, :, 1].max(axis=1)
    if not np.all((a <= b) & (b <= c) & (c <= d) & (d <= e)):
        raise ValueError("Overlap or out-of-order track")
    phases = np.stack((e - a, b - a, d - c, c - b + e - d), axis=1) / 1000
    return target[i], phases


def timings(path, maximum_ms):
    from pjrt_submission29 import normalized

    tr, _, _, k, _, _, u, ok = normalized(str(path))
    if tr.shape[1:] != (8, 6):
        raise ValueError("Expected eight ranks and six timestamps per step")
    labels, phases = steady_cycles(tr, k, u, ok, maximum_ms)
    if not len(labels):
        raise ValueError("No valid stable steps")
    programs, counts = np.unique(labels, return_counts=True)
    dominant = int(programs[np.argmax(counts)])
    v = phases[labels == dominant]
    names = ["step", "target", "draft", "other"]
    return dict(
        complete_pairs=len(phases),
        dominant=dominant,
        cycles=len(v),
        mean_ms=dict(zip(names, v.mean(0).tolist())),
        median_ms=dict(zip(names, np.median(v, axis=0).tolist())),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gold", type=Path)
    ap.add_argument("control", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--profiles", type=Path)
    ap.add_argument("--maximum-ms", type=float, default=50)
    args = ap.parse_args()
    gold = json.loads(args.gold.read_bytes())
    paths = args.control, args.candidate
    left, right = [score(p, gold) for p in paths]
    print(json.dumps(compare(left, right, gold)))
    if args.profiles:
        for p in paths:
            result = timings(args.profiles / (p.stem + ".decode"), args.maximum_ms)
            print(p.stem, json.dumps(result))


if __name__ == "__main__":
    main()
