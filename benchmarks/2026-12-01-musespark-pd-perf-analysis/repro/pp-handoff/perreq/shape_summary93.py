"""Summarize matched four-arm host times, one row per anonymous replay.

With --population, enter the number of eligible requests in each run, in
the same order as the inputs. Weight each run equally unless specified.
Pair every difference on the same input and allocation order. Intervals
resample rows separately per run. They describe this CPU replay only.
"""

import argparse
import json
from pathlib import Path
import numpy as np


def load(path):
    plain = {}
    extra = {}
    with path.open() as f:
        for s in f:
            if s.startswith("{"):
                rec = json.loads(s)
                ix = rec["i"]
                out = extra if rec["excess"] > 0 else plain
                if ix in out:
                    raise ValueError("duplicate")
                out[ix] = rec
    assert set(plain) == set(range(len(plain))) and plain
    for k, v in extra.items():
        assert v["shape"] == plain[k]["shape"]
        assert v["excess"] == v["shape"][0] // 256 * 256 - 256 - v["shape"][2]
    for k, v in plain.items():
        p, o, h = v["shape"]
        assert (
            0 < h == max(p - 2047, 0) // 256 * 256 and p // 256 * 256 - 256 > h
        ) == (k in extra)
    return plain, extra


def evaluate(groups, weights, stress, seed):
    rng = np.random.default_rng(seed)
    delta = []
    average = []
    held = over = 0
    bs = 0
    shapes = []
    times = []
    for (plain, extra), w in zip(groups, weights, strict=True):
        group = plain | extra if stress else plain
        arr = np.array([group[i]["ms"] for i in sorted(group)])
        rows = np.array([group[i]["shape"] for i in sorted(group)])
        assert (
            arr.shape == (len(rows), 4, 2)
            and np.isfinite(arr).all()
            and (arr > 0).all()
        )
        held += int(np.count_nonzero(rows[:, 2]))
        over += len(extra) if stress else 0
        shapes.append(rows)
        times.append(arr)
        average.append(w * arr.mean(0))
        diff = arr[:, 0:1, :] - arr[:, 1:, :]
        ix = rng.integers(len(arr), size=(5000, len(arr)))
        bs += w * diff.sum(2)[ix].mean(1)
        delta.append(diff)
    d = np.concatenate(delta)
    mean = np.sum(average, axis=0)
    print(
        "sample", len(d), "hold", held, "overlap", over, "control / key / slots / both"
    )
    print("mean", mean.sum(1).round(4).tolist(), "stages", mean.round(4).tolist())
    print(
        "diff",
        (mean[0].sum() - mean[1:].sum(1)).round(4).tolist(),
        "bootstrap",
        np.percentile(bs, [2.5, 97.5], axis=0).round(4).tolist(),
    )
    print("raw paired median diff", np.median(d.sum(2), axis=0).round(4).tolist())
    print("unweighted faster", (d.sum(2) > 0).sum(0).tolist())
    allshapes = np.concatenate(shapes)
    for desc, m in [
        ("short", allshapes[:, 0] < 32768),
        ("long", allshapes[:, 0] >= 262144),
        ("cold", allshapes[:, 2] == 0),
        ("held", allshapes[:, 2] > 0),
    ]:
        if m.any():
            print(
                desc,
                int(m.sum()),
                "unweighted mean diff",
                d[m].sum(2).mean(0).round(4).tolist(),
            )
    return mean


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--population", nargs="+", type=int)
    args = p.parse_args()
    values = [load(f) for f in args.runs]
    lengths = np.array(args.population or [len(g[0]) for g in values])
    assert len(lengths) == len(values) and np.all(lengths > 0)
    for stress in (False, True):
        for file, (plain, extra), pop in zip(args.runs, values, lengths, strict=True):
            group = plain | extra if stress else plain
            agg = np.mean([np.sum(v["ms"], axis=1) for v in group.values()], axis=0)
            print(
                file.stem,
                "stress" if stress else "seed",
                len(group),
                len(extra),
                agg.round(4).tolist(),
                round((agg[0] - agg[-1]) * pop / 1000, 3),
            )
        evaluate(values, lengths / lengths.sum(), stress, 3193)
