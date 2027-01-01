"""Join logged diagnostics to unambiguous first chunks. No request IDs persisted.

From the directory containing stall/, pass the parsed directory, output
directory and job names. Needs .steps, .runs.tsv, .batch.tsv and .recomp.tsv.
"""

import gzip
import re
import sys
from pathlib import Path

import numpy as np
from pp_ratio_budget import ORDER
from rowfit29 import inputs, model, solve, validate_repeats


def recover(name, base):
    log = Path("stall", name + ".prefill.gz")
    ladder, slope = model(log)
    src = str(base / name)
    x, starts, short, probes = inputs(src, log)
    bounded = solve(x, starts, short, probes, 20, 72, 0, True)
    relaxed = solve(x, starts, short, probes, 24, 96, 0, False)
    assert len(bounded) == len(relaxed) == len(x)
    for i in range(len(x)):
        assert bounded[i] <= relaxed[i]
    validate_repeats(src, x, relaxed)
    owners = []
    for i in range(len(x)):
        choices = {tuple(sorted(b)) for b in relaxed[i]}
        if len(choices) == 1:
            only = next(iter(choices))
            assert len(only) == x[i, 1] and sum(w for p, w, j in only) == x[i, 2]
            owners.extend((i, p, t, k) for p, t, k in only)
    return dict(x=x, owners=np.asarray(owners), ladder=ladder, slope=slope)


def tracks(path, x):
    devices = {k: [] for k in ORDER}
    with path.open() as f:
        for line in f:
            if not line.rstrip().endswith("_fwd"):
                continue
            dev, launch, left, right, name = line.rstrip().split("\t")
            if not name.startswith(("unquant_", "muse_spark_")):
                continue
            devices[dev].append((float(launch), float(left), float(right)))
    assert len(set(map(len, devices.values()))) == 1
    dev = np.stack([sorted(devices[k], key=lambda v: v[1]) for k in ORDER], axis=1)
    (starts,) = np.where(abs(dev[:, 0, 0] - x[0, 0]) < 0.000001)
    (first,) = starts
    assert first >= 12
    t = dev[first : first + len(x)]
    assert abs(t[:, 0, 0] - x[:, 0]).max() < 0.000001
    assert abs((t[:, :, 2] - t[:, :, 1]) * 1000 - x[:, 10:]).max() < 0.006
    prev = dev[first - 1 : first - 1 + len(x), :, 2]
    inp = np.column_stack((dev[first - 12 : first - 12 + len(x), 7, 2], t[:, :7, 2]))
    base = np.maximum(prev, inp)
    gap = t[:, :, 1] - base
    duration = t[:, :, 2] - np.maximum(base, t[:, :, 1])
    print(
        path.stem,
        len(x),
        round(gap[:, 0].min(), 5),
        round(gap[:, 1:].min(), 5),
        round(duration.min(), 5),
        "negative",
        (gap[:, 0] < -0.0001).sum(),
        (gap[:, 1:] < -0.0001).sum(),
        (duration < 0).sum(),
        flush=True,
    )
    assert np.all(gap >= 0)
    return t[:, :, 2], duration, gap


def gather(name, base, memo):
    records = [
        v.split()
        for v in (base / (name + ".recomp.tsv")).read_text().splitlines()
        if v.split()[2] == "0"
    ]
    r = np.load(memo / (name + ".rows.npz"))
    idx = {j: (i, p, w) for i, p, w, j in reversed(r["owners"]) if j > 0}

    k = 0
    rows = []
    fields = [
        "isl",
        "full_kv_hit",
        "host_promised",
        "host_loaded",
        "prefix",
        "uncached",
    ]
    seen = set()
    with gzip.open(Path("stall", name + ".prefill.gz"), "rb") as f:
        for line in f:
            if b"Recompute diag:" not in line or b" PP0 " not in line[:47]:
                continue
            z = dict(re.findall(r"(\w+)=(\S+)", line.decode(errors="ignore")))
            o = records[k]
            k += 1
            assert [
                z[v] for v in ["rid", "isl", "prefix", "uncached", "host_loaded"]
            ] == [o[i] for i in [4, 5, 6, 7, 9]]
            key = int(o[0])
            if key not in idx or z["rid"] in seen:
                continue
            seen.add(z["rid"])
            i, p, w = idx[key]
            if int(z["prefix"]) != p:
                continue
            rows.append([i, w, *[int(z[v]) for v in fields]])
    assert k == len(records)
    data = np.array(rows)
    return data


if __name__ == "__main__":
    base, out = map(Path, sys.argv[1:3])
    for n in sys.argv[3:]:
        data = recover(n, base)
        np.savez(out / (n + ".rows.npz"), **data)
        ends, cost, lag = tracks(base / (n + ".runs.tsv"), data["x"])
        assert np.all(cost > 0) and np.all(lag >= 0)
        np.savez(out / (n + ".pp.npz"), ends=ends, cost=cost, lag=lag)
        d = gather(n, base, out)
        np.save(out / (n + ".diag.npy"), d)
        print(
            n,
            len(d),
            sum(d[:, 5] > d[:, 4]),
            int(np.maximum(d[:, 5] - d[:, 4], 0).sum()),
            flush=True,
        )
