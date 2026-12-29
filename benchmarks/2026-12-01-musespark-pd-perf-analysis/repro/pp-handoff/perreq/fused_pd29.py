"""Compare Exos unified, disaggregated fused and BF16 decoder cycles.

Run in pjun29 under the private directory used for pjrt_submission29.
The latter produces the parent directory BF16 and unified inputs. For
each nickname TAG, keep the client as ../jx29TAG.r28 and the Perfetto
export under ../peer-29-raw/peer29TAG/debugging/perfetto. Link the gzip
decoder logs to $BASE/stall/jx29TAG.decode{,2,3}.gz as applicable.
Run --extract once, then --rebuild for a fresh join, or no flags for
the saved tables. The split IDs and caps apply to these profiles only.
"""

import argparse
import collections
import gzip
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import orjson

from chip_time29 import window
from compare_decodes import queues
from host_phases29 import EXTRA, phases
from load_programs import load_samples
from pjrt_submission29 import COLS, EXAMPLE, normalize, normalized, parse, timings

TAGS = ["aaf0", "98d8", "ad39", "hop", "high"]
HEADER = [
    "sec",
    "bs",
    "nt",
    "obs",
    "count",
    *COLS,
    *EXTRA,
    "pre",
    "pend",
    "tr",
    "ready",
]


def tracks(tag):
    name = "jx29" + tag
    loc = Path("..", "peer-29-raw", "peer29" + tag, "debugging/perfetto/trace.json.gz")
    lo, hi = np.array(window("../" + name)) * 1e6
    with gzip.open(loc) as g:
        data = orjson.loads(g.read())
    if isinstance(data, dict):
        data = data["traceEvents"]
    labels = {}
    for e in data:
        if e.get("name") == "thread_name" and e["args"]["name"].startswith(
            "tpu-execution:"
        ):
            proc = e["pid"].split("/")[0]
            m = re.search(r"-(decode|prefill)-(\d+)$", proc)
            if m:
                labels[e["pid"], e["tid"]] = (
                    m[1],
                    int(m[2]),
                    e["args"]["name"].split(":", 1)[-1],
                )
    print(
        name,
        len(data),
        "ranks",
        collections.Counter((r, x) for r, x, k in labels.values()),
        flush=True,
    )
    seconds = collections.defaultdict(collections.Counter)
    counts = collections.defaultdict(collections.Counter)
    rows = collections.defaultdict(list)
    for ev in data:
        if ev.get("ph") != "X":
            continue
        t = ev["ts"]
        if t < lo - 1e6 or t > hi + 1e6:
            continue
        key = (ev["pid"], ev["tid"])
        if key not in labels:
            continue
        role, proc, core = labels[key]
        op, d = ev["name"], ev["dur"]
        seconds[role][op] += d
        counts[role][op] += 1
        if role == "decode" and core == "0x0x0_TC0":
            rows[(proc, "tc0")].append((t, op, d))
        if role == "decode" and op.startswith(("ops_L1933_split", "ops_L483_split")):
            split = int(op.split("split", 1)[1].split("_", 1)[0])
            rows[proc, core].append(
                (
                    int(t % 86400000000),
                    int(t % 86400000000 + d),
                    -split if op.startswith("ops_L483_") else split,
                )
            )
    del data
    for role in counts:
        print(
            role,
            [
                (key, round(d / 1e6, 1), counts[role][key])
                for key, d in seconds[role].most_common(17)
            ],
            flush=True,
        )
    for (p, k), v in rows.items():
        v.sort()
        stub = name + ".decode" + (str(p + 1) if p else "")
        if k == "tc0":
            with gzip.open(stub + ".events.gz", "wb", compresslevel=1) as f:
                f.write(orjson.dumps(v))
        else:
            np.save(stub + "." + k + ".npy", np.array(v, dtype=np.int64))


def pair(arr):
    idx = np.flatnonzero(arr[:, 2] < 0)
    j = np.minimum(idx + 1, len(arr) - 1)
    good = arr[j, 2] >= 0
    out = np.column_stack([arr[idx, :2], arr[j, :2], arr[j, 2], -arr[idx, 2]])
    out[~good, 2:5] = 0
    return out


def build(stub):
    ls = sorted(Path(".").glob(stub + ".*TC?.npy"))
    assert len(ls) == 8
    raw = [np.load(f) for f in ls]
    targets = raw[0][raw[0][:, 2] >= 0]
    base = int(targets[:, 2].min()) - 1
    t = targets[:, 0] // 1000000
    ms = [pair(r) for r in raw]
    base_ts = ms[0][:, 0]
    off = []
    for z in ms:
        scores = []
        for u in range(-4, 5):
            left = max(0, -u)
            right = min(len(base_ts), len(z) - u)
            q = np.abs(z[left + u : right + u : 23, 0] - base_ts[left:right:23])
            scores.append((np.median(q), u))
        diff, u = min(scores)
        assert diff < 2500
        off.append(u)
    lo = max(0, -min(off))
    hi = min(len(z) - u for z, u in zip(ms, off))
    tr = np.stack([z[lo + u : hi + u] for z, u in zip(ms, off)], axis=1)
    ok = tr[:, :, 2].min(1) > 0
    print(
        stub, base, off, len(tr), ok.sum(), Counter(targets[:, 2].tolist()), flush=True
    )
    assert np.all(np.ptp(tr[ok, :, 4] - tr[ok, 0:1, 4], axis=0) == 0)
    sd, fd, _k, vd = normalize(stub, tr)
    st, ft, u, vt = normalize(stub, tr, True)
    print("matched hosts", vd.sum(), vt.sum(), flush=True)
    assert vd.all() and np.array_equal(vt, ok)
    assert np.all(u[ok] == tr[ok, 0, 4])
    z = tr[:, 0, 2] // 1000000
    yi = z[ok]
    assert np.all(np.diff(yi) >= 0)
    m = ok[:-1] & ok[1:] & (z[:-1] == z[1:]) & (u[1:] == u[:-1])
    # An optional decode-side prefill uses an extra Muse program. Skip
    # only interrupted intervals, retaining the other cycles of a second.
    with gzip.open(stub + ".events.gz") as fh:
        local = np.asarray(
            [
                int(t % 86400000000)
                for t, op, d in orjson.loads(fh.read())
                if op.startswith("muse_spark_L244_split")
            ],
            dtype=np.int64,
        )
    assert np.all(np.diff(local) >= 0)
    ix = np.searchsorted(local, tr[:, 0, 2], side="left")
    i = np.flatnonzero(m & (ix[:-1] == ix[1:]))
    print(
        stub,
        "local",
        len(local),
        "stable split interruptions",
        m.sum() - len(i),
        flush=True,
    )
    q = np.column_stack((timings(tr, fd, ft, i), phases(tr, sd, fd, st, ft, i)))
    assert np.allclose(q[:, 4], q[:, len(COLS)] + q[:, len(COLS) + 4])
    logs = load_samples(stub + ".live.gz")
    qs = queues(stub + ".live.gz")
    name = stub.split(".")[0]
    x0, x1 = np.array(window("../" + name)) % 86400
    left, right = int(np.ceil(x0)), int(np.floor(x1))
    rows = []
    split = Counter()
    for sec, (vals) in sorted(logs.items()):
        if not (left <= sec < right):
            continue
        running, nt, _pre = zip(*vals, strict=True)
        if min(running) != max(running) or min(running) < 1 or np.mean(nt) <= 0:
            continue
        s0, s1 = np.searchsorted(t, [sec, sec + 1])
        steps = targets[s0:s1, 2]
        if len(steps) < 30 or np.ptp(steps):
            continue
        split[(running[0], steps[0].item())] += 1
        if steps[0] - base != running[0]:
            continue
        lo, hi = np.searchsorted(z[i], [sec, sec + 1])
        if hi - lo < 25 or (u[i[lo:hi]] != steps[0]).any():
            continue
        assert len(qs[sec]) == len(vals)
        tail = np.mean(qs[sec], 0)
        rows.append(
            [sec, running[0], np.mean(nt), len(vals), hi - lo, *q[lo:hi].mean(0), *tail]
        )
    print(
        "distribution", split, "stable", len(rows), sum(r[4] for r in rows), flush=True
    )
    assert all(int(y) - int(x) == base for x, y in split)
    data = np.array(rows)
    np.save(stub + ".boundaries29.npy", data)
    return data


def standard(stub):
    # Existing BF16 and unified inputs have exact matched seconds already.
    tr, sd, fd, _, st, ft, u, valid = normalized(stub)
    agg = stub.endswith(".unified")
    z = tr[:, 0, 2] // 1000000
    m = valid[:-1] & valid[1:] & (z[1:] == z[:-1]) & (u[1:] == u[:-1])
    if agg:
        m &= np.all(tr[1:, :, 5] > 0, axis=1)
    i = np.flatnonzero(m)
    q = phases(tr, sd, fd, st, ft, i)
    ref = np.load(stub + ".submit29.npy")
    if ref.shape[1] == 5 + len(COLS) + 4:
        tail = ref[:, -4:]
        ref = ref[:, :-4]
    elif agg:
        tail = np.zeros((len(ref), 4))
    else:
        raw = np.load(stub + ".split29.npy")
        assert np.array_equal(ref[:, 0], raw[:, 0])
        tail = raw[:, -6:-2]
    out = []
    for sec, _, _, _, count, *_rest in ref:
        a, b = np.searchsorted(z[i], [sec, sec + 1])
        assert b - a == count
        out.append(q[a:b].mean(0))
    data = np.column_stack((ref, out, tail))
    assert np.allclose(data[:, 9], data[:, 20] + data[:, 24])
    assert data.shape[1] == len(HEADER)
    np.save(Path(stub).name + ".boundaries29.npy", data)


def extract(stub):
    parse(stub, fused=True, capture_log=True)


def stubs(tags):
    return [
        f.name[:-3]
        for tag in tags
        for f in sorted(
            Path(os.environ["BASE"], "stall").glob("jx29" + tag + ".decode*.gz")
        )
    ]


def read(name):
    if name == "agg":
        seq = EXAMPLE[:1]
    elif name in ["pp", "sp"]:
        seq = EXAMPLE[1:3] if name == "pp" else EXAMPLE[3:]
    else:
        prefix = "ex29-pp" + name[1:] + "-1" if name.startswith("@") else "jx29" + name
        seq = sorted(
            str(f).split(".boundaries")[0]
            for f in Path(".").glob(prefix + ".decode*.boundaries29.npy")
        )
        assert 2 <= len(seq) <= 3, name
    x = np.concatenate([np.load(s + ".boundaries29.npy") for s in seq])
    assert x.shape[1] == len(HEADER)
    return x


def match(arrays, lo, hi, clock=(0, 86400), obs=2, width=262144, trbin=0, queue_keys=0):
    assert not (trbin and queue_keys)
    bins = []
    for x in arrays:
        g = defaultdict(list)
        for r in x:
            if not (lo <= r[1] <= hi and r[3] >= obs and clock[0] <= r[0] < clock[1]):
                continue
            key = (int(r[1]), int(r[2] // width))
            if trbin:
                key += (int((r[-2] + 0.5) // trbin),)
            if queue_keys >= 1:
                key += (round(r[-2]),)
            if queue_keys >= 2:
                key += (round(r[-3]),)
            if queue_keys >= 3:
                key += (round(r[-4] * 20),)
            g[key].append(r)
        bins.append(g)
    keys = sorted(set.intersection(*(set(g) for g in bins)))
    if not keys:
        return 0, []
    w = [min(len(g[k]) for g in bins) for k in keys]
    res = [
        np.average([np.mean(g[k], 0) for k in keys], weights=w, axis=0) for g in bins
    ]
    return sum(w), [dict(zip(HEADER, x, strict=True)) for x in res]


def show(
    names,
    rows=(1, 6),
    clock=(0, 86400),
    obs=2,
    width=262144,
    trbin=0,
    columns=None,
    queue_keys=0,
):
    columns = columns or [
        "bs",
        "nt",
        "wall",
        "main",
        "draft",
        "transitions",
        "submit_t",
        "late_t",
        "tr",
        "before_d",
        "before_t",
    ]
    w, result = match(
        [read(n) for n in names], *rows, clock, obs, width, trbin, queue_keys
    )
    print(rows, clock, obs, width, trbin, queue_keys, "weight", w, *columns)
    for n, r in zip(names, result):
        print(n, *[round(r[c].item() / (1e6 if c == "nt" else 1), 3) for c in columns])


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--tags", nargs="+", default=TAGS)
    p.add_argument(
        "--pilot", nargs="*", help="Optional previously extracted local BF16 stubs"
    )
    args = p.parse_args()
    if args.extract:
        for tag in args.tags:
            tracks(tag)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(extract, stubs(args.tags)))
    if args.extract or args.rebuild:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(build, stubs(args.tags)))
            list(pool.map(standard, ["../" + s for s in EXAMPLE] + (args.pilot or [])))
    for level in range(4):
        show(
            ["sp", "pp"],
            (1, 3),
            (49103, 52322),
            queue_keys=level,
            columns=[
                "bs",
                "nt",
                "pre",
                "pend",
                "tr",
                "wall",
                "main",
                "draft",
                "transitions",
                "d_before_scheduling",
                "d_first",
                "d_skew",
                "d_span",
                "t_before_scheduling",
            ],
        )
    show(["agg", *args.tags, "pp", "sp"])
    if "aaf0" in args.tags:
        show(["agg", "aaf0", "pp", "sp"])
        for r in [(1, 3), (4, 6), (1, 6)]:
            for trbin in [0, 4]:
                show(["aaf0", "pp", "sp"], r, (50182, 51410), trbin=trbin)
