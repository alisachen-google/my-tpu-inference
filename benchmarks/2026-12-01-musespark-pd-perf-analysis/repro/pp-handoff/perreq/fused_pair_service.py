"""Compare PP and SP decode intervals on one device per decoder at matched sampled load.
Per completed step classify PJRT time since the previous completion, separating empty-queue
time. These intervals include dependencies and are not hardware cycle counts. One-second
binning is descriptive. The fused draft, target and block spec each have their own step marker. Run on the verified per-role logs from ubench-muse.
"""

import gzip
import math
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from decoder_gaps import BATCH, EXE, sec
from steady_window import samples


def service(p):
    """Accumulate time from one completion to the next, splitting out an empty queue."""
    name, role = p
    a, b = map(sec, Path("stall", name + ".collect.txt").read_text().split()[2:5:2])
    f = Path("stall", name + "." + role + ".gz")
    q = defaultdict(list)
    bins = defaultdict(Counter)
    prev = None
    with gzip.open(f) as src:
        for line in src:
            if (
                b"Decode batch" in line
                and b" TP0 " in line[:48]
                and line.startswith(b"[20")
            ):
                if m := BATCH.search(line):
                    q[sec(line[12:20])].append((int(m[1]), int(m[2])))
                continue
            if b"0x0x0_TC0)Executables" not in line or not (m := EXE.match(line)):
                continue
            s = sec(m[1])
            if not a <= s < b:
                continue
            t = s + int(m[2]) / 1e6
            if m[3] == b"Start":
                if int(m[5]) != 1:
                    continue
                k = "empty"
            else:
                n = m[4] or b""
                if n.startswith(b"unquant_"):
                    k = "unquant"
                elif n.startswith(b"dflash"):
                    k = "draft"
                elif n.startswith((b"spec_ops", b"block_spec_worker_")):
                    k = "spec"
                elif n.startswith(b"tt_jit_index_copy"):
                    k = "copy"
                else:
                    k = "other"
                if n.startswith(b"dflash_draft_worker_"):
                    bins[s]["steps"] += 1
                if k == "unquant":
                    bins[s]["unquant_parts"] += 1
            if prev is not None and t >= prev:
                bins[s][k] += (t - prev) * 1000
            prev = t
    return q, bins


def stats(group, weights):
    """Apply the same number of decode steps per retained bin in both arms."""
    v = Counter()
    for key, count in weights.items():
        c = group[key]
        scale = count / c["steps"]
        v.update({k: b * scale for k, b in c.items()})
    cols = ["unquant", "draft", "spec", "copy", "other", "empty"]
    return [
        round(v["steps"]),
        round(v["running"] / v["seconds"], 1),
        round(v["transfer"] / v["seconds"], 1),
        *[round(v[k] / v["steps"], 3) for k in cols],
        round(sum(v[k] for k in cols) / v["steps"], 3),
    ]


def combine(name, roles, left, right):
    """Join two TP0 logs to active streams across the shared wall-clock interval."""
    usage = defaultdict(Counter)
    for opened, done, _, prompt, _, ttft, _ in samples(name):
        a = opened / 1e9 % 86400 + ttft
        b = done / 1e9 % 86400
        for s in range(math.floor(a), math.ceil(b)):
            w = max(0, min(s + 1, b) - max(s, a))
            usage[s]["streams"] += w
            usage[s]["tokens"] += w * prompt / 1e6
    bins = defaultdict(Counter)
    for s in range(left, right):
        if not all(s in rows and data[s]["steps"] >= 15 for rows, data in roles):
            continue
        c = usage[s]
        running = []
        for rows, data in roles:
            c.update(data[s])
            r, x = map(mean, zip(*rows[s]))
            running.append(r)
            c["running"] += r
            c["transfer"] += x
        c["seconds"] = 1
        bins["raw"].update(c)
        if abs(c["running"] - c["streams"]) > 2:
            continue
        key = (round(c["running"] / 2), int(c["transfer"] // 12))
        bins["load", *key].update(c)
        key += (int(c["tokens"] * 2),)
        bins["context", *key].update(c)
        key += (int(abs(running[0] - running[1]) // 4),)
        bins["balance", *key].update(c)
    return bins


def analyze(names):
    one, two = names
    assert one != two
    times = [
        tuple(map(sec, Path("stall", n + ".collect.txt").read_text().split()[2:5:2]))
        for n in names
    ]
    assert all(b - a >= 3599 for a, b in times)
    left = max(a for a, _ in times) + 300
    right = min(a for a, _ in times) + 3500
    assert right > left
    with ProcessPoolExecutor(4) as pool:
        jobs = [
            [pool.submit(service, (n, role)) for role in ("decode", "decode2")]
            for n in names
        ]
        x, y = [
            combine(n, [j.result() for j in work], left, right)
            for n, work in zip(names, jobs)
        ]
    for data in (x, y):
        if (
            not data["raw"]["steps"]
            or abs(data["raw"]["unquant_parts"] / data["raw"]["steps"] - 1) >= 0.05
        ):
            raise ValueError("expected one target completion per fused draft")
    print(
        "arm matching steps running transfers unquant_ms draft_ms spec_ms copy_ms other_ms empty_ms total_ms"
    )
    for level in ("raw", "load", "context", "balance"):
        weights = {
            k: min(x[k]["steps"], y[k]["steps"])
            for k in x.keys() & y.keys()
            if (k if isinstance(k, str) else k[0]) == level
            and min(x[k]["seconds"], y[k]["seconds"]) >= 5
        }
        if weights:
            for n, data in zip(names, (x, y)):
                common = {"raw": data["raw"]["steps"]} if level == "raw" else weights
                print(n, level, *stats(data, common), flush=True)


if __name__ == "__main__":
    analyze(sys.argv[1:])
