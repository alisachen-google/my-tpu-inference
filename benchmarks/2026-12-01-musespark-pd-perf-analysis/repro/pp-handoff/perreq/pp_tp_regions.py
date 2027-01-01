"""Measure exclusive region time on the slower local core in a TPU step.

Read paired profiles made with in-kernel step tracing. Attach each label
to its innermost parent, account for gaps, and keep the actual median
step. Use the same XSpace path as xplane_regions81.py.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
import re
import tarfile
from xplane_regions81 import XSpace, measure


def gaps(start, end, marks):
    roots = []
    for a, b, k in sorted(marks, key=lambda x: (x[0], -x[1])):
        if a < start or b > end or a == b:
            continue
        if not roots or roots[-1][1] <= a:
            roots.append((a, b, k))
    s = [(start, start, "start")] + roots + [(end, end, "end")]
    return [(u[2], v[2], round((v[0] - u[1]) / 1e6, 5)) for u, v in zip(s, s[1:])]


def split_regions(start, end, marks):
    if end <= start:
        raise ValueError("empty kernel")
    spent = Counter(kernel=end - start)
    raw = Counter()
    counts = Counter()
    stack = [(start, end, "kernel")]
    for lo, hi, name in sorted(marks, key=lambda m: (m[0], -m[1])):
        if hi <= start or lo >= end:
            continue
        if lo < start or hi > end or hi < lo or name == "kernel":
            raise ValueError("bad region")
        if hi == lo:
            continue
        while stack and stack[-1][1] <= lo:
            stack.pop()
        if not stack or hi > stack[-1][1]:
            raise ValueError("crossing spans")
        parent = stack[-1][2]
        counts[name] += 1
        raw[name] += hi - lo
        spent[parent] -= hi - lo
        spent[name] += hi - lo
        stack.append((lo, hi, name))
    assert sum(spent.values()) == end - start and min(spent.values()) >= 0
    return {
        "us": {k: v / 1e6 for k, v in spent.items()},
        "inclusive": {k: v / 1e6 for k, v in raw.items()},
        "count": dict(counts),
        "gaps": gaps(start, end, marks),
        "elapsed": (end - start) / 1e6,
    }


def windows(x):
    check = measure(x)
    if not check["measured"]:
        raise ValueError("partial regions")
    bycore = {}
    for p in x.planes:
        if p.name not in ("/device:TPU:0", "/device:TPU:1"):
            continue
        core = int(p.name[-1])
        marks = []
        ops = []
        for row in p.lines:
            if row.name not in ("XLA TraceMe", "XLA Ops"):
                continue
            for ev in row.events:
                name = p.event_metadata[ev.metadata_id].name
                t = row.timestamp_ns * 1000 + ev.offset_ps
                if row.name == "XLA TraceMe":
                    marks.append((t, t + ev.duration_ps, name))
                elif re.match(r"%muse_megakernel_r\d+_q\d+[.\s]", name):
                    ops.append((t, t + ev.duration_ps))
        assert len(ops) == 3 and core not in bycore
        bycore[core] = [
            dict(core=core, step=i, **split_regions(lo, hi, marks))
            for i, (lo, hi) in enumerate(sorted(ops))
        ]
        for got, ref in zip(bycore[core], check["cores"][core], strict=True):
            assert got["elapsed"] == ref["us"]["kernel"]
            for region in ("attention", "moe", "experts"):
                assert got["inclusive"][region] == ref["us"][region]
    slow = [
        max(pair, key=lambda r: r["elapsed"])
        for pair in zip(bycore[0], bycore[1], strict=True)
    ]
    middle = sorted(slow, key=lambda r: r["elapsed"])[1]
    assert middle["elapsed"] == check["middle"]["us"]["kernel"]
    return dict(middle=middle, slow=slow, cores=bycore)


def summarize(path):
    result = {}
    with tarfile.open(path, "r|gz") as tar:
        for f in tar:
            if not f.isfile() or not f.name.endswith(".xplane.pb"):
                continue
            parts = Path(f.name).parts
            label = "/".join(parts[1 : parts.index("plugins")])
            if not label or label in result or f.size > 256 * 1024**2:
                raise ValueError("invalid profile key or size")
            result[label] = windows(XSpace.FromString(tar.extractfile(f).read()))
    if not result:
        raise ValueError("empty profile")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    print(json.dumps(summarize(p.parse_args().archive), allow_nan=False))
