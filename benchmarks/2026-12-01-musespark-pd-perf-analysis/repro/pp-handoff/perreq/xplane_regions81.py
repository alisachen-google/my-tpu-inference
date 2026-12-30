"""Read coarse TP8 regions from paired step captures without double counting.

Count the slow local core per step. A complete 8-layer capture needs 8
attention, MoE and nested expert regions per step on each core. Missing
markers are kept as missing. This is a diagnostic, not a throughput score.
"""

from pathlib import Path
from collections import defaultdict, Counter
import argparse
import json
import re
import statistics
import tarfile
from xplane_pb2 import XSpace
from xplane_step43 import extract


def span(blocks):
    """Length of a union of half-open intervals, in picoseconds."""
    total = 0
    far = None
    for start, end in sorted(blocks):
        if start >= end:
            raise ValueError("bad duration")
        total += end - max(start, min(end, far)) if far is not None else end - start
        far = max(far, end) if far is not None else end
    return total


def breakdown(op, marks, layers):
    by_name = defaultdict(list)
    start, end = op
    for lo, hi, name in marks:
        if hi <= start or lo >= end:
            continue
        if lo < start or hi > end:
            raise ValueError("region crosses a kernel boundary")
        by_name[name].append((lo, hi))
    counts = Counter({name: len(intervals) for name, intervals in by_name.items()})
    if not all(counts[part] == layers for part in ("attention", "moe", "experts")):
        return dict(complete=False, counts=counts)
    attn = sorted(by_name["attention"])
    moe = sorted(by_name["moe"])
    experts = sorted(by_name["experts"])
    if not all(a <= c < d <= b for (a, b), (c, d) in zip(moe, experts)):
        raise ValueError("experts must be nested in corresponding MoE")
    if not all(b <= c for (a, b), (c, d) in zip(attn, moe)) or not all(
        b <= c for (a, b), (c, d) in zip(moe, attn[1:])
    ):
        raise ValueError("attention and MoE must be ordered and disjoint")
    order = sorted(attn + moe)
    if any(a >= b for a, b in order) or span(order) != sum(b - a for a, b in order):
        raise ValueError("overlap across layers")
    a = span(attn)
    m = span(moe)
    e = span(experts)
    duration = end - start
    p4 = by_name["ex_p4"]
    if span(experts + p4) != e:
        raise ValueError("expert pair outside expert loop")
    us = {
        k: v / 1e6
        for k, v in dict(
            kernel=duration,
            attention=a,
            moe=m,
            experts=e,
            moe_other=m - e,
            residual=duration - a - m,
            expert_p4=span(p4),
        ).items()
    }
    # FP8 experts at layer 0 and n-1, FP4 on the interior layers.
    layer_us = [
        dict(attention=(b - a) / 1e6, experts=(d - c) / 1e6)
        for (a, b), (c, d) in zip(attn, experts)
    ]
    return dict(complete=True, counts=counts, us=us, layers=layer_us)


def measure(x, layers=8):
    info = extract(x)
    if info["warnings"]:
        raise ValueError("capture has warnings")
    steps = {}
    for p in x.planes:
        if p.name not in ("/device:TPU:0", "/device:TPU:1"):
            continue
        ops = []
        regions = []
        for row in p.lines:
            if row.name not in ("XLA TraceMe", "XLA Ops"):
                continue
            for ev in row.events:
                label = p.event_metadata[ev.metadata_id].name
                t = row.timestamp_ns * 1000 + ev.offset_ps
                stop = t + ev.duration_ps
                if row.name == "XLA Ops" and re.match(
                    r"%muse_megakernel_r\d+_q\d+[.\s]", label
                ):
                    ops.append((t, stop))
                elif row.name == "XLA TraceMe" and label in (
                    "moe",
                    "attention",
                    "experts",
                    "ex_p4",
                    "ex_f8",
                ):
                    regions.append((t, stop, label))
        if len(ops) != 3:
            raise ValueError("three steps expected")
        steps[int(p.name[-1])] = [breakdown(o, regions, layers) for o in sorted(ops)]
    if not all(e["complete"] for s in steps.values() for e in s):
        return dict(
            measured=False, counts=[[e["counts"] for e in steps[i]] for i in (0, 1)]
        )
    slow = [
        max(pair, key=lambda d: d["us"]["kernel"]) for pair in zip(steps[0], steps[1])
    ]
    if any(
        abs(w["us"]["kernel"] - v) > 0.001
        for w, v in zip(slow, info["sample_us"]["core_max"])
    ):
        raise ValueError("local step duration disagrees")
    # Use the actual middle step so that displayed components sum exactly.
    middle = sorted(slow, key=lambda d: d["us"]["kernel"])[1]
    assert middle["us"]["kernel"] == statistics.median(r["us"]["kernel"] for r in slow)
    return dict(measured=True, middle=middle, slow=slow, cores=steps)


def summarize(p):
    result = {}
    with tarfile.open(p, "r|gz") as archive:
        for f in archive:
            if not f.isfile() or not f.name.endswith(".xplane.pb"):
                continue
            obj = Path(f.name)
            label = "/".join(obj.parts[1 : obj.parts.index("plugins")])
            if not label or label in result or f.size > 256 * 1024**2:
                raise ValueError("bad key or size")
            result[label] = measure(XSpace.FromString(archive.extractfile(f).read()))
    if not result:
        raise ValueError("no captures")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    print(json.dumps(summarize(p.parse_args().archive)))
