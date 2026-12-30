"""Parse XPlane PP stage traces without double counting local TPU cores.

Pass an archive containing step-traces/<case>/plugins/profile runs. Generate
xplane_pb2 as in xplane_step43.py. Three profiled repetitions per executable
are separate from the timed host samples. A module is one local stage on a
single profiled chip. Op categories are attribution, not a wall time sum.
"""

import argparse
import json
import re
import statistics
import tarfile
from collections import defaultdict
from pathlib import Path

from xplane_pb2 import XSpace


def op_kind(name):
    head = name.split(" custom-call(", 1)[0]
    if name.startswith("%pp_ogate_fused"):
        return "standalone_gate"
    if name.startswith("%pp_dot_res_ws"):
        # Only the output projection also returns the router logits.
        return "projection" if re.search(r"f32\[\d+,256\]", head) else "other_dot"
    if name.startswith("%RPAm-"):
        return "swa" if "-sw" in head.split(" ", 1)[0] else "global"
    if name.startswith("%pp_qkvg"):
        return "qkvg"
    if name.startswith("%gmm_v2"):
        return "experts"
    return None


def core_steps(plane, steps, layers):
    modules, ops = [], []
    for line in plane.lines:
        if line.name not in ("XLA Modules", "XLA Ops"):
            continue
        for e in line.events:
            name = plane.event_metadata[e.metadata_id].name
            start = line.timestamp_ns * 1000 + e.offset_ps
            if line.name == "XLA Modules":
                if re.match(r"(ogate43|tile35|qtail44|vlane46|qguard47)_L\d+_split\d+_fwd\b", name):
                    modules.append((start, e.duration_ps))
            else:
                kind = op_kind(name)
                if kind:
                    ops.append((start, e.duration_ps, kind))
                    # Subset of the expert total, measured on each core
                    # before the cross-core maximum. Never add to experts.
                    if name.startswith("%gmm_v2-w2rp-sc-"):
                        ops.append((start, e.duration_ps, "expert_w2"))
    if len(modules) != steps:
        raise ValueError("missing or extra stages")
    out = []
    previous_end = -1
    for start, duration in sorted(modules):
        if duration <= 0 or start < previous_end:
            raise ValueError("invalid or overlapping stage interval")
        previous_end = start + duration
        group = defaultdict(list)
        intervals = []
        for t, d, k in sorted(ops):
            if not start <= t < previous_end:
                continue
            if d <= 0 or t + d > previous_end:
                raise ValueError("op partially outside stage")
            group[k].append(d)
            if k in ("standalone_gate", "projection"):
                intervals.append((t, t + d))
        count = len(group["standalone_gate"])
        if count not in (0, layers) or len(group["projection"]) != layers:
            raise ValueError("unexpected projection layout")
        row = {k: sum(v) for k, v in group.items()}
        # Take the interval union for the operation pair.
        busy = 0
        end = start
        for left, right in intervals:
            busy += max(0, right - max(left, end))
            end = max(end, right)
        row.update(stage=duration, gate_and_projection=busy)
        out.append((count, row))
    return out


def extract(space, steps=3, layers=8):
    if space.errors:
        raise ValueError("profiler errors")
    cores = {}
    for p in space.planes:
        if p.name in ("/device:TPU:0", "/device:TPU:1"):
            if p.name in cores:
                raise ValueError("duplicate core")
            cores[p.name] = core_steps(p, steps, layers)
    if len(cores) != 2:
        raise ValueError("need both cores")
    counts = {n for rows in cores.values() for n, row in rows}
    if len(counts) != 1:
        raise ValueError("different layouts across cores or steps")
    rows = list(cores.values())
    keys = set(rows[0][0][1])
    if any(set(x) != keys for a in rows for _, x in a):
        raise ValueError("inconsistent attribution")
    samples = {
        k: [round(max(a[i][1][k] for a in rows) / 1e6, 3) for i in range(steps)]
        for k in sorted(keys)
    }
    return {
        "sample_us": samples,
        "median_us": {k: statistics.median(v) for k, v in samples.items()},
        "standalone_calls": counts.pop(),
        "warnings": len(space.warnings),
    }


def summarize(archive):
    result = {}
    with tarfile.open(archive, "r|*") as t:
        for f in t:
            if not f.isfile() or not f.name.endswith(".xplane.pb"):
                continue
            path = Path(f.name).parts
            key = "/".join(path[1 : path.index("plugins")])
            if not key or key in result:
                raise ValueError("invalid profile key")
            result[key] = extract(XSpace.FromString(t.extractfile(f).read()))
    if not result:
        raise ValueError("no profiles")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    args = parser.parse_args()
    print(json.dumps(summarize(args.archive), indent=2, sort_keys=True))
