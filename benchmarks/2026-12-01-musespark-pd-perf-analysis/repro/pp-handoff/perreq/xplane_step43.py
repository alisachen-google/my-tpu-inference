"""Summarize the two local TPU core streams in a Muse step profile.

Generate xplane_pb2 with protoc from OpenXLA's
third_party/tsl/tsl/profiler/protobuf/xplane.proto and include it on
PYTHONPATH. Only the profiled chip is in scope. Do not generalize these
three additional steps to a serving percentile or the whole TP group.
"""

import argparse
import json
import re
import statistics as stats
import tarfile
from collections import defaultdict
from pathlib import Path

from xplane_pb2 import XSpace


def extract(xspace, expected_steps=3):
    if xspace.errors:
        raise ValueError("profiler reported errors")
    sets = {}
    for p in xspace.planes:
        if p.name not in ("/device:TPU:0", "/device:TPU:1"):
            continue
        if p.name in sets:
            raise ValueError("repeated core")
        groups = defaultdict(list)
        for line in p.lines:
            if line.name not in ("XLA Ops", "XLA Modules"):
                continue
            for e in line.events:
                name = p.event_metadata[e.metadata_id].name
                if line.name == "XLA Ops" and re.match(
                    r"%muse_megakernel_r\d+_q\d+[.\s]", name
                ):
                    group = "op"
                elif (
                    line.name == "XLA Modules" and "bench_muse_megakernel_step_" in name
                ):
                    group = "module"
                else:
                    continue
                if e.duration_ps <= 0:
                    raise ValueError("invalid event duration")
                groups[group].append(
                    (line.timestamp_ns * 1000 + e.offset_ps, e.duration_ps)
                )
        if (
            len(groups["op"]) != expected_steps
            or len(groups["module"]) != expected_steps
        ):
            raise ValueError("missing steps on a profiled core")
        ops = sorted(groups["op"])
        modules = sorted(groups["module"])
        for (t, d), (u, f) in zip(ops, modules):
            if t < u or t + d > u + f:
                raise ValueError("op must fall within the corresponding module")
        sets[p.name] = [t for t, d in ops], [d for t, d in ops], [d for u, d in modules]
    if len(sets) != 2:
        raise ValueError("expected two local TPU streams")
    left, right = (sets[k] for k in sorted(sets))
    # Compare corresponding steps, without treating the two streams as
    # independent measurements or adding overlapping module and op times.
    fields = dict(tc0=left[1], tc1=right[1])
    fields["core_max"] = [max(a, b) for a, b in zip(left[1], right[1])]
    fields["core_abs_delta"] = [abs(a - b) for a, b in zip(left[1], right[1])]
    fields["module_max"] = [max(a, b) for a, b in zip(left[2], right[2])]
    data = {key: [round(x / 1e6, 3) for x in vals] for key, vals in fields.items()}
    return dict(
        sample_us=data,
        median_us={key: stats.median(vals) for key, vals in data.items()},
        warnings=len(xspace.warnings),
    )


def summarize(archive):
    rows = {}
    with tarfile.open(archive, "r|*") as tar:
        for f in tar:
            if not f.isfile() or not f.name.endswith(".xplane.pb"):
                continue
            name = Path(f.name)
            key = "/".join(name.parts[1 : name.parts.index("plugins")])
            if not key or key in rows or f.size > 256 * 1024**2:
                raise ValueError("ambiguous profile or unexpected profile size")
            x = XSpace.FromString(tar.extractfile(f).read())
            rows[key] = extract(x)
    if not rows:
        raise ValueError("no XPlane profiles")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.archive), indent=2, sort_keys=True))
