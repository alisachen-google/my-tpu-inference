"""Collect operation counts from counter snapshots in local XPlane captures.

Only direct instruction counts in a three-step same-worker pair are compared.
A counter snapshot spans profiling overhead as well. Never turn wait counters
into disjoint fractions of kernel runtime.
"""

from pathlib import Path
import argparse
import json
import re
import tarfile
from xplane_pb2 import XSpace
from xplane_step43 import extract


def collect(buf):
    space = XSpace.FromString(buf)
    measure = extract(space)
    (plane,) = [p for p in space.planes if p.name == "/device:TPU:0"]
    (snapshot,) = [line for line in plane.lines if line.name == "counters_0"]
    selected = [{}, {}]
    for e in snapshot.events:
        tag = plane.event_metadata[e.metadata_id].name
        if "_TC_TCS_" not in tag:
            continue
        m = re.search(r"_DIE([01])_TC_TCS_.*_UNPRIVILEGED_COUNT_([A-Z0-9_]+)$", tag)
        if m is None:
            continue
        row = selected[int(m[1])]
        (v,) = e.stats
        if e.offset_ps or e.duration_ps or v.WhichOneof("value") != "uint64_value":
            raise ValueError("expected whole-profile snapshot")
        if m[2] in row:
            raise ValueError("duplicate field")
        row[m[2]] = v.uint64_value
    if not all(s and s["VECTOR_ISSUE"] > 0 and s["CYCLES"] > 0 for s in selected):
        raise ValueError("empty profile")
    if selected[0].keys() != selected[1].keys():
        raise ValueError("mismatched keys")
    return dict(measure=measure, counters=selected)


def archive(p):
    rows = {}
    with tarfile.open(p, "r|gz") as stream:
        for f in stream:
            if not f.isfile() or not f.name.endswith(".xplane.pb"):
                continue
            nm = Path(f.name)
            key = "/".join(nm.parts[1 : nm.parts.index("plugins")])
            if not key or key in rows or f.size > 256 * 1024**2:
                raise ValueError("invalid archive member")
            rows[key] = collect(stream.extractfile(f).read())
    if not rows:
        raise ValueError("empty archive")
    return rows


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("trace", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    rows = archive(args.trace)
    baseline = json.loads(args.previous.read_text())["traces"]
    if {k: v["measure"] for k, v in rows.items()} != baseline:
        raise ValueError("does not match original summary")
    with args.out.open("x") as f:
        json.dump(rows, f)
    print(args.out.name, len(rows), flush=True)


if __name__ == "__main__":
    main()
