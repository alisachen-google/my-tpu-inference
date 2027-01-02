"""Join a stage XPlane, its Perfetto export and the shape metadata.
Some exported HLO names have unescaped embedded double quotes. Scan only
complete selected kernel records by boundary, verify exact counts on both
cores and compare exact device times with XPlane for each selected event.
"""

import argparse
import csv
import gzip
import json
import re
import statistics
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

from xplane_pb2 import XSpace
from pp_stage_profile import run

EVENT = re.compile(
    r'^    "ph": "X", "cat": "kernel", "name": "(%RPAm-[^ ]+|\w+_L\d+_split\d+_fwd\(\d+\))[^\n]*", "pid": (\d+), "tid": (\d+),\n    "ts": [\d.]+, "dur": ([\d.]+),\n    "args": \{\n([^\n]+)\n    \}\n  \}',
    re.M,
)
TIME = re.compile(r'"device_(duration|offset)_ps": "(\d+)"')


def from_export(raw):
    spans = defaultdict(list)
    ops = defaultdict(list)
    found = 0
    clipped = []
    raw_events = []
    for m in EVENT.finditer(raw):
        label, pid, tid, duration, attrs = m.groups()
        clock = dict(TIME.findall(attrs))
        a = int(clock["offset"])
        d = int(clock["duration"])
        raw_events.append((label, a, d))
        if abs(float(duration) - d / 1e6) > 0.002:
            clipped.append(abs(float(duration) - d / 1e6))
        if label.startswith("%RPAm-"):
            found += 1
            if "-q512-k1024-sw2048-" in label:
                k = "swa"
            elif "-q1024-k1024-" in label and "-sw" not in label:
                k = "global"
            else:
                raise ValueError(label)
            ops[pid].append((a, a + d, k, d))
        else:
            spans[pid].append((a, a + d))
    assert found == raw.count('"name": "%RPAm-') == 384, found
    assert len(spans) == len(ops) == 2 and spans.keys() == ops.keys()
    values = defaultdict(list)
    for pid, rows in spans.items():
        assert len(rows) == 3
        for i, (a, b) in enumerate(sorted(rows)):
            values[("stage", i)].append(b - a)
            for k, n in [("swa", 48), ("global", 16)]:
                take = [
                    d
                    for left, right, kind, d in ops[pid]
                    if kind == k and a <= left < right <= b
                ]
                assert len(take) == n, (pid, i, k, len(take))
                values[(k, i)].append(sum(take))
    return (
        sorted(raw_events),
        (len(clipped), max(clipped, default=0)),
        {
            k: statistics.median(max(values[k, i]) for i in range(3)) / 1e6
            for k in ("stage", "global", "swa")
        },
    )


def from_plane(data):
    z = XSpace.FromString(data)
    assert not z.errors
    raw = []
    for p in z.planes:
        if p.name not in ("/device:TPU:0", "/device:TPU:1"):
            continue
        for line in p.lines:
            if line.name not in ("XLA Modules", "XLA Ops"):
                continue
            for ev in line.events:
                name = p.event_metadata[ev.metadata_id].name.split(" ", 1)[0]
                if not name.startswith("%RPAm-") and not re.fullmatch(
                    r"\w+_L\d+_split\d+_fwd\(\d+\)", name
                ):
                    continue
                stats = {
                    p.stat_metadata[v.metadata_id].name: getattr(
                        v, v.WhichOneof("value")
                    )
                    for v in ev.stats
                    if p.stat_metadata[v.metadata_id].name
                    in ("device_duration_ps", "device_offset_ps")
                }
                raw.append(
                    (name, stats["device_offset_ps"], stats["device_duration_ps"])
                )
    return sorted(raw)


def export(path):
    seen = {}
    plane = {}
    with tarfile.open(path, "r|gz") as t:
        for f in t:
            if not f.isfile():
                continue
            name = Path(f.name).parts[1]
            if f.name.endswith(".pt.trace.json.gz"):
                assert name not in seen
                seen[name] = from_export(
                    gzip.decompress(t.extractfile(f).read()).decode()
                )
            if f.name.endswith(".xplane.pb"):
                assert name not in plane
                plane[name] = from_plane(t.extractfile(f).read())
    assert plane.keys() == seen.keys()
    for key, (a, _, _) in seen.items():
        assert len(a) == 390
        assert a == plane[key], (
            key,
            len(a),
            len(plane[key]),
            str(set(a) - set(plane[key]))[:130],
            str(set(plane[key]) - set(a))[:130],
        )
    return seen


def logs(path):
    text = path.read_text()
    rows = [
        json.JSONDecoder().raw_decode(text[m.end() - 1 :])[0]
        for m in re.finditer(r"TILE_BENCH [{]", text)
    ]
    assert all(x["finite"] for x in rows)
    c = [x for x in rows if x["rank"] == 0 and x["tile"] == [0, 0]]
    assert c and len(c) * 16 == len(rows)
    for i, x in enumerate(c):
        n, seq, p = re.fullmatch(r"(\d+)x(\d+)@(\d+)(?:-q\d+)?", x["case"]).groups()
        count = int(seq)
        lengths = x.get("lengths") or [int(n) // count] * count
        assert len(lengths) == count and sum(lengths) <= int(n)
        yield i, (int(n), int(p), lengths)


def join(name, folder):
    (path,) = folder.rglob("trace.tgz")
    timing = export(path)
    shape = dict(logs(path.with_name("results.log")))
    assert len(shape) * 2 == len(timing)
    for z in run(name, path):
        records, (count, big), q = timing.pop(z["case"])
        delta = max(abs(z[k] - v) for k, v in q.items())
        assert len(records) == 390

        i = int(z["case"].split("_")[0][1:])
        n, p, lengths = shape[i]
        yield dict(
            run=name,
            case=i,
            arm=z["case"].split("_")[1],
            display_mismatches=count,
            max_display_delta_us=round(big, 6),
            compiled_rows=n,
            prefix=p,
            queries="+".join(map(str, lengths)),
            profile_calls=3,
            device_events_matched=len(records),
            max_xplane_duration_delta_us=round(delta, 6),
            stage_us=round(q["stage"], 6),
            global_us=round(q["global"], 6),
            swa_us=round(q["swa"], 6),
            **{k + "_us": z[k] for k in ("w13", "w2", "qkvg", "tail")},
            swa_pct=round(100 * q["swa"] / q["stage"], 4),
            global_pct=round(100 * q["global"] / q["stage"], 4),
        )
    assert not timing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", nargs="+", type=Path)
    opts = p.parse_args()
    out = None
    for f in opts.archives:
        for row in sorted(join(f.name, f), key=lambda z: z["case"]):
            if out is None:
                out = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                out.writeheader()
            out.writerow(row)


if __name__ == "__main__":
    main()
