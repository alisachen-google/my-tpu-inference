"""Use actual TraceMe siblings to separate time inside and between expert pairs."""

from pathlib import Path
import tarfile
from collections import Counter, defaultdict
import json
import sys
from xplane_regions81 import XSpace
from pp_tp_regions import windows


def components(x):
    for p in x.planes:
        if p.name not in ("/device:TPU:0", "/device:TPU:1"):
            continue
        marks = []
        for line in p.lines:
            if line.name != "XLA TraceMe":
                continue
            for e in line.events:
                if e.duration_ps == 0:
                    continue
                k = p.event_metadata[e.metadata_id].name
                t = line.timestamp_ns * 1000 + e.offset_ps
                marks.append((t, t + e.duration_ps, k))
        marks.sort(key=lambda x: (x[0], -x[1]))
        spans = [(a, b) for a, b, k in marks if k == "experts"]
        assert len(spans) == 24
        idx = 0
        for i, (a, b) in enumerate(spans):
            while marks[idx][0] < a:
                idx += 1
            assert marks[idx][2] == "experts"
            idx += 1
            inside = []
            prev = a
            while idx < len(marks) and marks[idx][0] < b:
                lo, hi, k = marks[idx]
                idx += 1
                if hi <= prev:
                    continue
                assert lo >= prev and hi <= b
                inside.append((k, (lo - prev) / 1e6, (hi - lo) / 1e6))
                prev = hi
            inside.append(("end", (b - prev) / 1e6, 0))
            assert abs(sum(s + t for k, s, t in inside) - (b - a) / 1e6) < 1e-6
            yield int(p.name[-1]), i // 8, i % 8, a, b, inside


def records(path):
    with tarfile.open(path, "r|gz") as tar:
        for f in tar:
            if not f.isfile() or not f.name.endswith(".xplane.pb"):
                continue
            parts = Path(f.name).parts
            label = "/".join(parts[1 : parts.index("plugins")])
            if not label.startswith(("trace1/bench_4", "trace1/bench_5")):
                continue
            x = XSpace.FromString(tar.extractfile(f).read())
            windows(x)
            for c, s, layer, a, b, regions in components(x):
                yield [path.stem, label, c, s, layer, a, b, regions]


def traffic(kind):
    """Bytes requested by the four weight/scale slabs of a single local expert."""
    h = 4096
    inner = 512
    group = 256
    packed = {"fp8": 4, "fp4": 8}[kind]
    scales = (h // group, inner // group) if kind == "fp4" else (2, 2)
    return 4 * ((h // packed) * 2 * inner + (inner // packed) * h) + 2 * (
        scales[0] * 2 * inner + scales[1] * h
    )


def count_pairs(marks):
    # A short p4 or p8 region is the drain of the preceding loop.
    # Reject ambiguous captures and nonmatching marker sequences.
    counts = Counter()
    pending = None
    work = defaultdict(float)
    for name, gap, dur in marks:
        if gap < 0 or dur < 0:
            raise ValueError("negative interval")
        work["gaps"] += gap
        if pending and pending != name:
            raise ValueError("missing pair drain")
        if name in ("ex_full", "ex_c8"):
            counts[name] += 1
            work[name] += dur
        elif name in ("ex_p4", "ex_p8"):
            if dur > 1:
                pending = name
                counts[name] += 1
                work[name] += dur
            elif dur > 0 and dur < 0.1 and pending == name:
                pending = None
                counts["drain_" + name] += 1
                work["drains"] += dur
            else:
                raise ValueError("unexpected duration or drain")
        elif name != "end" or dur != 0:
            raise ValueError(name)
    if pending:
        raise ValueError("no final drain")
    distinct = (
        counts["ex_full"] + counts["ex_c8"] + 2 * (counts["ex_p4"] + counts["ex_p8"])
    )
    if not 0 < distinct <= 256:
        raise ValueError("number of distinct experts")
    return distinct, counts, work


def per_chip(path):
    cells = defaultdict(dict)
    for name, label, c, s, layer, a, b, marks in records(path):
        key = name, label, s, layer
        assert c not in cells[key]
        dist, counts, work = count_pairs(marks)
        assert abs(sum(work.values()) - (b - a) / 1e6) < 1e-6
        cells[key][c] = (a, b, dist, counts, work)
    for (name, label, s, layer), entries in cells.items():
        kind = "fp8" if layer in (0, 7) else "fp4"
        assert set(entries) == {0, 1}
        a, b, n, counts, work = zip(*entries.values())
        assert min(b) > max(a) and len(set(n)) == 1
        if kind == "fp8":
            assert all(x["ex_full"] == n[0] for x in counts)
        else:
            assert all(x["ex_p4"] > 0 for x in counts)
        # Include all time between the earliest entry and latest exit, both cores.
        # A full FP4 prologue has room for six prefetched experts. FP8 uses two.
        span = (max(b) - min(a)) / 1e6
        overlap = (min(b) - max(a)) / 1e6
        payload = sum(n) * traffic(kind)
        startup = 2 * (6 if kind == "fp4" else 2) * traffic(kind)
        yield dict(
            name=name,
            label=label,
            step=s,
            layer=layer,
            kind=kind,
            distinct=n[0],
            span=span,
            overlap_pct=100 * overlap / span,
            mb=payload / 1e6,
            tb_s=payload / span / 1e6,
            adjusted_tb_s=(payload - startup) / span / 1e6,
            gap_us=sum(w["gaps"] for w in work) / 2,
            totals=[dict(w) for w in work],
            counts=[dict(cc) for cc in counts],
        )


if __name__ == "__main__":
    for path in sys.argv[1:]:
        for row in per_chip(Path(path)):
            print(json.dumps(row))
