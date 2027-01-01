"""Compare two-core global attention spans and per-request chunk arithmetic.

Only for the eight-layer TP8 test with global layers 1,5. Check the actual
number of rolling refill instructions on all cores against the Q8 schedule.
The local full-attention key and value payload is inferred from SAL FP8
geometry. This is not an HBM performance-counter measurement.
"""

from collections import defaultdict
import json
from pathlib import Path
import re
import tarfile
import sys
from xplane_regions81 import XSpace
from pp_tp_regions import windows


def shape(label):
    m = re.fullmatch(r"trace1/bench_(4|5)x8_([0-9_]+)", label)
    if not m:
        return None
    n = int(m[1])
    vals = list(map(int, m[2].split("_")))
    if len(vals) == 1:
        vals *= n
    if len(vals) != n or min(vals) < 0:
        raise ValueError(label)
    return vals


def counted(lengths):
    chunks = [(v + 1023) // 1024 for v in lengths]
    return sum(chunks), sum(max(0, v - 3) // 12 for v in chunks)


def each(path):
    with tarfile.open(path, "r|gz") as tar:
        for f in tar:
            if not f.isfile() or not f.name.endswith(".xplane.pb"):
                continue
            parts = Path(f.name).parts
            label = "/".join(parts[1 : parts.index("plugins")])
            vals = shape(label)
            if vals is None:
                continue
            if f.size > 256 * 1024**2:
                raise ValueError("unexpected size")
            x = XSpace.FromString(tar.extractfile(f).read())
            windows(x)
            groups = defaultdict(dict)
            chunks, expected = counted(vals)
            for p in x.planes:
                if p.name not in ("/device:TPU:0", "/device:TPU:1"):
                    continue
                a = defaultdict(list)
                for line in p.lines:
                    if line.name != "XLA TraceMe":
                        continue
                    for ev in line.events:
                        key = p.event_metadata[ev.metadata_id].name
                        if (
                            key not in ("attention", "chunk_loop", "kv_refill")
                            or not ev.duration_ps
                        ):
                            continue
                        t = line.timestamp_ns * 1000 + ev.offset_ps
                        a[key].append((t, t + ev.duration_ps))
                assert len(a["attention"]) == 24
                for i, (lo, hi) in enumerate(sorted(a["attention"])):
                    step, layer = divmod(i, 8)
                    ref = [(u, v) for u, v in a["kv_refill"] if lo <= u < v <= hi]
                    if layer not in (1, 5):
                        assert not ref
                        continue
                    loops = sorted(
                        (u, v) for u, v in a["chunk_loop"] if lo <= u < v <= hi
                    )
                    assert len(loops) == len(vals) and len(ref) == expected, (
                        label,
                        len(ref),
                        expected,
                    )
                    byreq = []
                    for j, (u, v) in enumerate(loops):
                        batch = [y - x for x, y in ref if u <= x < y <= v]
                        assert len(batch) == counted(vals[j : j + 1])[1]
                        byreq.append((u, v, sum(batch)))
                    groups[step, layer][p.name[-1]] = lo, hi, byreq
            assert len(groups) == 6
            for (step, layer), g in groups.items():
                assert set(g) == {"0", "1"}
                a, b, loops = zip(*g.values())
                assert min(b) > max(a)
                span = (max(b) - min(a)) / 1e6
                joined = list(zip(*loops, strict=True))
                overlap = [min(x[1], y[1]) - max(x[0], y[0]) for x, y in joined]
                active = sum(max(x[1], y[1]) - min(x[0], y[0]) for x, y in joined) / 1e6
                marked = sum(x[2] + y[2] for x, y in joined) / 2e6
                yield dict(
                    run=path.stem,
                    label=label,
                    layer=layer,
                    step=step,
                    n=len(vals),
                    tokens=sum(vals),
                    chunks=chunks,
                    refills=expected,
                    span=span,
                    loops=active,
                    shared=sum(overlap) / 1e6,
                    dispatch=marked,
                    tb=(2 * 2 * 2 * 64 * 1024) * chunks / 1e6 / span,
                )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        for x in each(Path(name)):
            print(json.dumps(x))
