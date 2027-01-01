"""Collect on-device per-layer region tags for paired expert programs."""

from pathlib import Path
import sys
import tarfile
import re
import json
from pp_tp_regions import XSpace, windows


def collect(spec):
    with tarfile.open(spec, "r|gz") as tar:
        for f in tar:
            if not f.isfile() or not f.name.endswith(".xplane.pb"):
                continue
            parts = Path(f.name).parts
            v = parts[parts.index("plugins") - 2 : parts.index("plugins")]
            if v[0] != "trace1" or not re.match("bench_[45]x8_", v[1]):
                continue
            x = XSpace.FromString(tar.extractfile(f).read())
            chk = windows(x)
            for p in x.planes:
                if p.name not in ("/device:TPU:0", "/device:TPU:1"):
                    continue
                core = int(p.name[-1])
                records = []
                for row in p.lines:
                    if row.name != "XLA TraceMe":
                        continue
                    for ev in row.events:
                        name = p.event_metadata[ev.metadata_id].name
                        ts = row.timestamp_ns * 1000 + ev.offset_ps
                        if name == "experts" or name.startswith("ex_"):
                            records.append((ts, ts + ev.duration_ps, name))
                records.sort(key=lambda t: (t[0], -t[1]))
                spans = []
                prev = -1
                for s, e, name in records:
                    if name == "experts":
                        assert s >= prev
                        start = s
                        prev = e
                        spans.append([e - s, []])
                    elif name != "ex_setup":
                        assert e <= prev and start <= s, name
                        spans[-1][1].append((s - start, e - s, name))
                assert len(spans) == 24
                for i in range(3):
                    sub = spans[8 * i : 8 * (i + 1)]
                    r = chk["cores"][core][i]
                    assert (
                        abs(sum(t[0] for t in sub) / 1e6 - r["inclusive"]["experts"])
                        < 1e-5
                    )
                    yield [Path(spec).stem, v[1], core, i, r["elapsed"], sub]


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        for r in collect(spec):
            print(json.dumps(r, separators=(",", ":")))
