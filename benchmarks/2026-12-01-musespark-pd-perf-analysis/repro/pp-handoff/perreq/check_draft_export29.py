"""Compare four directories of BF16-weight TP8 export records from draft_export29.py."""

import json
import sys
from pathlib import Path


def load(folder):
    out = {}
    for p in sorted(Path(folder).glob("*.micro")):
        for line in p.read_text().splitlines():
            if not line.startswith('{"tag":'):
                continue
            row = json.loads(line)
            k = row["b"], row["width"], row["kv"]
            assert k not in out
            out[k] = row
    return out


def verify(dirs, complete=True):
    base, refill, sliced, both = [load(d) for d in dirs]
    expected = {
        (b, w, kv)
        for w in [4, 8]
        for kv in ["bfloat16", "fp8_e4m3"]
        for b in range(1, 64 // w + 1)
    }
    present = expected.intersection(base, refill, sliced, both)
    print(
        "counts", [len(v) for v in [base, refill, sliced, both]], "common", len(present)
    )
    if complete:
        assert expected == set(base) == set(refill) == set(sliced) == set(both)
    for k in sorted(present):
        a, b, c, d = base[k], refill[k], sliced[k], both[k]
        assert len({x["tag"] for x in (a, b, c, d)}) == 4
        assert a["out"] == b["out"] == c["out"] == d["out"]
        for r in [a, b, c, d]:
            assert r["dtype"] == "bfloat16"
            assert r["scratch"] < r["budget"] <= 56 * 1024**2
            assert r["size"] > 0
        for k0 in ["scratch", "budget", "tiles", "bytes", "starts", "rows", "slice"]:
            assert a[k0] == b[k0] and c[k0] == d[k0]
        assert [a[f] for f in ["tiles", "bytes", "starts", "slice"]] == [
            285,
            1405091840,
            410,
            False,
        ]
        assert [c[f] for f in ["tiles", "bytes", "starts", "slice"]] == [
            255,
            1111490560,
            350,
            True,
        ]
        assert (
            (c["scratch"] - a["scratch"])
            == (c["budget"] - a["budget"])
            == 17 * a["rows"] * 128 * 4
        )
    for k0 in ["budget", "scratch", "size"]:
        print(
            k0,
            [
                max((z[k][k0] for k in present), default=0)
                for z in (base, refill, sliced, both)
            ],
        )


if __name__ == "__main__":
    verify(sys.argv[1:])
