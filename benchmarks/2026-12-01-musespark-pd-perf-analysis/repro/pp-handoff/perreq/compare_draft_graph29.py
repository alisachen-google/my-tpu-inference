"""Audit matching Pallas graphs from the parent and candidate.

Two positional arguments each name a file or glob of JSON lines from
the graph probe. All 48 batch, dtype and verify-width combinations
must be present exactly once on each side. No TPU performance estimate.
"""

import json
import sys
from collections import Counter
from glob import glob


def load(pattern):
    out = {}
    for fn in glob(pattern):
        with open(fn) as f:
            for line in f:
                row = json.loads(line)
                shape = tuple(row["shape"])
                assert shape not in out
                out[shape] = row
    return out


def compare(before, after):
    expected = {
        (q, t, w)
        for t in ["bfloat16", "fp8_e4m3"]
        for w in [4, 8]
        for q in range(1, 64 // w + 1)
    }
    assert set(before) == set(after) == expected
    count = Counter()
    for k in sorted(expected):
        _, dtype, _ = k
        a, b = before[k], after[k]
        for tag in ["equations", "ops", "dots"]:
            assert a[tag] == b[tag], (k, tag)
        ev = list(zip(a["events"], b["events"], strict=True))
        assert all(m[:2] == n[:2] for m, n in ev)
        assert all(m == n for m, n in ev if m[0] == "dma_wait")
        advances = [m[2] - n[2] for m, n in ev if m[0] == "dma_start"]
        initial = 6 if dtype == "bfloat16" else 4
        assert len(advances) == (410 if dtype == "bfloat16" else 285)
        assert advances[:initial] == [0] * initial and min(advances[initial:]) > 0
        count[(dtype, len(advances), len(advances) - initial)] += 1
    print("dtype / weight DMAs / starts earlier, number of profiles", dict(count))


if __name__ == "__main__":
    compare(load(sys.argv[1]), load(sys.argv[2]))
