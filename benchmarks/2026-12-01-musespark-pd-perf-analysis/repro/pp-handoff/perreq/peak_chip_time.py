"""Print measured TPU costs on the two 1P2D peaks and the 250 point.

Run in a directory with peer.r28, peer28-perfetto.json.gz and each
<name>.r28 client export. BASE/stall contains <name>.trace.json.gz.
Use only the builds in the report, since split IDs identify program types.
Pass a subset of labels to process only those profiles. No clock matching.
"""

import json
import sys
from pathlib import Path

from chip_time29 import account, capture, client, window

NAMES = ("peer", "f28-pp80-1", "f29-pp88-1", "f29-pp80-1", "f29-pp76-1")


def metrics(name, record):
    rows = client(name)
    outputs = sum(q.output for q in rows)
    fresh = sum(q.new for q in rows)
    total = sum(q.total for q in rows)
    t0, t1 = window(name)
    assert 3599 <= t1 - t0 < 3660
    c = record["counts"]
    assert all(c[k] > 0 and c[k] % 8 == 0 for k in ("draft", "target"))
    assert abs(c["draft"] - c["target"]) <= 8
    assert c["P"] > 0
    if name == "peer":
        assert c["P"] == 3380 * 8
    u = account(name, name, record)
    v = account(name, name, record, count="total")
    out = {
        "n": len(rows),
        "output": outputs,
        "total": total,
        "fresh": fresh,
        "calls": c["target"] // 8,
        "generated_per_call": outputs * 8 / c["target"],
        "per_output": u,
        "per_total": v,
        "window_s": t1 - t0,
    }
    for k in ("target", "draft"):
        out[k + "_ms"] = record["ops"][k] / c[k] / 1000
    return out


def run(names):
    for n in names:
        assert n in NAMES
        file = Path("peer28-perfetto.json.gz") if n == "peer" else None
        record = capture(n, single_host_trace=file)[n]
        print("MEASURED", n, json.dumps(metrics(n, record), sort_keys=True), flush=True)


if __name__ == "__main__":
    run(sys.argv[1:] or NAMES)
