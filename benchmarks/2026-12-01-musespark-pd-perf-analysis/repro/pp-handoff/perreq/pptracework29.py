"""Independently compare forward per-stage intervals with raw PJRT Perfetto records."""

import gzip
import os
import re
import sys
from pathlib import Path

import orjson
from ppstep_lib import is_fwd, load_runs

from trip29 import ORDER


def events(file):
    p = "sglang-server-0-0-exos"
    seq = {name: [] for name in ORDER}
    data = orjson.loads(gzip.open(file, "rb").read())
    ts = {
        q["tid"]: q["args"]["name"].split(":")[-1]
        for q in data
        if q.get("pid") == p
        and q.get("name") == "thread_name"
        and re.fullmatch(r"tpu-execution:.*_TC[01]", q["args"]["name"])
    }
    assert set(ts.values()) == set(ORDER) and len(ts) == 8
    for q in data:
        if q.get("pid") != p or q.get("ph") != "X" or q["tid"] not in ts:
            continue
        label = q["name"].removeprefix("tt_jit_")
        if is_fwd(label):
            seq[ts[q["tid"]]].append([q["ts"] % 86400000000, q["dur"], label])
    del data
    for s in seq.values():
        s.sort()
    return seq


if __name__ == "__main__":
    for n in sys.argv[1:]:
        p = Path(n + ".tracefw29")
        if not p.exists():
            p.write_bytes(
                orjson.dumps(
                    events(Path(os.environ["H"]) / "stall" / (n + ".trace.json.gz"))
                )
            )
        ev = orjson.loads(p.read_bytes())
        logs = load_runs(n + ".runs.tsv")
        steps = [r.split() for r in open(n + ".steps")]
        print(n, len(steps), flush=True)
        base = [[q for q in logs[k] if is_fwd(q[3])] for k in ORDER]
        cut = min(map(len, base))
        base = [z[-cut:] for z in base]
        (pos,) = [
            i for i, q in enumerate(base[0]) if round(q[0], 6) == float(steps[0][0])
        ]
        for t, rank in zip(ORDER, base):
            timed = rank[pos : pos + len(steps)]
            # Require a unique matching sequence of exact split IDs and completion timestamps
            lo = round(timed[0][2] * 1e6)
            print(t, len(ev[t]), "starts", ev[t][0][2], flush=True)
            candidates = [
                j for j, (a, d, v) in enumerate(ev[t]) if abs(a + d - lo) < 1000
            ]
            assert candidates, (n, t, lo)
            (j,) = candidates
            selected = ev[t][j : j + len(timed)]
            assert len(timed) == len(selected) == len(steps)
            assert all(x[3] == y[2] for x, y in zip(timed, selected))
            ending = [
                abs(round(x[2] * 1e6) - y[0] - y[1]) for x, y in zip(timed, selected)
            ]
            assert max(ending) < 1000
            timed_dur = [round((x[2] - x[1]) * 1e6) for x in timed]
            direct = [q[1] for q in selected]
            assert max(abs(t - u) for t, u in zip(timed_dur, direct)) <= 2
            print(
                "end drift us",
                max(ending),
                "max dur diff us",
                max(abs(t - u) for t, u in zip(timed_dur, direct)),
                "total s",
                round(sum(timed_dur) / 1e6, 4),
                round(sum(direct) / 1e6, 4),
                flush=True,
            )
