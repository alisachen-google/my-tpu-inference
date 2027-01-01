"""Make one joint private page index for both workers. Run next to perreq/.
Never publish the resulting addresses, samples, timestamps or indices.
"""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import reload53
from phase_tail30 import route_index
from pp_route_bracket import bounded_routes
from pp_spill_threshold import logged, spill
from prep98 import prepare
from retention53 import tasks
from segment66 import compact


def build(n, work, events, folder):
    profile = Path("perreq") / (n + ".jsonl")
    log = events / n / "router.log"
    history = logged(log)
    idx = route_index(events / n)
    routed = bounded_routes(profile, log, include_time=True)
    with patch.object(reload53, "routes", bounded_routes):
        groups, stats = tasks(n, work, events)
    old = json.loads((work / (n + ".d98")).read_bytes())
    assert len(old) == len(groups) == 2
    good = sum(len(j[1]) for j in old)
    assert stats["offers"] == stats["inside"] == good and not stats["unmapped"]
    micros = {t * 1.0e6: d for t, d in routed.items()}
    assert len(micros) == len(routed) >= good
    data = [v for group in groups for v in group]
    with TemporaryDirectory(dir=folder) as temp:
        u = Path(temp) / "private"
        u.write_text(json.dumps([compact(data)], separators=(",", ":")))
        ((sizes, joint),) = prepare(u, profile)
    assert len(joint) == good
    routes = []
    offset = 0
    for side, g in enumerate(groups):
        other, rows = old[side]
        assert len(g) == len(rows)
        for raw, row in zip(g, rows, strict=True):
            day = joint[offset]
            assert day[:6] == row[:6]
            assert sum(sizes[k] for k in day[-1]) == sum(other[k] for k in row[-1])
            key = raw[0][1]
            c = micros.pop(key)
            assert idx[c["decision"]] == side
            h = history[str(c["room"])]
            stamp = c["decision_ns"] / 1.0e3
            if h is None:
                item = [-1, -1, -1, -1]
            else:
                here, there, moved, age = h
                assert spill(here, there, age) == moved
                item = [int(moved), here, there, min(age, 86400.0)]
            routes.append([side, stamp, *item])
            offset += 1
    assert len(routes) == good
    with (folder / (n + ".both")).open("x") as f:
        json.dump(
            dict(routes=routes, sizes=sizes, rows=joint, split=len(groups[0])),
            f,
            separators=(",", ":"),
            allow_nan=False,
        )
    print(n, len(sizes), good, sum(v[2] == 1 for v in routes), flush=True)


if __name__ == "__main__":
    work, events, folder = map(Path, sys.argv[1:4])
    for n in sys.argv[4:]:
        if not (folder / (n + ".both")).exists():
            build(n, work, events, folder)
