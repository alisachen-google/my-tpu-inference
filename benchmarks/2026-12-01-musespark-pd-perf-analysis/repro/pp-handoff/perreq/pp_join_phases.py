"""Pair first PP admission and store-offer timestamps with routed clients."""

import sys
from pathlib import Path
import numpy as np
from pp_room_phases import build


def phases(name, path, clocks, routes, scratch):
    t, s = build(name, (clocks, routes, scratch), 0.025)
    night = min(x.start for x in t.values()) // 86400 * 86400
    matches = {
        t[k].start - night: (ph[0] + ph[1], sum(ph[:4])) for k, (ph, *_) in s.items()
    }
    base = np.load(path / (name + ".input.npz"), allow_pickle=False)
    out = {}
    miss = 0
    count = 0
    for d in base["rank"]:
        a = base["d%d" % d]
        v = np.array([matches.get(x[0], (np.nan, np.nan)) for x in a]) + a[:, :1]
        miss += int(np.isnan(v[:, 0]).sum())
        count += len(a)
        out["d%d" % d] = v
    print(name, "phase input", count, "missing", miss)
    np.savez_compressed(path / (name + ".phase.npz"), **out)


if __name__ == "__main__":
    path, clocks, routes, scratch = map(Path, sys.argv[1:5])
    for f in sorted(path.glob("*.input.npz")):
        name = f.name.split(".")[0]
        if not (path / (name + ".phase.npz")).exists():
            phases(name, path, clocks, routes, scratch)
