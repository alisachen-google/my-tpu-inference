"""Prepare private trace arrays. No prompts, user IDs or outputs are exported."""

import sys
from pathlib import Path
import numpy as np
from satmodel30 import fit, routed


def write(stable, routes, qdir, out, name):
    data = np.load(stable / (name + ".stable.npy"), allow_pickle=False)
    cap = int(max(data[:, 2]))
    timing = fit(data, cap)
    omitted = []
    rows, zero = routed(name, routes, omitted, timed_routes=True)
    saved = {
        "fit": np.array(list(timing.values())),
        "omitted": len(omitted),
        "rank": sorted(rows),
    }
    for d, group in sorted(rows.items()):
        tag = ".decode" if d == 0 else ".decode" + str(d + 1)
        q = np.load(qdir / (name + tag + ".queue87.npy"), allow_pickle=False)
        assert np.all(np.diff(q[:, 0]) >= 0)
        t = np.array(
            [
                [x.start - zero, x.ttft, x.prompt, x.output, int(x.rate > 0)]
                for x in group
            ]
        )
        assert (t[:, 2:4] >= 0).all()
        saved["d%d" % d] = t
        saved["q%d" % d] = q
    np.savez_compressed(out / (name + ".input.npz"), **saved)
    print("ok", name, cap, len(omitted), sum(map(len, rows.values())), flush=True)


if __name__ == "__main__":
    stable, routes, qdir, out = map(Path, sys.argv[1:5])
    for name in sys.argv[5:] or sorted(
        f.name.split(".")[0] for f in stable.glob("*.stable.npy")
    ):
        if not (out / (name + ".input.npz")).exists():
            try:
                write(stable, routes, qdir, out, name)
            except (AssertionError, ValueError, FileNotFoundError) as e:
                print("skip", name, type(e).__name__, str(e)[:94], flush=True)
