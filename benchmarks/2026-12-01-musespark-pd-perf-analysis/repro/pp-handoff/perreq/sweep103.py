import argparse
import json
import multiprocessing
from collections import Counter
from pathlib import Path

from base103 import Simple
from history103 import Online
from tree103 import Input, Model


def run(job):
    name, key, weight, duration, conditional, cap = job
    summary = Counter()
    for g in known[name]:
        strategy = (
            Online(key, weight, duration, conditional) if key != "base" else Simple()
        )
        result = Model(g, cap // 256, strategy).play()
        assert not result.get("over")
        summary.update(result)
    return dict(
        run=name,
        mode=key,
        weight=weight,
        horizon=duration,
        conditional=conditional,
        cap=cap,
        **summary,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--horizon", type=int, default=30)
    p.add_argument("--cap", type=int, default=6614784)
    p.add_argument("--weights", nargs="+", type=int, default=[90])
    p.add_argument("--cond", nargs="+", type=int, default=[0, 1])
    p.add_argument(
        "--modes",
        nargs="+",
        default="length output delta dur work hits count gap rate growth context tempo pair all".split(),
    )
    a = p.parse_args()
    known = {
        path.stem: [Input(g) for g in json.loads(path.read_bytes())] for path in a.paths
    }
    tasks = [(name, "base", 0, a.horizon, 0, a.cap) for name in known]
    tasks.extend(
        (name, k, w, a.horizon, b, a.cap)
        for k in a.modes
        for w in a.weights
        for b in a.cond
        for name in known
    )
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        for x in pool.imap_unordered(run, tasks):
            print(json.dumps(x, separators=(",", ":")), flush=True)
