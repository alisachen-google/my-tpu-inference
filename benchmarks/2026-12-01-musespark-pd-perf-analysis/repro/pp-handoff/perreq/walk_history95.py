"""Four matched CPU timing arms with a modeled history of tree boundaries.

Run in the combined checkout with a trusted base checkout and an
anonymous input from origin95. The arms are baseline, offset walk,
checkpoint optimizations, and all three. Tree boundaries are hypotheses.
"""

import argparse
from array import array
import gc
import json
from pathlib import Path
import random

import numpy as np
import torch

from rebind92 import PAGE, CACHE, QUAL, alternate, step
from walk94 import get_versions, install, prepare, setup


def replay(a):
    old, new = get_versions(a.base)
    current = getattr(CACHE, QUAL)
    original = alternate(a.base)
    arms = [(old, original), (new, original), (old, current), (new, current)]
    rows = json.loads(a.data.read_text())
    if a.count:
        rows = rows[: a.count]
    rng = random.Random(a.seed)
    torch.set_num_threads(1)
    order = list(range(4))
    gc.collect()
    gc.disable()
    try:
        for i, (p, o, h, cuts) in enumerate(
            [[32769, 1025, 0, []], [131073, 1025, 122880, [65536, 66560, 120832]]] * 2
            + rows,
            start=-4,
        ):
            prompt = array("q", range(4000, 4000 + p))
            answer = array("q", range(1001, 1001 + o))
            length = p + o - 1
            places = list(range(1, (length + PAGE - 1) // PAGE + 1))
            rng.shuffle(places)
            slots = (
                (torch.tensor(places)[:, None] * PAGE + torch.arange(PAGE))
                .flatten()[:length]
                .to(torch.int32)
            )
            assert sorted(set(cuts)) == cuts and all(
                0 < v < h and v % PAGE == 0 for v in cuts
            )
            history = []

            def split(tree, prompt, count, cuts=cuts, history=history):
                history.append(prepare(tree, prompt, count, cuts))

            samples = np.zeros((4, 2))
            if i % 4 == 0:
                rng.shuffle(order)
            for n in order:
                funcs, method = arms[n]
                install(funcs)
                samples[n], receipt = step(
                    method, prompt, answer, slots, h or "cold", prepare=split
                )
                assert receipt == [h, int(n < 2), int(n < 2)], (i, n, h, receipt)
            order = order[1:] + order[:1]
            assert len(history) == (4 if h else 0) and all(
                x == history[0] for x in history
            )
            if i >= 0:
                print(
                    json.dumps(
                        dict(
                            i=i,
                            p=p,
                            o=o,
                            h=h,
                            depth=len(history[0]) if h else 0,
                            cuts=len(cuts),
                            ms=samples.tolist(),
                        )
                    ),
                    flush=True,
                )
            if i % 4 == 3:
                gc.collect(0)
            if i % 64 == 63:
                gc.collect()
    finally:
        install(new)
        setattr(CACHE, QUAL, current)
        gc.enable()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--seed", type=int, default=3195)
    p.add_argument("--count", type=int)
    with setup():
        replay(p.parse_args())
