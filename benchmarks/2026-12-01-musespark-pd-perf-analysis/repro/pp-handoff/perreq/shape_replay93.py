"""Four-arm CPU replay using anonymous rows from shape_export93.

Reconstruct an independent D tree for every length triple. One scenario
only seeds the logged hold. In an additional stress scenario seed up to
one page before the prompt end whenever the window capped a nonzero hold.
The second scenario is not an observation about the actual tree.
Run with the same trusted worktrees as rebind92.
"""

import argparse
import gc
import json
import random
from array import array
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rebind92 import (
    CACHE,
    PAGE,
    QUAL,
    alternate,
    cp,
    fixture,
    floor,
    pd,
    step,
    tail_start,
)


def measure(a):
    rng = random.Random(a.seed)
    original = getattr(CACHE, QUAL)
    arms = [alternate(path) for path in (a.base, a.key, a.slots)] + [original]
    torch.set_num_threads(1)
    rows = np.load(a.input, allow_pickle=False)
    if a.count:
        rows = rows[: a.count]
    assert len(rows) > 0 and rows.shape[1] == 3
    order = list(range(4))
    count = 0
    gc.collect()
    gc.disable()
    try:
        for i, shape in enumerate(
            [[32769, 1025, 0], [131073, 1025, 122880]] * 2 + rows.tolist(), start=-4
        ):
            p, o, h = map(int, shape)
            assert p >= PAGE and o >= 1 and h % PAGE == 0 and 0 <= h <= tail_start(p)
            prompt = array("q", range(4000, 4000 + p))
            answer = array("q", range(1001, 1001 + o))
            length = p + o - 1
            m = (length + PAGE - 1) // PAGE
            pages = list(range(1, m + 1))
            rng.shuffle(pages)
            slots = (
                (torch.tensor(pages)[:, None] * PAGE + torch.arange(PAGE))
                .flatten()[:length]
                .to(torch.int32)
            )
            cases = [h]
            if 0 < h == tail_start(p) and floor(p) - PAGE > h:
                cases.append(floor(p) - PAGE)
            if rng.random() < 0.5:
                cases.reverse()
            for seed_len in cases:
                if count % 4 == 0:
                    rng.shuffle(order)
                times = np.zeros((4, 2))
                marks = [None] * 4
                for arm in order:
                    times[arm], marks[arm] = step(
                        arms[arm], prompt, answer, slots, seed_len or "cold"
                    )
                assert marks == [
                    [h, 1, 1],
                    [h, 1, 1],
                    [h, int(seed_len > h), 0],
                    [h, int(seed_len > h), 0],
                ], (i, shape, seed_len, marks)
                if i >= 0:
                    print(
                        json.dumps(
                            dict(
                                i=i, shape=shape, excess=seed_len - h, ms=times.tolist()
                            )
                        ),
                        flush=True,
                    )
                order = order[1:] + order[:1]
                count += 1
            if i % 4 == 3:
                gc.collect(0)
            if i % 64 == 63:
                gc.collect()
    finally:
        setattr(CACHE, QUAL, original)
        gc.enable()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "key", "slots", "input"):
        p.add_argument(name, type=Path)
    p.add_argument("--count", type=int)
    p.add_argument("--seed", type=int, default=3193)
    a = p.parse_args()
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=PAGE)
    )
    original = pd.SWAComponent.create_match_validator

    def validate(comp, *args, **kwargs):
        return pd._create_swa_match_validator(original, comp, *args, **kwargs)

    checkpoint = CACHE.checkpoint

    def check(cache, req, **kwargs):
        return cp.dram_offload_hooks._checkpoint(checkpoint, cache, req, **kwargs)

    with (
        patch.object(pd.SWAComponent, "create_match_validator", validate),
        patch.object(CACHE, "checkpoint", check),
    ):
        measure(a)
