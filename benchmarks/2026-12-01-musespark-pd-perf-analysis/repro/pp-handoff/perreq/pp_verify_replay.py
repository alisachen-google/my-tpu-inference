"""Count verification-plan uploads using a private stable30 interval sample.

The prompt lengths, observed concurrency, interval lengths and program
changes come from the trace. Page IDs, commit sizes and positions within
the initial page are simulated. Use with the candidate serving tree and
the per-request diagnostics directory on PYTHONPATH. Logs are aggregate.
"""

import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from pp_staging_cycles import spans
from sglang_tpu.experimental.speculative.spec_ops import _plan_rows
from sglang_tpu.experimental.speculative.spec_utils import BlockVerifyPlanCache


def stream(rows, size, count, page, width, rng):
    """Simulate independent discontiguous physical page maps for each stream."""
    # Randomize the first rows and constrain their sum modulo the page to
    # the observed sum. No actual slot numbers are required.
    base = rng.integers(0, page, size=rows)
    base[-1] = (size - base[:-1].sum()) % page
    base += page * ((size - base.sum()) // (rows * page))
    n = (count * width + 2 * width) // page + 3
    pages = rng.permutation(np.arange(rows * 2 * n) + 1).reshape(2, rows, n)
    advance = rng.integers(1, width + 1, size=(count, rows))
    start = base // page
    for i in range(count):
        loc = base[:, None] + np.arange(width * 2)[None, :]
        idx = loc // page - start[:, None]
        physical = [
            table[np.arange(rows)[:, None], idx] * page + loc % page for table in pages
        ]
        plan = torch.from_numpy(np.concatenate([*physical, base[:, None]], axis=1))
        base = base + advance[i]
        yield plan, torch.from_numpy(base)


def report(args):
    rng = np.random.default_rng(args.seed)
    x = np.load(args.stable)
    assert args.width > 0 and args.page >= 2 * args.width
    torch.set_num_threads(1)
    cache = BlockVerifyPlanCache()
    counts = Counter()
    for worker in sorted(set(x[:, 0])):
        rows = x[x[:, 0] == worker]
        ids = spans(rows)
        cuts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(rows)]
        for a, b in zip(cuts[:-1], cuts[1:], strict=True):
            if b - a < 5 or rows[a, 2] != args.rows:
                continue
            # Reload at a new episode, even if the synthetic offsets coincide.
            cache = BlockVerifyPlanCache()
            prev = None
            counts["episodes"] += 1
            for src, seq in stream(
                args.rows, int(rows[a, 3]), b - a, args.page, args.width, rng
            ):
                actual = cache.upload(src, 2, args.rows, "cpu")
                counts["steps"] += 1
                counts["reuse"] += int(actual is prev)
                counts["ordinary"] += int(actual[0, -1].item() != -1)
                prev = actual
                if counts["steps"] <= args.check:
                    out = _plan_rows(actual, 2, seq, args.width)
                    choice = (
                        seq[:, None] - src[:, -1:] + torch.arange(args.width)[None, :]
                    )
                    for m, t in enumerate(out):
                        expected = src.gather(1, choice + m * args.width * 2)
                        if not torch.equal(t.cache_locs, expected):
                            raise AssertionError("slot mismatch")
                        counts["compared"] += expected.numel()
                if counts["steps"] >= args.limit:
                    break
            if counts["steps"] >= args.limit:
                break
        if counts["steps"] >= args.limit:
            break
    assert counts["steps"] > 0 and counts["compared"] > 0
    print(
        args.stable.stem,
        args.rows,
        args.width,
        dict(counts),
        round(100 * counts["reuse"] / counts["steps"], 3),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stable", type=Path)
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--page", type=int, default=256)
    p.add_argument("--limit", type=int, default=500000)
    p.add_argument("--check", type=int, default=10000)
    p.add_argument("--seed", type=int, default=17)
    report(p.parse_args())
