"""Replay two adjacent minimum-size PP chunks from ppstep_join.py.

Use PYTHONPATH pointing at the serving revision's sglang_tpu directory.
Supply the original scheduler log so each run uses its own measured fit.
The isolated completion formula assumes identical stages and no other work.
No client data or prompt IDs enter the output.
"""

import argparse
import ast
import collections
import gzip
from pathlib import Path
import re
import statistics as stat

from pp_chunks import StepCostModel


def read_cost(log):
    with gzip.open(log, "rt", errors="replace") as f:
        line = next(
            x
            for x in f
            if " PP0 " in x[:40] and "TPU pipeline chunks: linear ms per bucket" in x
        )
    m = re.search(
        r"per bucket (\{.+?\}), attention (\S+) ms per token pair, target ([0-9.]+) ms, granularity (\d+) tokens, at most (\d+) attention pairs \((\d+)x(\d+)\)",
        line,
    )
    if not m:
        raise ValueError("missing PP fit")
    ladder = ast.literal_eval(m[1])
    return StepCostModel(
        sorted(ladder),
        ladder,
        float(m[2]),
        float(m[3]),
        int(m[4]),
        tuple(map(int, m.groups()[4:])),
        True,
    )


def predicted(model, stages, prefix, total, cut):
    tail = total - cut
    head_m = model.step_ms(model.granularity, prefix * cut, cut * cut)
    tail_m = model.step_ms(model.granularity, (prefix + cut) * tail, tail * tail)
    return head_m + tail_m + (stages - 1) * max(head_m, tail_m)


def assess(model, lines, stages, page):
    granule = model.granularity
    rows = [s.split() for s in lines]
    if any(len(x) != 12 + 2 * stages for x in rows):
        raise ValueError("unexpected number of stages")
    observed = []
    cuts = collections.Counter()
    for a, b in zip(rows, rows[1:]):
        if not (
            a[1] == b[1] == "1"
            and a[10] in ("F", "C")
            and b[10] == "C"
            and int(a[2]) == int(a[9]) == int(b[9]) == granule
            and int(a[6]) == int(b[2])
            and int(b[6]) == int(b[3]) == 0
            and int(b[11]) == int(a[11]) + granule
        ):
            continue
        prefix = int(a[11])
        tail = int(b[2])
        total = granule + tail
        cut = model.balance_tail(prefix, total, page)
        cuts[cut] += 1
        if cut == granule:
            continue
        assert cut % page == 0 and 0 < total - cut <= granule
        old = (model.pairs(granule, prefix), model.pairs(tail, prefix + granule))
        new = (model.pairs(cut, prefix), model.pairs(total - cut, prefix + cut))
        assert sum(old) == sum(new) and max(new) < max(old)
        loaded = [stat.mean(map(float, z[13 : 11 + stages])) for z in (a, b)]
        before, after = [
            predicted(model, stages, prefix, total, c) for c in (granule, cut)
        ]
        assert after < before
        observed.append((*loaded, before, after, max(old), max(new)))
    print(
        "batches",
        len(rows),
        "candidate pairs",
        sum(cuts.values()),
        "cuts",
        sorted(cuts.items()),
        "changed",
        len(observed),
    )
    if observed:
        cols = [stat.mean(z) for z in zip(*observed)]
        print(
            "measured original chunks ms, isolated estimate ms, peak query/KV pairs",
            *[round(v, 3) for v in cols],
        )
        print(
            "modeled sum of isolated reductions s",
            round((cols[2] - cols[3]) * len(observed) / 1000, 4),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--logs", type=Path, default=Path("stall"))
    p.add_argument("--stages", type=int, default=8)
    p.add_argument("--page", type=int, default=256)
    args = p.parse_args()
    for name in args.names:
        cost = read_cost(args.logs / (name + ".prefill.gz"))
        print(name)
        with (args.folder / (name + ".steps")).open() as steps:
            assess(cost, steps, args.stages, args.page)
