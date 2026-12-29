"""Join extra long-prefix attention to necessarily associated exclusive PP0 programs.
Count each row only when its owner occurs in all valid placements. A PP0
stage cost never predicts changes in wall time, throughput or interactivity.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from admit_wait29 import join_diagnostics
from miss_ledger29 import analyze
from rowfit29 import model, resolve
from target_mix import extract


def pairs(q):
    # Sum over consecutive chunks telescopes.
    return q.new * (2 * q.prompt - q.new) / 2


def overlap(reference, turns, slope):
    other, _ = extract(reference)
    common = [k for k, q in turns.items() if k in other and q.output == other[k].output]
    costs = sorted(
        [
            (
                (pairs(turns[k]) - pairs(other[k])) * slope / 1000,
                turns[k].new - other[k].new,
                k,
            )
            for k in common
        ],
        key=lambda z: -z[0],
    )
    print(
        "reference, common n, candidate and reference fresh, attention seconds at PP slope",
        reference,
        len(common),
        [sum(v[k].new for k in common) for v in (turns, other)],
        [
            round(sum(pairs(v[k]) for k in common) * slope / 1000, 4)
            for v in (turns, other)
        ],
    )
    print(
        "gross extra and net attention s",
        round(sum(max(0, z[0]) for z in costs), 4),
        round(sum(z[0] for z in costs), 4),
    )
    for n in (2, 4, 10, 20):
        print(
            "top",
            n,
            "extra inputs and attention s",
            sum(z[1] for z in costs[:n]),
            round(sum(z[0] for z in costs[:n]), 4),
        )
    return costs, other


def join_keys(run):
    turns, _, join, degrees = join_diagnostics(run, Path.cwd())
    ids = {k: v[0][0] for k, v in join.items() if len(v) == 1 and degrees[v[0][0]] == 1}
    return turns, ids


def times(x, prefix, options):
    included = defaultdict(list)
    for i, variants in options.items():
        common = set.intersection(*[{who for _, _, who in batch} for batch in variants])
        for who in common:
            if who > 0:
                included[who].append(i)

    def measure(positions, cap=None):
        ix = sorted({i for p in positions for i in included[p]})
        subset = np.asarray(ix, dtype=int)
        solo = subset[x[subset, 1] == 1]
        mixed = subset[x[subset, 1] > 1]
        inside = (
            solo
            if cap is None
            else solo[(prefix[solo] >= 0) & (prefix[solo] + x[solo, 2] <= cap)]
        )
        return (
            len(ix),
            len(solo),
            int(x[solo, 2].sum()),
            *(round(float(x[a, 10].sum()) / 1000, 4) for a in (solo, mixed, inside)),
        )

    return measure


def inspect(run, log, references):
    turns, ids = join_keys(run)
    _, slope = model(log)
    x, prefix, _, options = resolve("ewave29/" + run, log)
    measure = times(x, prefix, options)
    ledger = analyze(run)
    exact = {
        ids[k]
        for k, v in ledger.items()
        if k in ids
        and v.projected >= 65536
        and v.matched
        and v.same
        and not v.seen
        and v.strict
    }
    print("strict", len(exact), measure(exact))
    for reference in references:
        costs, other = overlap(reference, turns, slope)
        print(
            "prompt, fresh candidate/reference, TTFT candidate/reference, extra attention s, all steps/solo steps/tokens/solo s/mixed s/solo s inside reference prefix"
        )
        for extra, _, k in costs[:6]:
            q, g = turns[k], other[k]
            print(
                q.prompt,
                q.new,
                g.new,
                round(q.ttft, 3),
                round(g.ttft, 3),
                round(extra, 4),
                measure([ids[k]], g.prompt - g.new) if k in ids else "ambiguous",
            )
        print("top four once", measure([ids[k] for _, _, k in costs[:4] if k in ids]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("log", type=Path)
    p.add_argument("references", nargs="+", type=Path)
    inspect(**vars(p.parse_args()))
