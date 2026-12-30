"""Screen the value of removing feed stalls at a measured cap.

Always-ready FIFO at each worker. Keep routed requests only and use
stable30 step fits, never measured times from another deployment. There is
no admission, transfer, dependency, cold-start, or queue feedback here.
Output is a sensitivity calculation and should not be plotted as a run.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from satmodel30 import fit, routed, saturated


def report(p):
    with p.curve.open() as f:
        vr = np.array(
            sorted(
                (float(r["p90"]), float(r["tokens_per_gpu"])) for r in csv.DictReader(f)
            )
        )
    curves = fit(np.load(p.cycles), p.cap, p.width)
    groups, _ = routed(p.name, p.events, [])
    assert len(groups) == p.decoders and p.decoders >= 1
    chips = (p.decoders + 1) * 4
    tokens = sum(t.total for group in groups.values() for t in group)
    runs = [
        saturated(group, curves, p.cap, p.cap, 0, 0, p.al)
        for _, group in sorted(groups.items())
    ]
    p90 = float(np.quantile([rate for q in runs for rate in q[0]], 0.1))
    assert vr[0, 0] <= p90 <= vr[-1, 0]
    bar = np.interp(p90, *vr.T) * 1.03 / 3.61
    seconds = max(q[1] for q in runs)
    print(
        "modeled P90, total/chip, VR equal cost",
        round(p90, 2),
        round(tokens / chips / seconds, 1),
        round(bar, 1),
    )
    print("worker, elapsed seconds, extrapolated time fraction")
    for i, (_, span, _, outside) in enumerate(runs):
        print(i, round(span, 1), round(outside / span, 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("name")
    parser.add_argument("cycles", type=Path)
    parser.add_argument("curve", type=Path)
    parser.add_argument("--decoders", type=int, default=2)
    parser.add_argument("--cap", type=int, required=True)
    parser.add_argument("--al", type=float, required=True)
    parser.add_argument("--width", type=int, default=131072)
    report(parser.parse_args())
