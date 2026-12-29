"""Work and time required to reach an external rate at a fixed request mix.

Supply the PP0 loop trace base, then two triples of profile path, serving
chips and measured seconds including drain. Programs and times are from
the first profile only. No extrapolation across different workloads.
"""

import argparse
from math import fsum

from loop_gaps29 import rows
from target_mix import extract


def rates(path, chips, seconds):
    turns, _ = extract(path)
    out = sum(v.output for v in turns.values())
    total = out + sum(v.prompt for v in turns.values())
    print(path, len(turns), total, out)
    return [x / (int(chips) * float(seconds)) for x in (total, out)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("subject", nargs=3)
    parser.add_argument("target", nargs=3)
    args = parser.parse_args()
    seconds = float(args.subject[-1])
    r = list(rows(args.base))
    service = fsum(x["svc"] for x in r)
    gaps = fsum(x["gap"] for x in r)
    active = fsum(x["gap"] for x in r if x["queue"] or x["todo"])
    boundary = seconds - service - gaps
    assert 0 <= boundary < 2
    print(
        "steps, service, gaps, gaps with work, boundary",
        len(r),
        *(round(t, 3) for t in (service, gaps, active, boundary)),
    )
    for label, pred in [
        ("small", lambda x: x["tokens"] <= 2048),
        ("full", lambda x: x["tokens"] == 8192),
        ("single", lambda x: x["rows"] == 1),
        ("multi", lambda x: x["rows"] > 1),
        ("all", lambda x: True),
    ]:
        subset = list(filter(pred, r))
        tokens = sum(x["tokens"] for x in subset)
        t = fsum(x["svc"] for x in subset)
        if tokens:
            print(label, len(subset), tokens, round(t, 3), round(1e6 * t / tokens, 3))
    current = rates(*args.subject)
    target = rates(*args.target)
    print(
        "same work, current, target, factor, time budget, reduction, service cuts for fixed gaps / no active gaps / no gaps or boundary"
    )
    for metric, u, v in zip(["total", "output"], current, target):
        budget = seconds * u / v
        need = seconds - budget
        cuts = [
            100 * max(0, (need - saved) / service)
            for saved in (0, active, gaps + boundary)
        ]
        print(metric, *(round(x, 4) for x in (u, v, v / u, budget, need, *cuts)))


if __name__ == "__main__":
    main()
