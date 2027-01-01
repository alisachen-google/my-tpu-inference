"""Sweep routing knobs with the serving policy and measured score offsets."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from pp_feedback_route import Config, Charge, module, replay, report


def variants():
    yield "base", Config()
    for i in (1, 10, 50, 100):
        yield "base", Config(f"flip{i}")
    for mult in (120, 127, 128, 130, 135, 140, 150):
        yield "base", Config(f"m{mult}", multiplier=mult / 100.0)
    for cooldown in (15, 30, 90, 120, 180):
        yield "base", Config(f"c{cooldown}", cooldown=cooldown)
    for threshold in (250, 750, 1000):
        yield "base", Config(f"d{threshold}", delta=threshold * 1000.0)
    for weight in (0.25, 0.75, 1.0):
        yield "base", Config(f"w{round(weight * 100)}", weight=weight)
    for lifetime in (90, 120, 240):
        yield "base", Config(f"h{lifetime}", half=lifetime)
    yield "cost", Config("p145")
    yield "inc", Config("p171")
    for m in (1.2, 1.25, 1.3):
        for h in (30, 90):
            yield "inc", Config(f"p171m{round(100 * m)}c{h}", multiplier=m, cooldown=h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--poll", type=int, default=0)
    ap.add_argument("--phase", type=int, default=0)
    ap.add_argument("--scale", type=float, default=0.955)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--modes", nargs="+")
    ap.add_argument("--active", type=Path)
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--lag", type=float, default=250.0)
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    assert 0 < args.scale <= 1
    args.out.mkdir(exist_ok=True, parents=True)
    libs = {k: module(args.folder / (k + ".py")) for k in ("base", "cost", "inc")}
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "run",
            "mode",
            "n",
            "changed",
            "new_changes",
            "spills",
            "negative",
            "p95_change",
            "max_change",
            "clipped",
            "low_residual",
            "min_residual",
            "p95_charge",
        ]
    )
    for n in args.names:
        e = np.load(args.folder / (n + ".route.npy"))
        e[:, 4] = np.round(e[:, 4] * args.scale)
        ref = None
        holds = None
        if args.active:
            holds = np.load(args.active / (n + ".holds.npy"))
            assert len(holds) == (e[:, -1] >= 0).sum()
            assert 0 <= args.weight <= 1.0 and args.lag >= 0
        for label, cfg in variants():
            if cfg.name != "ref" and args.modes and cfg.name not in args.modes:
                continue
            charge = (
                Charge(holds, args.weight, args.lag)
                if args.active and cfg.name != "ref"
                else None
            )
            flip = -1
            if cfg.name.startswith("flip"):
                flip = np.flatnonzero((e[:, 3] == -1) & (e[:, -1] >= 0))[
                    int(cfg.name[4:]) - 1
                ]
            x, picks, scores = replay(
                libs[label],
                e,
                cfg,
                control=ref,
                poll=args.poll,
                phase=args.phase,
                freeze=args.freeze,
                charge=charge,
                flip=flip,
            )
            if cfg.name == "ref":
                ref = x
            row = report(args.out, n, e, cfg.name, picks, scores)
            if charge is not None:
                row.extend(
                    [
                        charge.clips,
                        charge.residual,
                        round(charge.low, 1),
                        round(float(np.quantile(charge.corrections, 0.95)), 1),
                    ]
                )
            else:
                row.extend([0] * 4)
            w.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
