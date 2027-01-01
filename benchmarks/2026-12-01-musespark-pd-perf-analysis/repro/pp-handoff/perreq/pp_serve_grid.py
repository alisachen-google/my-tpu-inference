"""Sensitivity grid. Rows describe modeled D service, never dashboard results."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from pp_serve_clock import fit, load, mapping, work
from pp_serve_events import run, stats, sticky


def models(clients, clocks, name, names, kind):
    width, min_obs = (65536, 64) if kind == "fine" else (131072, 32)
    x, w, local, clip = load(clients, clocks, name, width, min_obs)
    cap = max(local)
    # Missing row counts can ONLY be borrowed from a measured profile.
    table = {}
    for other in names:
        if other == name:
            continue
        aux = np.load(clocks / (other + ".stable.npy"), mmap_mode="r")
        donor = fit(aux, width, min_obs)
        if len(donor) > len(table):
            table = donor
    if kind == "pooled":
        table = fit(
            np.concatenate(
                [np.load(clocks / (o + ".stable.npy"), mmap_mode="r") for o in names]
            )
        )
    elif kind == "uniform":
        if len(local) > len(table):
            table = local
    else:
        table.update(local)
    if kind in ("uniform", "pooled"):
        for d in (0, 1):
            s = x[:, 0] == d
            w[s] = work(x[s, 3], x[s, 4], x[s, 5], table)[0]
    assert max(table) >= 5
    return x, w, cap, table


def matrix(x, cap, ref, group, route):
    if group == "capacity":
        for c in (2, 3, 4, 5):
            for queued in (False, True):
                yield "orig", ref, c, c, None, 1.0, 0.0, queued
    elif group == "reserve":
        for c in (4, 5):
            for lead in (0.0, 0.25, 1.0, 5.0, 300.0):
                yield "orig", ref, c, c, None, 1.0, lead, False
    elif group == "threshold":
        for c in (4, 5):
            for queued in (False, True):
                for limit in (None, *range(589824, 1703937, 131072)):
                    yield (
                        "orig",
                        ref,
                        c,
                        c if limit is None else c - 1,
                        limit,
                        1.0,
                        0.0,
                        queued,
                    )
    elif group == "ratio":
        for d in (1, 2, 3):
            side = sticky(x, d)
            for c in (3, 4, 5):
                for speed in sorted(set([1.0, (d + 1) / 3, d / 2, 1.12 * (d + 1) / 3])):
                    yield "pin%d" % d, side, c, c, None, speed, 0.0, False
                yield "pin%d" % d, side, c, c, None, 1.0, 0.0, True
    elif group == "routing":
        for mode in ("ref", "m130", "m150", "c15", "w25", "p145", "p171"):
            side = route(mode)
            for c in (4, 5):
                for queued in (False, True):
                    yield mode, side, c, c, None, 1.0, 0.0, queued
    else:
        raise ValueError(group)


def observe(clients, clocks, names, name, kind, groups, pair, folder):
    x, w, cap, table = models(clients, clocks, name, names, kind)
    ref = x[:, 0].astype(int)
    base = run(x, w, table, ref, cap)
    assert np.max(np.abs(np.array(base[:2]) - x[:, 3:5].T)) < 1.0e-6
    for group in groups:
        route = None
        if group == "routing":
            if not (pair / (name + ".both")).is_file():
                continue
            route = mapping(clients, pair, folder, name)
        for label, side, c, floor, limit, speed, lead, queued in matrix(
            x, cap, ref, group, route
        ):
            result = run(x, w, table, side, c, speed, lead, queued, floor, limit)
            s = stats(x, w, result, speed, lead, queued)
            yield dict(
                name=name,
                profile=kind,
                group=group,
                placement=label,
                replicas=len(set(side)),
                measured_cap=cap,
                cap=c,
                floor=floor,
                limit=limit or 0,
                mode="saturated"
                if queued
                else "recorded"
                if speed == 1.0
                else "rescaled",
                speed=speed,
                lead=lead,
                **s,
            )


def main():
    ap = argparse.ArgumentParser()
    for k in ("clients", "clocks", "pair", "folder"):
        ap.add_argument(k, type=Path)
    ap.add_argument("names", nargs="+")
    ap.add_argument(
        "--profiles",
        nargs="+",
        choices=["local", "uniform", "pooled", "fine"],
        default=["local"],
    )
    ap.add_argument(
        "--groups",
        nargs="+",
        default=["capacity", "ratio", "reserve", "routing", "threshold"],
    )
    a = ap.parse_args()
    w = None
    for name in a.names:
        for kind in a.profiles:
            for row in observe(
                a.clients, a.clocks, a.names, name, kind, a.groups, a.pair, a.folder
            ):
                if w is None:
                    w = csv.DictWriter(
                        sys.stdout, fieldnames=list(row), lineterminator="\n"
                    )
                    w.writeheader()
                w.writerow(
                    {
                        k: round(v, 7) if isinstance(v, (float, np.floating)) else v
                        for k, v in row.items()
                    }
                )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
