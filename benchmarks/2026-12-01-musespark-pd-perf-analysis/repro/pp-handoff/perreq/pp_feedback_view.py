"""Select reproducible, threshold-matched diagnostics, never new TPU points."""

import csv
from pathlib import Path
import sys

import numpy as np

from pp_ratio_budget import curve

TAGS = (76, 84, 70, 62)
FIELDS = (
    "profile mode handicap width cap policy budget p90_by_horizon by_horizon "
    "output_by_horizon p90_ttft_by_horizon inside egress_share turns_beyond "
    "p90 total output span p90_middle middle output_middle wait_p90 defer_p90 "
    "full ready_over_width clipped"
).split()


def read(folder, group, n):
    with (folder / f"{group}{n}.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert (
        len(rows)
        == {
            "join": 513,
            "high": 429,
            "screen": 264,
            "width": 66,
            "hold": 171,
            "pooled": 171,
            "uniform": 171,
        }[group]
    )
    for row in rows:
        for k in row:
            if k not in ("name", "profile", "policy", "mode"):
                row[k] = float(row[k])
                if row[k].is_integer():
                    row[k] = int(row[k])
        assert 0 < row["inside"] <= row["egress_share"] + 1e-6 <= 1.000001
        assert row["by_horizon"] >= row["output_by_horizon"] > 0
    return rows


def selected(folder, price):
    vrp, vrt = curve(price)

    def out(test, r, target=0):
        y = r["p90_by_horizon"]
        yield dict(
            task=r["name"],
            view=test,
            target=target,
            **{k: r[k] for k in FIELDS},
            historical_price_ratio=round(r["by_horizon"] / np.interp(y, vrp, vrt), 5)
            if vrp[0] <= y <= vrp[-1]
            else "",
        )

    for n in TAGS:
        ref = read(folder, "join", n)
        high = read(folder, "high", n)
        screen = read(folder, "screen", n)
        width = read(folder, "width", n)
        # Independent budgets at each target for each rule. No claim of generalization.
        for key, group in [
            ("main", [r for r in ref if r["mode"] == "barrier"]),
            ("chain", [r for r in ref if r["mode"] == "chain"]),
            ("near", [r for r in ref if r["mode"] == "near"]),
            *[(p, read(folder, p, n)) for p in ["hold", "pooled", "uniform"]],
        ]:
            assert len(group) == 171
            for rule in ["flat", "grow"]:
                arm = [r for r in group if r["policy"] == rule]
                for target in (350, 375, 400):
                    candidates = [
                        r for r in arm if target <= r["p90_by_horizon"] <= target + 5
                    ]
                    if candidates:
                        yield from out(
                            "tune_" + key,
                            max(candidates, key=lambda r: r["by_horizon"]),
                            target,
                        )
                    # Evaluate fixed budgets selected on the first trace under one profile.
                    budget = {
                        "flat": {350: 69, 375: 41, 400: 21},
                        "grow": {350: 80, 375: 47, 400: 27},
                    }[rule][target] * 16384
                    (test,) = [r for r in arm if r["budget"] == budget]
                    yield from out("fix_" + key, test, target)
        for r in screen:
            if (
                r["policy"] == "disabled"
                and r["handicap"] == 4096
                and r["mode"] == "barrier"
            ):
                yield from out("control" if r["source_cap"] == r["cap"] else "hard", r)
            if r["policy"] == "flat" and r["budget"] in (327680, 655360, 1048576):
                yield from out("order", r)
        for r in width:
            if r["policy"] == "flat" and r["budget"] in (327680, 655360, 1048576):
                yield from out("width", r)
        for mode in ["barrier", "near", "chain"]:
            for policy in ["flat", "grow", "flat5"]:
                # Compare five-slot policies only when the point is in 300..305.
                options = [
                    r
                    for r in high
                    if r["mode"] == mode
                    and r["policy"] == policy
                    and 300 <= r["p90_by_horizon"] <= 305
                ]
                if options:
                    yield from out(
                        "cap5", max(options, key=lambda r: r["by_horizon"]), 300
                    )

            def ratio(r):
                y = r["p90_by_horizon"]
                return r["by_horizon"] / np.interp(y, vrp, vrt)

            choices = [
                r
                for r in ref + high
                if r["mode"] == mode and 250 <= r["p90_by_horizon"] <= 400
            ]
            yield from out("best_price", max(choices, key=ratio))


def main():
    folder, price = map(Path, sys.argv[1:])
    writer = None
    for r in selected(folder, price):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, list(r), lineterminator="\n")
            writer.writeheader()
        writer.writerow(r)


if __name__ == "__main__":
    main()
