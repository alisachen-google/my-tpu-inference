"""Compare matched conditional replays. Never publish per-turn arrays."""

import csv
import sys
from pathlib import Path

import numpy as np

from pp_peer_carry import build, load


def rows(index, decisions, folder, names, scenarios):
    for n in names:
        pair, y, cap, _ = load(index, decisions, n)
        control = None
        for test in scenarios:
            mode, method = test.split(".")
            tag = n + "." + test
            path = folder / (tag + ".csv")
            raw = np.load(folder / (tag + ".npy"))
            with path.open() as f:
                (row,) = csv.DictReader(f)
            assert row["run"] == n and row["mode"] == mode and row["method"] == method
            assert int(row["n"]) == len(raw) and raw.min() >= 0
            assert raw.sum() == int(row["total"])
            totals, orders, changed = build(pair, y, mode, cap)
            for key, expected in totals.items():
                assert (key == "mode" and row[key] == expected) or abs(
                    float(row[key]) - expected
                ) < 1.0e-6
            if mode == "default":
                assert method == "chain" and control is None
                assert float(row["peak_shift"]) < 1e-5
                control = raw
            assert control is not None
            delta = control - raw
            row.update(
                saved=int(delta.sum()),
                on_changed=int(delta[changed].sum()),
                on_same=int(delta[~changed].sum()),
                fewer=int(sum(delta > 0)),
                more=int(sum(delta < 0)),
                gross_fewer=int(delta.clip(min=0).sum()),
                gross_more=int(-delta.clip(max=0).sum()),
            )
            yield row


def main():
    index, decisions, folder = map(Path, sys.argv[1:4])
    scenarios = sys.argv[4].split(",")
    assert scenarios[0] == "default.chain" and len(set(scenarios)) == len(scenarios)
    writer = None
    for row in rows(index, decisions, folder, sys.argv[5:], scenarios):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
