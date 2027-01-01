"""Compare moving vs frozen handoffs under the original join budget."""

import argparse
import csv
from pathlib import Path
import sys
from pp_client_acceptance import load, validate
from pp_client_barriers import plan
from pp_service_levers import gates
from pp_feedback_decode import exercise
from pp_feedback_sweep import summary


def main():
    p = argparse.ArgumentParser()
    for k in ["requests", "clients", "clocks"]:
        p.add_argument(k, type=Path)
    p.add_argument("name")
    p.add_argument("names", nargs="+")
    a = p.parse_args()
    roots, x, w, cap, table = load(
        a.requests, a.clients, a.clocks, a.name, a.names, "local"
    )
    side = x[:, 0].astype(int)
    writer = None
    for mode in ("barrier", "near", "chain"):
        rule = plan(x, roots, mode)
        validate(x, w, cap, table, rule, side)
        for style in ("naive", "lane", "mobile", "tight", "early"):
            y, gate, k = gates(x, side, cap, style)
            for b in (0, 327680, 655360, 1048576):
                z = exercise(y, w, table, rule, side, cap, b, gates=gate)
                s = summary(x, w, z, 2, 16)
                values = dict(
                    name=a.name,
                    mode=mode,
                    style=style,
                    selected=k,
                    cap=cap,
                    budget=b,
                    **s,
                )
                if writer is None:
                    writer = csv.DictWriter(
                        sys.stdout, list(values), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(
                    {
                        key: round(float(v), 6) if isinstance(v, float) else v
                        for key, v in values.items()
                    }
                )


if __name__ == "__main__":
    main()
