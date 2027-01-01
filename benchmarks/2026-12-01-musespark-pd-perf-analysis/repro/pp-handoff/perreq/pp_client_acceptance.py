"""Validate no-change reproduction before perturbing D admission."""

import sys
from pathlib import Path
import numpy as np
from pp_client_barriers import plan, root_map
from pp_feedback_decode import exercise, report
from pp_serve_grid import models


def load(source, clients, clocks, name, names, profile):
    roots = root_map(source, clients, name)
    x, w, cap, table = models(clients, clocks, name, names, profile)
    return roots, x, w, cap, table


def validate(x, w, cap, table, p, side):
    z = exercise(x, w, table, p, side, cap)
    errs = np.max(np.abs(np.array([z[0], z[2], z[3]]) - x[:, [1, 3, 4]].T), axis=1)
    assert max(errs) < 1e-5, errs
    assert z[-2] == 0
    return errs, report(x, w, z)


def main():
    for name in sys.argv[4:]:
        roots, x, w, cap, table = load(
            *map(Path, sys.argv[1:4]), name, sys.argv[4:], "local"
        )
        for mode in ["barrier", "near", "chain"]:
            p = plan(x, roots, mode)
            side = x[:, 0].astype(int)
            errs, r = validate(x, w, cap, table, p, side)
            print(
                name,
                mode,
                p.cap,
                np.max(errs),
                round(r["p90"], 2),
                round(r["total"]),
                r["turns_peak"],
            )
            for rule in [False, True]:
                out = exercise(x, w, table, p, side, 4, 655360, proportional=rule)
                s = report(x, w, out)
                print(
                    rule,
                    *(
                        round(s[k], 2)
                        for k in (
                            "total",
                            "output",
                            "p90",
                            "wait_p90",
                            "defer_p90",
                            "peak_queue",
                            "ttft_p90",
                        )
                    ),
                )


if __name__ == "__main__":
    main()
