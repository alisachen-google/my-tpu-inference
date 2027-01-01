"""Compare private decode replays. Save counters only, never addresses."""

import csv
import sys
from pathlib import Path
import numpy as np
from pp_feedback_quick import summary
from pp_peer_carry import load
from pp_d_miss_pages import report
from dual98 import fixture
import torch


def evaluate(data, folder, mode, n, method):
    d, y, cap, (full, swa) = load(data, data, n)
    picks = np.load(folder / (n + "." + mode + ".picks.npy"))
    metrics, orders, sched = summary(d, y, cap, picks, propagate=method == "chain")
    pages = np.full(len(y["p"]), -1, dtype=np.int64)
    results = []
    for order in orders:
        adjusted = [[*sched[i].tolist(), *d["rows"][i][3:]] for i in order]
        cost = report((d["sizes"], adjusted), full, swa, 4)
        charges = np.asarray(cost["rows"])
        pages[order] = charges[:, 0]
        results.append(charges.sum(axis=0))
    assert min(pages) >= 0
    totals = dict(zip(cost["labels"], np.sum(results, axis=0).tolist(), strict=True))
    assert pages.sum() == totals["total"]
    changed = np.asarray(d["routes"])[:, 0].astype(int) != picks[:, 0]
    count = int((pages == y["admit"]).sum())
    return dict(
        run=n,
        method=method,
        mode=mode,
        cap=cap,
        n=len(picks),
        **metrics,
        **totals,
        exact=count,
        changed_pages=pages[changed].sum(),
        untouched_pages=pages[~changed].sum(),
    )


def main():
    torch.set_num_threads(1)
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=4)
    )
    data, folder = map(Path, sys.argv[1:3])
    modes = sys.argv[3].split(",")
    method = sys.argv[4]
    assert method in ("chain", "loose")
    w = None
    for n in sys.argv[5:]:
        for mode in modes:
            row = evaluate(data, folder, mode, n, method)
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
