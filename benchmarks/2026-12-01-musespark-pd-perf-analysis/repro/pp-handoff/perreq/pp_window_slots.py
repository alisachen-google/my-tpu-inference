"""Replay writes, delays and cancelled landings at the observed store limits."""

import contextlib
import csv
import os
import sys
from collections import Counter

from leaf_replay import load
from store_integrity import verify
from storesize import load_store

if __name__ == "__main__":
    assert __debug__
    os.environ["HOST_SIZE"] = "1"
    m = load_store(sys.argv[1])
    assert m.size_store(
        budget_bytes=8 * 60 * 2**30,
        page_bytes=8 * 2**20,
        window_page_bytes=28 * 2**20,
        window_pages=8,
        pages_per_window_page=12,
    ) == (47520, 495)
    writer = None
    for n in sys.argv[2:]:
        with contextlib.redirect_stdout(sys.stderr):
            work = load(n)
        assert len(work.calls) == 2
        for delay in (0, 8):
            total = Counter()
            for calls in work.calls:
                total.update(verify(work, calls, m, 60, 12, delay))
            assert (
                total["evicted"]
                and total["checked_swa"]
                and (not delay or total["aborted"])
            )
            row = dict(
                run=n,
                hold=delay,
                **{
                    k: total[k]
                    for k in (
                        "matched",
                        "checked_full",
                        "checked_swa",
                        "writes",
                        "declined",
                        "aborted",
                        "evicted",
                    )
                },
            )
            if writer is None:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()
