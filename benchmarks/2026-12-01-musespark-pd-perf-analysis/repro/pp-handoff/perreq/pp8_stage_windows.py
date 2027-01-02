"""Fixed 300 s bins of the same UTC overlap. Keep both boundaries and any shorter middle remainder."""

import gzip
import itertools
import re
from datetime import UTC, datetime

import numpy as np
from pp8_stage_occupancy import names, save, timing, views


def load_batches(n, lo, hi):
    marker = b" PP0 " if n == names[2] else b" TP0 "
    rows = []
    with gzip.open("stall/" + n + ".prefill.gz", "rb") as src:
        for line in src:
            if marker not in line[:52] or b"] Prefill batch," not in line:
                continue
            t = int(
                datetime.fromisoformat(line[1:20].decode())
                .replace(tzinfo=UTC)
                .timestamp()
            )
            if not lo <= t < hi:
                continue
            keys = dict(re.findall(rb"#([\w-]+): (\d+)", line))
            new, hbm, host, cached = [
                int(keys[k])
                for k in (
                    b"new-token",
                    b"hbm-hit-token",
                    b"host-hit-token",
                    b"cached-token",
                )
            ]
            if hbm + host != cached:
                raise ValueError("cache count")
            rows.append((t, new, hbm, host))
    return np.asarray(rows, dtype=np.int64)


def windows(n, lo, hi):
    S, E, _ = timing(n)
    grid = np.r_[np.arange(lo, hi - 300, 300), hi - 300, hi]
    batches = load_batches(n, lo, hi)
    with np.load("timeline/" + n + ".seconds.npz") as f:
        utc = f["utc"]
        q = f["queue"]
        d = (f["D0_busy"] + f["D1_busy"]) / 2
    for start, end in itertools.pairwise(grid):
        v = {x["targets"]: x for x in views(n, S, E, "bin", start, end)}
        mask = (utc >= start) & (utc < end)
        times = batches[:, 0]
        bb = batches[(times >= start) & (times < end)]
        if not len(bb) or mask.sum() != end - start:
            raise ValueError("incomplete interval")
        new, hbm, host = bb[:, 1:].sum(0)
        row = {
            "run": n,
            "offset_s": int(start - lo),
            "end_s": int(end - lo),
            "batches": len(bb),
            "new": new,
            "hbm": hbm,
            "host": host,
            "new_per_s": round(new / (end - start), 2),
            "new_per_batch": round(new / len(bb), 2),
            "p_queue_ge5_s": int((q[mask] >= 5).sum()),
            "D_busy_pct": round(d[mask].mean() * 100, 3),
            "missing_s": v["all"]["missing_stream_s"],
            "symmetric_s": v["all"]["symmetric_s"],
            "all8_wall_s": v["all"]["all_eight_executing_s"],
        }
        for tag, label in [
            ("running_8_8_8plus", "all8_symmetric_s"),
            ("all8_pp0_200_inf", "all8_ge200ms_symmetric_s"),
            ("gap_gt_100", "gap100_symmetric_s"),
        ]:
            row[label] = v[tag]["symmetric_s"] if tag in v else None
        yield row


def main():
    clocks = []
    for n in names[2:]:
        with np.load("timeline/" + n + ".seconds.npz") as f:
            clocks.append(f["utc"])
    lo = max(c[0] for c in clocks)
    hi = min(c[-1] for c in clocks) + 1
    rows = []
    for n in names[2:]:
        rows.extend(windows(n, lo, hi))
    save("timeline/bins.csv", rows)


if __name__ == "__main__":
    main()
