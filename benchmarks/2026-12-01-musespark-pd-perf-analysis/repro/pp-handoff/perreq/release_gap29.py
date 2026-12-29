"""Measure delays after leaving the four-write limit in PP0 log order.

Use rank_log29 to recover log lines whose prefix was obscured by interleaving.
Only count releases and starts in the measured client interval. Host-eviction
uncovered lengths use the historical maximum for a short identifier, so are a
diagnostic only. The eviction may be unrelated to the next candidate.
"""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from miss_ledger29 import log_rows
from target_mix import extract


def measure(run):
    a, _ = extract(Path(run + ".r28"))
    start, end = min(q.start for q in a.values()), max(q.end for q in a.values())
    [p] = Path("ex29-final-events", run).glob("*prefill*.part")
    count = Counter()
    active = set()
    pending = None
    last = None
    waits = []
    between = set()
    for index, (stamp, z) in enumerate(log_rows(p)):
        if stamp > end:
            break
        ev = z["ev"]
        if ev not in (
            "push_begun",
            "push_done",
            "host_evict",
            "push_proposed",
            "push_refill",
        ):
            continue
        if last is not None:
            count["busy_s"] += max(0, stamp - max(last, start)) * (len(active) == 4)
        last = stamp
        if ev == "push_refill":
            count["refills"] += int(stamp >= start)
        if ev == "push_done":
            assert z["seq"] in active
            if stamp >= start and len(active) == 4:
                assert pending is None
                pending = stamp, {}, []
                count["full_releases"] += 1
            active.remove(z["seq"])
        if ev == "push_proposed" and pending is not None:
            pending[1].setdefault(
                (z["sid"], z["len"]), (stamp, z["staged"] == "0" and z["fork"] == "0")
            )
        if ev == "push_begun":
            assert z["seq"] not in active
            active.add(z["seq"])
            assert len(active) == int(z["pushes_inflight"]) <= 4
            if stamp < start:
                continue
            count["writes"] += 1
            if pending is not None:
                t, candidates, events = pending
                pending = None
                waits.append(stamp - t)
                count["before_start"] += len(events)
                count["before_start_est"] += sum(n for _, n in events)
                between.update(key for key, n in events)
                if match := candidates.get((z["sid"], z["len"])):
                    t1, whole = match
                    count["offered"] += 1
                    count["whole_next_second"] += int(whole and 0 <= t1 - t <= 1)
                    count["whole_not_same_second"] += int(
                        whole and 0 <= t1 - t <= 1 and stamp > t1
                    )
        if ev == "host_evict":
            assert len(active) == int(z["pushes_inflight"])
            at = float(z["at"])
            if at < start or z["tracked"] != "1":
                continue
            n = int(z["before"]) - max(int(z["after"]), int(z["stored_len"]))
            if n <= 0:
                continue
            if len(active) == 4:
                tag = "full"
            elif pending is not None:
                pending[2].append(((z["sid"], int(z["before"]), at), n))
                tag = "between"
            else:
                tag = "other"
            count[tag + "_length"] += n
            count[tag + "_evictions"] += 1
    assert count["full_releases"] == len(waits) + int(pending is not None)
    print(
        run,
        "duration",
        round(end - start, 1),
        "completed gaps",
        len(waits),
        "median",
        median(waits) if waits else None,
        "gap>=2s",
        sum(d >= 2 for d in waits),
    )
    print(dict(sorted(count.items())))
    return between


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", nargs="+")
    args = p.parse_args()
    for name in args.run:
        measure(name)
