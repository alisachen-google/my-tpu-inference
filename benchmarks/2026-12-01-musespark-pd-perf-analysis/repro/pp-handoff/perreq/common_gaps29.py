"""Partition shared wall time into PP0 service and visible return waits.

Run with two or more aligned PP runs from their ppstep_join directory.
Keep only the common interior interval of observed PP0 steps. Queue snapshots
belong to the preceding batch. Their presence does not establish readiness.
Only whole forward calls enter token and cost statistics.
"""

from collections import Counter
import argparse
import json
from pathlib import Path
from loop_gaps29 import rows


def overlap(a, b, left, right):
    return max(0.0, min(b, right) - max(a, left))


def summarize(items, left, right):
    z = Counter()
    for v in items:
        start = v["begin"] - v["svc"]
        stop = v["begin"]
        end = v["end"]
        assert start <= stop <= end
        z["svc"] += overlap(start, stop, left, right)
        if left <= start and stop <= right:
            z["steps"] += 1
            z["tokens"] += v["tokens"]
            z["complete_svc"] += v["svc"]
        cat = "queued" if v["queue"] + v["todo"] else "boot" if v["boot"] else "empty"
        tail = min(end, stop + v["tail"])
        z[cat] += overlap(stop, end, left, right)
        z[cat + "_tail"] += overlap(stop, tail, left, right)
    z["idle"] = sum(z[k] for k in ("queued", "boot", "empty"))
    z["tail"] = sum(z[k + "_tail"] for k in ("queued", "boot", "empty"))
    assert abs(z["svc"] + z["idle"] - (right - left)) < 0.002, (
        "incomplete common interval"
    )
    assert z["complete_svc"] > 0
    z["rate"] = z["tokens"] / z["complete_svc"]
    return z


def first_request(path):
    with path.open() as src:
        return min(
            m["request_start_ns"]
            for line in src
            if (m := json.loads(line)["metadata"])["benchmark_phase"] == "profiling"
            and not m.get("was_cancelled")
        )


def main(names, client_dir=None, seconds=None):
    assert len(names) >= 2 and len(set(names)) == len(names)
    data = {name: list(rows(name)) for name in names}
    left = max(v[0]["begin"] - v[0]["svc"] for v in data.values())
    right = min(v[-1]["end"] for v in data.values())
    if client_dir is not None:
        assert seconds and seconds > 0
        day = 86_400_000_000_000
        starts = [first_request(client_dir / (n + ".jsonl")) for n in names]
        assert min(starts) // day == (max(starts) + seconds * 10**9) // day
        left = max(left, max(starts) % day / 1e9)
        right = min(right, min(starts) % day / 1e9 + seconds)
    assert right > left
    print("UTC seconds", left, right, round(right - left, 3))
    cols = "steps tokens svc complete_svc rate idle tail queued queued_tail boot boot_tail empty empty_tail".split()
    print("name", *cols)
    costs = []
    for name, items in data.items():
        z = summarize(items, left, right)
        print(name, *(round(z[k], 3) for k in cols))
        if costs:
            b = costs[0]
            volume = (z["tokens"] - b["tokens"]) / b["rate"]
            time = z["complete_svc"] - b["complete_svc"]
            print(
                "service delta seconds, at reference rate, residual",
                round(time, 3),
                round(volume, 3),
                round(time - volume, 3),
            )
        costs.append(z)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument(
        "--client-dir",
        type=Path,
        help="Directory of <run>.jsonl client data to trim the drain",
    )
    p.add_argument("--seconds", type=int)
    opts = p.parse_args()
    if bool(opts.client_dir) != (opts.seconds is not None):
        p.error("Use both --client-dir and --seconds together")
    main(**vars(opts))
