"""Join corresponding CPU acceptance, trace and timing measurements. No trace contents are copied."""

import csv
import statistics
import sys
from pathlib import Path

ARMS = ("parent", "rescue", "rounded", "combined")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def paired(rows, other, ignore):
    def normalized(x):
        return {k: v for k, v in x.items() if k not in ignore}

    assert len(rows) == len(other) and all(
        normalized(x) == normalized(y) for x, y in zip(rows, other)
    )


def summarize(root):
    successes = set()
    for arm in ARMS:
        p = root / arm
        old = read(p / "locked.csv")
        ordinary = read(p / "ordinary.csv")
        every = read(p / "all.csv")
        sampled = read(p / "sample.csv")
        assert (len(old), len(ordinary), len(every)) == (64, 288, 352)
        assert all(x["drained"] == "1" for x in old)
        assert all(x["case"].startswith("ordinary") for x in every[:288])
        assert all(x["case"].startswith("pinned") for x in every[288:])
        assert len(set(x["case"] for x in every)) == 352
        assert all(x["ok"] == x["allocated"] for x in every)
        for i, (row, event) in enumerate(zip(ordinary, every[:288])):
            assert int(event["pages_written"]) == int(row["full_written"]) + int(
                row["window_written"]
            )
            assert int(event["physical"]) == int(row["physical_pages"]) * int(
                event["page"]
            )
        for row, event in zip(old, every[288:]):
            assert event["case"] == "pinned_" + "_".join(
                row[k] for k in ("reversed", "spare_pages", "requests")
            )
            assert (
                event["ok"] == row["success"]
                and event["pages_written"] == row["writeback_pages"]
            )
        pressure = {
            i
            for i, t in enumerate(every, 1)
            if min(int(t[k]) for k in ("free", "full", "window"))
            < max(int(t["demand"]), int(t["added"]) + int(t["rows"]) * int(t["page"]))
        }
        must = pressure | {
            i for i, t in enumerate(every, 1) if t["ok"] == "0" or i & (i - 1) == 0
        }
        assert sorted(must) == [int(t["check"]) for t in sampled]
        paired(
            [every[i - 1] for i in sorted(must)], sampled, {"room_ns", "check", "build"}
        )
        yield (
            arm,
            "observer",
            "pressure",
            len(every),
            len(pressure),
            len(sampled),
            sum(
                t["ok"] == "1" and int(t["free_after"]) < int(t["demand"])
                for t in every
            ),
        )
        for tag in ("all", "ample", "exact", "one_more", "tight"):
            r = [x for x in ordinary if tag == "all" or x["free"] == tag]
            yield (
                arm,
                "ordinary",
                tag,
                len(r),
                sum(int(x["full_evicted"]) + int(x["window_evicted"]) > 0 for x in r),
                sum(int(x["full_written"]) for x in r),
                sum(int(x["window_written"]) for x in r),
            )
        group = {i for i, x in enumerate(old) if x["success"] == "1"}
        if arm == "rescue":
            successes = group
        if arm == "combined":
            assert successes <= group
        for tag in ("all", "0", "7", "8", "9", "10", "11", "14", "32", "common"):
            if tag == "common" and not arm in ("rescue", "combined"):
                continue
            r = [
                x
                for i, x in enumerate(old)
                if tag == "all"
                or tag == x["spare_pages"]
                or (tag == "common" and i in successes)
            ]
            yield (
                arm,
                "blocked",
                tag,
                len(r),
                sum(int(x["success"]) for x in r),
                sum(int(x["writeback_pages"]) for x in r),
                sum(int(x["slots_checked"]) for x in r),
            )
        if arm in ("parent", "combined"):
            clocks = read(p / "modes.csv")
            for shape in sorted(set(int(x["added"]) for x in clocks)):
                d = [x for x in clocks if int(x["added"]) == shape]
                m = [
                    [
                        int(x["elapsed_ns"]) / int(x["cycles"]) / 1000
                        for x in d
                        if int(x["tracing"]) == mode
                    ]
                    for mode in range(3)
                ]
                assert len(m[0]) == len(m[1]) == len(m[2]) == 12
                diffs = [[v - u for u, v in zip(m[0], serie)] for serie in m[1:]]
                yield (
                    arm,
                    "clock_us",
                    shape,
                    len(m[0]),
                    *(round(statistics.median(x), 2) for x in (m[0], *diffs)),
                )
    if (root / "demand.csv").exists():
        for x in read(root / "demand.csv"):
            if x["category"] != "all":
                continue
            yield (
                x["run"],
                "shape",
                "pages",
                x["resolved"],
                x["old_pages"],
                x["bound_pages"],
                x["full_pages"],
            )


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(("arm", "metric", "group", "count", "A", "B", "C"))
    w.writerows(summarize(Path(sys.argv[1])))
