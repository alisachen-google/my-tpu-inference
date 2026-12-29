"""Estimate which pull admissions would be delayed by alternative page checks.

Dec 29 PP8, 1,048,576-token context and 256 tokens/page. Count whole pulls
at the first stage, including warmup. A group of host eviction records is
attached to the preceding read decision only if consecutive in trace
order and within two seconds. Record only the logical, tracked part for
which no backup appears. The eviction may concern a branch never reused.
No simulation of reordering, subsequent admission or completion.
"""

import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def rows(root, n):
    (path,) = (root / "ex29-final-events" / n).glob("*prefill*.part")
    writers = {}
    invalid = False
    last = None
    for line in path.open(errors="replace"):
        if (
            not line.startswith("[20")
            or " PP0 " not in line[:60]
            or "[dram-offload-trace]" not in line
        ):
            continue
        x = dict(re.findall(r"(\w+)=(\S+)", line))
        ev = x.get("ev")
        if ev != "host_evict" and last is not None:
            yield last
            last = None
        if ev == "push_begun":
            writers[x["seq"]] = int(x["len"]) // 256
        elif ev == "push_done":
            if writers.pop(x["seq"], None) is None:
                invalid = True
        if "pushes_inflight" in x and int(x["pushes_inflight"]) != len(writers):
            invalid = True
        if ev == "host_evict" and int(x["pinned"]) != sum(writers.values()) * 256:
            invalid = True
        if invalid:
            print(
                n, "truncated before first inconsistent writer observation", line[12:20]
            )
            return
        if ev == "recall_decision" and x["decision"] == "pull":
            t = (
                datetime.fromisoformat(line[1:20])
                .replace(tzinfo=timezone.utc)
                .timestamp()
            )
            last = dict(
                time=t,
                req=int(x["pages"]),
                prior=int(x["inflight_pages"]),
                pins=sum(writers.values()),
                writers=len(writers),
                loss=0,
            )
        if (
            ev == "host_evict"
            and last
            and int(x["tracked"])
            and 0 <= float(x["at"]) - last["time"] < 2
        ):
            last["loss"] += max(
                0, int(x["before"]) - max(int(x["after"]), int(x["stored_len"]))
            )
    if last:
        yield last


def measure(root, names):
    results = defaultdict(Counter)
    for n in names:
        selected = list(rows(root, n))
        print(
            n,
            len(selected),
            "pulls,",
            sum(r["loss"] for r in selected),
            "unstored tokens",
        )
        for r in selected:
            p, w = r["pins"], r["writers"]
            z = r["req"] + r["prior"]
            tests = {
                "all": True,
                "second": bool(r["prior"]),
                "context": z > 4096,
                "full_context": w == 4 and z > 4096,
                "full_no_second": w == 4,
                "pin_in_context": w > 0 and z + p > 4096,
                "pin_in_lead": w > 0 and z + p > 6250,
                "pin_or_context": w > 0 and (z + p > 6250 or (w == 4 and z > 4096)),
                "two_or_more": w >= 2 and z > 4096,
                "write_and_large": w > 0 and z > 4096,
                "large_pair": r["req"] > 2048 and z > 3072,
                "half_and_any": w > 0 and z > 2048,
                "full_half": w >= 4 and z > 2048,
            }
            for label, ok in tests.items():
                if ok and (label == "all" or r["prior"]):
                    y = results[label]
                    y["delays"] += 1
                    y["pages"] += r["req"]
                    y["with loss"] += int(r["loss"] > 0)
                    y["lost"] += r["loss"]
    print("condition | triggered | pages | with loss | unstored tokens")
    for l, y in results.items():
        print(l, *y.values())


if __name__ == "__main__":
    measure(Path(sys.argv[1]), sys.argv[2:])
