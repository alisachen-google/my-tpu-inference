"""Aggregate both D replicas only after conserving every incoming page."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def report(path):
    group = defaultdict(list)
    for row in path.read_text().splitlines():
        x = json.loads(row)
        group[x["run"], x["ratio"]].append(x)
    for (name, ratio), pair in sorted(group.items()):
        if len(pair) < 2:
            continue
        assert sorted(x["worker"] for x in pair) == [0, 1]
        t = Counter()
        for x in pair:
            t.update(x["t"])
        n = sum(x["stats"]["incoming"] for x in pair)
        assert n == sum(
            t[k]
            for k in (
                "first",
                "pending",
                "forced",
                "miss_full",
                "miss_swa",
                "miss_replace",
            )
        )
        assert t["miss_replace"] == 0
        assert t["hit_total"] == t["idle_hold"] + t["hit_protected"]
        seconds = sum(x["idle_seconds"] for x in pair)
        elapsed = sum(x["elapsed"] for x in pair)
        eviction = t["miss_full"] + t["miss_swa"]
        thresholds = (1, 5, 10, 30, 60, 120)
        d = {
            k: t[k]
            for k in (
                "forced",
                "pending",
                "first",
                "miss_full",
                "miss_swa",
                "hit_protected",
                "idle_hold",
                "hit_total",
                "requests",
            )
        }
        seconds_by = {
            k[8:]: round(t[k] / seconds * 100, 4) for k in t if k.startswith("seconds_")
        }
        d.update(
            seconds_by=seconds_by,
            evictable_prompt=round(seconds / elapsed, 3),
            hot_ratio=round(t["idle_hold"] / t["hit_total"] * 100, 3),
            returned=eviction,
            received=n,
            evicted_share=round(eviction / n * 100, 3),
            seconds=thresholds,
        )
        for kind, count in [("lost", eviction), ("hold", t["idle_hold"])]:
            ages = [t[kind + "_within_" + str(k)] for k in thresholds]
            assert sorted(ages) == ages and ages[-1] <= count
            d[kind] = ages
            d[kind + "_pct"] = (
                [round(x / count * 100, 2) for x in ages] if count else []
            )
        yield dict(run=name, ratio=ratio, **d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    for x in report(p.parse_args().file):
        print(json.dumps(x))
