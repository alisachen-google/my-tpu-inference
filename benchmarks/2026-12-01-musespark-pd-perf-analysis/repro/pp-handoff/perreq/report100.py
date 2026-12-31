"""Pool use per replica, weighted by dt. No overlap between the five owners."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def report(path):
    groups = defaultdict(dict)
    for s in path.read_text().splitlines():
        x = json.loads(s)
        key = x["run"], x["ratio"]
        k = x["policy"], x["worker"]
        assert k not in groups[key]
        groups[key][k] = x
    for (run, ratio), pair in sorted(groups.items()):
        if any(("all", d) not in pair for d in range(2)):
            continue
        base = [pair["all", i] for i in (0, 1)]
        assert len({x["cap"] for x in base}) == 1
        elapsed = sum(x["elapsed"] for x in base)

        def avg(k):
            return sum(x["mean"][k] * x["elapsed"] for x in base) / elapsed

        cap = base[0]["cap"]
        means = {k: avg(k) for k in base[0]["mean"]}
        used = means["used"]
        assert abs(used + means["free"] - cap) < 1e-5
        assert (
            abs(
                used
                - sum(
                    means[k]
                    for k in ["prompt", "boundary", "growth", "mixed", "output"]
                )
            )
            < 1e-5
        )
        assert abs(used - sum(means[k] for k in ["protect", "evict", "private"])) < 1e-5
        counts = {}
        for pk in ("all", "drop_output", "prompt"):
            if not all((pk, d) in pair for d in range(2)):
                continue
            g = [pair[pk, d] for d in range(2)]
            assert all(
                abs(x["elapsed"] - b["elapsed"]) < 1e-5
                and x["stats"]["requests"] == b["stats"]["requests"]
                and x["stats"]["actual"] == b["stats"]["actual"]
                for x, b in zip(g, base, strict=True)
            )
            counts[pk] = [
                sum(x["stats"][j] for x in g)
                for j in ("incoming", "large", "full_evict", "collateral")
            ]
        out = dict(
            run=run,
            ratio=ratio,
            cap=cap,
            elapsed_s=round(elapsed, 2),
            requests=sum(x["stats"]["requests"] for x in base),
            actual=sum(x["stats"]["actual"] for x in base),
            mean={k: round(v, 3) for k, v in means.items()},
            shares={k: round(100 * v / used, 5) for k, v in means.items()},
            counts=counts,
            occupancy=round(100 * used / cap, 3),
            above95=round(
                100 * sum(x["over95"] * x["elapsed"] for x in base) / elapsed, 3
            ),
            evictable_output=round(100 * avg("output") / avg("evict"), 3),
            output_d=[x["output"] for x in base],
        )
        tree = avg("protect") + avg("evict")
        completed = avg("output") + avg("mixed")
        out["tree_prompt_pct"] = round(100 * (tree - completed) / tree, 4)
        out["tree_output_pct"] = round(100 * avg("output") / tree, 4)
        out["private_prompt"] = round(
            avg("private") - avg("boundary") - avg("growth"), 3
        )
        out["evictable_prompt"] = round(avg("evict") - completed, 3)
        yield out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    for z in report(p.parse_args().path):
        print(json.dumps(z, sort_keys=True))
