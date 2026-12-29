"""Compute per-completion transfers from rank-zero PP counters.
Use the first and last complete snapshots within the client window.
"""

import argparse, gzip, re
from collections import defaultdict
from target_mix import extract


def run(path, log):
    t, _ = extract(path)
    first = min(v.start for v in t.values()) % 86400
    last = max(v.end for v in t.values()) % 86400
    assert first < last
    data = defaultdict(list)
    with gzip.open(log, "rt", errors="replace") as f:
        for s in f:
            if " PP0 " not in s[:80] or "[dram-offload]" not in s:
                continue
            m = re.search(r"(\d\d):(\d\d):(\d\d) PP0 .*?\[dram-offload\] (\w+) (.+)", s)
            if not m:
                continue
            tick = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
            fields = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", m[5])}
            if fields and first <= tick <= last:
                data[m[4]].append((tick, fields))
    for kind, snapshots in data.items():
        s, a = snapshots[0]
        e, b = snapshots[-1]
        n = sum(s < v.end % 86400 <= e for v in t.values())
        delta = {k: v - a.get(k, 0) for k, v in b.items()}
        assert n > 0 and e > s
        keep = (
            "offers",
            "pulls",
            "pulled_tokens",
            "filtered_offers",
            "started",
            "stored",
            "declined",
            "prefix_missing",
            "push_started",
            "push_stored",
            "recall_offers",
            "recall_pulls",
            "recall_pulled_pages",
            "recall_too_slow",
            "recall_late",
            "push_reused",
            "push_stale",
        )
        d = {k: v for k, v in delta.items() if k in keep}
        assert min(d.values()) >= 0
        print(kind, "s", e - s, "n", n, d)
        if kind in ("recall", "stage"):
            tok = delta.get("pulled_tokens", 256 * delta.get("recall_pulled_pages", 0))
            pulls = delta.get("pulls", delta.get("recall_pulls", 0))
            print(
                "pulled tokens per completion",
                round(tok / n, 1),
                "pulls per 100 completions",
                round(100 * pulls / n, 2),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile")
    p.add_argument("prefill")
    a = p.parse_args()
    run(a.profile, a.prefill)
