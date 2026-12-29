"""Check full-KV reuse at initial admission against client cache counters.

Usage from archive parent: available_prefix.py NAME [NAME ...]. Read PP0 or
TP0 EP0. Match only uniquely identified rows by prompt length, uncached
count, and client time window up to first output. Report large differences,
with / without a sliding-window branching mark. The missing prefix is an
exposure measurement. No counterfactual speedup is assumed.
"""

import gzip
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from target_mix import extract

fields = re.compile(
    r"^\[\d+-\d+-\d+ (\d\d):(\d\d):(\d\d) (?:PP0|TP0 EP0) PID\d+\] "
    r"Recompute diag: rid=(\S+) isl=(\d+) waited=([\d.]+)s "
    r"full_kv_hit=(\d+) swa_branch=(\S+) host_promised=(\d+) "
    r"host_loaded=(\d+) prefix=(\d+) uncached=(\d+)"
)


def examine(name):
    turns, _ = extract(Path("perreq", name + ".jsonl"))
    origin = min(t.start for t in turns.values()) // 86400 * 86400
    assert max(t.end for t in turns.values()) <= origin + 86400
    by_prompt = defaultdict(list)
    for t in turns.values():
        by_prompt[t.prompt, t.new].append(t)
    seen = set()
    data = defaultdict(list)
    with gzip.open(
        Path("stall", name + ".prefill.gz"), "rt", errors="replace"
    ) as lines:
        for line in lines:
            if "Recompute diag:" not in line:
                continue
            m = fields.match(line)
            if not m or m[4] in seen:
                continue
            seen.add(m[4])
            stamp = origin + int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
            full, branch = int(m[7]), m[8] != "None"
            used, attempted = int(m[11]), int(m[12])
            hits = [
                t
                for t in by_prompt[int(m[5]), attempted]
                if t.start - 1 <= stamp <= t.start + t.ttft + 0.5
            ]
            if len(hits) != 1:
                continue
            data[hits[0]].append(
                (full - used, branch, float(m[6]), full, used, int(m[9]), int(m[10]))
            )
    unique = [(t, *v[0]) for t, v in data.items() if len(v) == 1]
    total = sum(t.new for t in turns.values())
    print(
        name,
        "completed, new, >=4096, unique matched, matched new",
        len(turns),
        total,
        sum(t.new >= 4096 for t in turns.values()),
        len(unique),
        sum(a[0].new for a in unique),
    )
    for name, rows in [
        ("positive", [r for r in unique if r[1] > 0]),
        ("large", [r for r in unique if r[1] >= 4096]),
        ("branch", [r for r in unique if r[1] >= 4096 and r[2]]),
        ("cold", [r for r in unique if r[4] == 0 and r[0].new >= 65536]),
    ]:
        if not rows:
            print(name, 0)
            continue
        extra = sum(r[1] for r in rows)
        print(
            name,
            "n full-used %new sum_new avgTTFT wait top",
            len(rows),
            extra,
            round(100 * extra / total, 3),
            sum(r[0].new for r in rows),
            round(fmean(r[0].ttft for r in rows), 3),
            round(fmean(r[3] for r in rows), 3),
            sorted([r[1] for r in rows], reverse=True)[:4],
        )


if __name__ == "__main__":
    for run in sys.argv[1:]:
        examine(run)
