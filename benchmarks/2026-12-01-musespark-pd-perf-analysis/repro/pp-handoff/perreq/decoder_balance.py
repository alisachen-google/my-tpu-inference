"""Assess load signals for choosing a decode replica using synchronized seconds.

Run in the experiment directory with an explicit per-replica decode cap and
one or more run names. Compares two replicas from the same job. The counters
are snapshots. Resident KV includes transfers, so this estimates association,
not the effect of moving a conversation.
"""
import gzip
import re
import statistics as st
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from decoder_gaps import EXE, sec

LOAD = re.compile(
    rb"#running-req: (\d+), #full token: (\d+).*?full token usage: ([\d.]+).*?"
    rb"pre-allocated usage: ([\d.]+), #prealloc-req: (\d+), #transfer-req: (\d+).*?"
    rb"#queue-req: (\d+)"
)


def series(name, role):
    root = Path("stall")
    a, b = map(sec, (root / (name + ".collect.txt")).read_text().split()[2:5:2])
    loads = defaultdict(list)
    ticks = defaultdict(list)
    with gzip.open(root / (name + "." + role + ".gz")) as src:
        for line in src:
            if b"Decode batch," in line and b" TP0 " in line[:48]:
                if m := LOAD.search(line):
                    loads[sec(line[12:20])].append(tuple(map(float, m.groups())))
            elif b"0x0x0_TC0)ExecutablesComplete(dflash2_" in line:
                if m := EXE.match(line):
                    t = sec(m[1])
                    ticks[t].append(t + int(m[2]) / 1e6)
    out = {}
    for t in range(a + 300, min(a + 3500, b)):
        x = ticks[t]
        if t in loads and len(x) >= 15 and x[-1] - x[0] >= 0.8:
            ms = 1000 * (x[-1] - x[0]) / (len(x) - 1)
            out[t] = (*map(st.mean, zip(*loads[t])), ms)
    return out


def report(spec):
    name, cap = spec
    one, two = (series(name, k) for k in ("decode", "decode2"))
    pairs = [(one[t], two[t]) for t in one.keys() & two.keys()]
    # Count opportunities, including only work that already finished transfer.
    available = sum(
        min(max(0, cap - y[0]), x[6]) for a, b in pairs for x, y in ((a, b), (b, a))
    )
    total = sum(x[0] + y[0] for x, y in pairs)
    answer = [name, len(pairs), round(100 * available / total, 2) if total else None]
    same = [(x, y) for x, y in pairs if x[0] == y[0] == cap]
    answer.append(len(same))
    # Both replicas at cap. Measure the step penalty on the side with
    # >=0.5M extra resident tokens or >=0.5M estimated non-transfer tokens.
    for score in (
        lambda x: x[1],
        lambda x: x[1] * (1 - x[3] / x[2]) if x[2] > 0 else 0,
    ):
        delta = []
        by_replica = [[], []]
        for a, b in same:
            diff = score(a) - score(b)
            if abs(diff) >= 500000:
                ms = (a[-1] - b[-1]) * (1 if diff > 0 else -1)
                delta.append(ms)
                by_replica[int(diff < 0)].append(ms)
        medians = [round(st.median(g), 3) if g else None
                   for g in (delta, *by_replica)]
        answer.append((len(delta), *medians))
    return answer


if __name__ == "__main__":
    print("run shared_s spare_rows_pct at_cap_s resident(n,ms,first,second) net(n,ms,first,second)")
    with ProcessPoolExecutor(4) as pool:
        for row in pool.map(report, [(name, int(sys.argv[1])) for name in sys.argv[2:]]):
            print(*row, flush=True)
