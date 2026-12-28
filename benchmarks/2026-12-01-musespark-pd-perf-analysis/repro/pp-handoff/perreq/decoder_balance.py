"""Assess load signals for choosing a decode replica using synchronized seconds.

Run in the experiment directory with an explicit per-replica decode cap and
one or more run names. For fused bf16 draft runs pass --fused. For 1P:3D
pass --replicas 3. Each row compares one pair from the same job. Results for
different pairs overlap and cannot be summed. The counters
are snapshots. Resident KV includes transfers, so this estimates association,
not the effect of moving a conversation.
"""
import argparse
import gzip
import re
import statistics as st
from itertools import combinations
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from decoder_gaps import EXE, sec

LOAD = re.compile(
    rb"#running-req: (\d+), #full token: (\d+).*?full token usage: ([\d.]+).*?"
    rb"pre-allocated usage: ([\d.]+), #prealloc-req: (\d+), #transfer-req: (\d+).*?"
    rb"#queue-req: (\d+)"
)


def series(name, role, fused=False):
    root = Path("stall")
    a, b = map(sec, (root / (name + ".collect.txt")).read_text().split()[2:5:2])
    if b < a:
        b += 86400

    def clock(stamp):
        # Relative to this job, so warmup and drain cannot enter the timed analysis.
        return a + (sec(stamp) - a) % 86400

    marker = (b"dflash_draft_worker_" if fused else b"dflash2_")
    key = b"0x0x0_TC0)ExecutablesComplete(" + marker
    loads = defaultdict(list)
    ticks = defaultdict(list)
    with gzip.open(root / (name + "." + role + ".gz")) as src:
        for line in src:
            if b"Decode batch," in line and b" TP0 " in line[:48]:
                if m := LOAD.search(line):
                    loads[clock(line[12:20])].append(tuple(map(float, m.groups())))
            elif key in line:
                if m := EXE.match(line):
                    t = clock(m[1])
                    ticks[t].append(t + int(m[2]) / 1e6)
    out = {}
    for t in range(a + 300, min(a + 3500, b)):
        x = ticks[t]
        if t in loads and len(x) >= 15 and x[-1] - x[0] >= 0.8:
            ms = 1000 * (x[-1] - x[0]) / (len(x) - 1)
            out[t] = (*map(st.mean, zip(*loads[t])), ms)
    return out


def compare(name, cap, one, two, threshold=500000):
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
    # at least the requested extra resident tokens or estimated non-transfer tokens.
    for score in (
        lambda x: x[1],
        lambda x: x[1] * (1 - x[3] / x[2]) if x[2] > 0 else 0,
    ):
        delta = []
        by_replica = [[], []]
        for a, b in same:
            diff = score(a) - score(b)
            if abs(diff) >= threshold:
                ms = (a[-1] - b[-1]) * (1 if diff > 0 else -1)
                delta.append(ms)
                by_replica[int(diff < 0)].append(ms)
        medians = [round(st.median(g), 3) if g else None
                   for g in (delta, *by_replica)]
        answer.append((len(delta), *medians))
    return answer


def rows(spec):
    name, args = spec
    roles = ("decode", "decode2", "decode3")[:args.replicas]
    samples = [series(name, role, args.fused) for role in roles]
    if not all(samples):
        raise ValueError(f"{name} lacks busy samples. Check the draft mode and role logs")
    result = []
    for i, j in combinations(range(len(samples)), 2):
        label = name if args.replicas == 2 else f"{name}[{i+1},{j+1}]"
        result.append(compare(label, args.cap, samples[i], samples[j], args.min_tokens))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replicas", type=int, default=2, choices=(2, 3))
    ap.add_argument("--fused", action="store_true")
    ap.add_argument("--min-tokens", type=int, default=500000)
    ap.add_argument("cap", type=int)
    ap.add_argument("names", nargs="+")
    args = ap.parse_args()
    if args.min_tokens <= 0 or args.cap <= 0:
        ap.error("cap and min-tokens must be positive")
    print("run shared_s spare_rows_pct at_cap_s resident(n,ms,first,second) net(n,ms,first,second)")
    with ProcessPoolExecutor(4) as pool:
        for batch in pool.map(rows, [(name, args) for name in args.names]):
            for row in batch:
                print(*row, flush=True)
