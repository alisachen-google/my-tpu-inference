"""Attribute PP launch-to-last-forward time on a buffered pipeline.

Inputs share the prefix of ppstep_parse and the .steps from ppstep_join.
Match the full stage order and bucket IDs before measuring a step.
Program starts use the PJRT FIFO lower bound on each device. A visible gap
can include device dependencies, queueing or other programs. These times
overlap between steps. They do not partition profile wall time.
"""

import collections
import statistics as st
import sys
from ppstep_lib import fwd_list, load_runs

ORDER = [
    "0x0x0_TC0",
    "0x0x0_TC1",
    "0x1x0_TC0",
    "0x1x0_TC1",
    "1x1x0_TC0",
    "1x1x0_TC1",
    "1x0x0_TC0",
    "1x0x0_TC1",
]


def measure(base):
    tracks = load_runs(base + ".runs.tsv")
    runs = [fwd_list(tracks[d]) for d in ORDER]
    norm = [min(z[3] for z in v) - 1 for v in runs]
    common = min(map(len, runs))
    offset = {round(q[0], 6): i for i, q in enumerate(runs[0][-common:], -common)}
    result = []
    fail = collections.Counter()
    prior = {}
    for line in open(base + ".steps"):
        v = line.split()
        k = offset.get(float(v[0]))
        if k is None or k == -common:
            fail["alignment"] += 1
            continue
        fw = [r[k] for r in runs]
        if any((u[3] - d) * 1024 != int(v[9]) for u, d in zip(fw, norm)):
            fail["bucket"] += 1
            continue
        if any(
            abs(1000 * (u[2] - u[1]) - float(v[12 + i])) > 0.012
            for i, u in enumerate(fw)
        ):
            fail["duration"] += 1
            continue
        if any(b[2] < a[2] for a, b in zip(fw, fw[1:])):
            fail["end ordering"] += 1
            continue
        service = sum(u[2] - u[1] for u in fw)
        first = fw[0][1] - fw[0][0]
        total = fw[-1][2] - fw[0][0]
        busy = late = devices = early = 0.0
        for i in range(1, len(fw)):
            origin = fw[i - 1][2]
            launch, start = fw[i][:2]
            prev = runs[i][k - 1][2]
            busy += max(prev - origin, 0)
            late += max(launch - max(origin, prev), 0)
            devices += max(start - max(launch, origin, prev), 0)
            early += min(start - origin, 0)
        assert abs(total - (service + first + busy + late + devices + early)) < 1e-6
        bucket = int(v[9]) // 1024
        earlier = [prior[j] for j in range(k - 7, k) if j in prior]
        prior[k] = bucket
        result.append(
            (
                k,
                bucket,
                v[10],
                int(v[1]),
                int(v[2]),
                int(v[3]),
                int(v[4]),
                int(v[5]),
                max(earlier, default=-1),
                *(
                    1000 * a
                    for a in (total, service, first, busy, late, devices, early)
                ),
                [1000 * (u[2] - u[1]) for u in fw],
                int(v[11]),
            )
        )
    return result, fail


def groups(base):
    rows, fail = measure(base)
    print(base, len(rows), dict(fail), flush=True)
    print(
        "steps, mean tokens, trip, service, first wait, predecessor busy, late launch, other wait, signed overlap, p90 trip ms"
    )
    for label, select in [
        ("all", lambda r: True),
        ("single", lambda r: r[3] == 1),
        ("multi", lambda r: r[3] > 1),
        ("small", lambda r: r[1] == 1),
        ("small after small", lambda r: r[1] == r[8] == 1),
        ("small after large", lambda r: r[1] == 1 and r[8] >= 4),
        ("first hit", lambda r: r[2] == "F"),
        ("queue zero", lambda r: r[7] == 0),
        ("queue positive", lambda r: r[7] > 0),
    ]:
        data = [r for r in rows if select(r)]
        if not data:
            continue
        print(
            label,
            len(data),
            *(round(st.fmean(r[i] for r in data), 2) for i in [4, *range(9, 16)]),
            round(sorted(r[9] for r in data)[int(0.9 * len(data))], 2),
        )
    print("stages", *(round(st.fmean(z), 2) for z in zip(*(r[16] for r in rows))))


if __name__ == "__main__":
    for b in sys.argv[1:]:
        groups(b)
