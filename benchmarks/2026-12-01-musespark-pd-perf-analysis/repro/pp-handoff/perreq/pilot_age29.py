"""Compare 1P2D pilot logs by elapsed client time, excluding drain.

Usage from a directory with stall/ and perreq/
    python3 pilot_age29.py ARM_A ARM_B [seconds]

Same hardware, trace and admission settings required. This view supplements
wall-clock overlap when clients begin at different times. Each decoder's
first TC0 contributes PJRT intervals between consecutive events. Treat the
measurements as descriptive. One-second samples use approximate context
across two hosts, subject to client timing and host-side gaps.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from decoder_gaps import sec
from fused_pair_service import combine, service, stats


def benchmark_bounds(name, seconds):
    a, b = map(sec, Path("stall", name + ".collect.txt").read_text().split()[2:5:2])
    if b - a < seconds - 1:
        raise ValueError("Requested window exceeds the client duration")
    return a, min(b, a + seconds)


def compare(names, seconds):
    times = [benchmark_bounds(n, seconds) for n in names]
    with ProcessPoolExecutor(4) as pool:
        tasks = [
            [pool.submit(service, (n, r)) for r in ("decode", "decode2")] for n in names
        ]
        results = [[f.result() for f in row] for row in tasks]
    print(
        "elapsed_s arm matching steps running transfers target_ms draft_ms "
        "spec_ms copy_ms other_ms empty_ms total_ms"
    )
    for warm in (1, 180, 300):
        if warm >= seconds - 60:
            continue
        x, y = [
            combine(n, parts, a + warm, b)
            for n, parts, (a, b) in zip(names, results, times)
        ]
        for n, d in zip(names, (x, y)):
            raw = d["raw"]
            if (
                raw["steps"] == 0
                or abs(raw["unquant_parts"] / raw["steps"] - 1) >= 0.05
            ):
                raise ValueError("Need a fused target marker per draft")
            if raw["seconds"] < 0.7 * (seconds - warm):
                raise ValueError("Check decode log coverage")
            print(warm, n, "raw", *stats(d, {"raw": raw["steps"]}))
        for level in ("load", "context", "balance"):
            common = {
                k: min(x[k]["steps"], y[k]["steps"])
                for k in x.keys() & y.keys()
                if isinstance(k, tuple)
                and k[0] == level
                and min(x[k]["seconds"], y[k]["seconds"]) >= 5
            }
            if not common:
                continue
            for n, d in zip(names, (x, y)):
                print(warm, n, level, *stats(d, common))
            if level == "balance":
                for label, low, high in [
                    ("meanRoundedAtMost3", 0, 4),
                    ("meanRounded4to6", 4, 7),
                    ("meanRounded7plus", 7, 1000),
                ]:
                    sub = {k: v for k, v in common.items() if low <= k[1] < high}
                    if sub:
                        for n, d in zip(names, (x, y)):
                            print(warm, n, label, *stats(d, sub))


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or sys.argv[1] == sys.argv[2]:
        raise SystemExit("Usage: pilot_age29.py ARM_A ARM_B [seconds]")
    compare(sys.argv[1:3], int(sys.argv[3]) if len(sys.argv) == 4 else 900)
