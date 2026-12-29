"""Match several D targets to the same load distribution on continuous cycles.

First argument is the prefix of the unified .unified.events.gz and
.unified.avg29 files, followed by one or more 1P2D run prefixes with
.decode and .decode2 files of the same type. Use first_track.py and
load_programs.py for the Dec 29 BF16 and FP8 draft program names.
The weights are worker-seconds of support at the rarest arm per bin.
"""

from pathlib import Path
from statistics import fmean
import sys

from paired_cycles import group, load


def stack(prefix, unified):
    vals = []
    for leg in ["unified"] if unified else ["decode", "decode2"]:
        pair = [prefix + "." + leg + "." + tag for tag in ["events.gz", "avg29"]]
        vals.extend(load(pair, unified))
    if not vals:
        raise ValueError(Path(prefix).name)
    return vals


def compare(names):
    series = [stack(p, i == 0) for i, p in enumerate(names)]
    print("Number of observations, bin size, seconds of common support, bins")
    print("Rows, active M, target ms, draft ms, spec ms, other ms, gap ms, cycle ms")
    for obs in (2, 1):
        for unit in (131072, 262144, 524288):
            arms = [group(values, unit, obs, 6, 10, True) for values in series]
            common = sorted(set.intersection(*(set(arm) for arm in arms)))
            weights = {k: min(len(arm[k]) for arm in arms) for k in common}
            total = sum(weights.values())
            if not total:
                continue
            print(obs, unit, total, len(common))
            for name, arm in zip(names, arms, strict=True):
                result = {k: [fmean(col) for col in zip(*arm[k])] for k in common}
                print(
                    Path(name).name,
                    *(
                        round(sum(weights[k] * result[k][i] for k in common) / total, 4)
                        for i in (0, 1, 2, 3, 4, 5, 6, 8)
                    ),
                )


if __name__ == "__main__":
    compare(sys.argv[1:])
