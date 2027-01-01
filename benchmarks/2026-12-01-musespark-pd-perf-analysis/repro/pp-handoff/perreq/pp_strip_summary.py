"""Compare the slowest TP rank in the same deterministic per-trial page permutation.
Exclude the first verification trial. Bootstrap paired ratios over trials.
"""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def group(path):
    ret = defaultdict(dict)
    done = None
    with path.open() as f:
        for line in f:
            if line.startswith("SAMPLE "):
                arm, pages, chunk, trial, pos, *v = line.split(" ", 1)[1].split(",")
                assert len(v) == 8
                k = (int(pages), int(chunk), arm)
                if int(trial) in ret[k]:
                    raise ValueError("duplicate")
                ret[k][int(trial)] = (int(pos), *map(float, v))
            if line.startswith("validated "):
                assert done is None
                done = int(line.split()[1])
    if not ret or not done:
        raise ValueError("incomplete")
    assert all(0 in r and len(r) >= 3 for r in ret.values())
    return ret, done


def summarize(name, path, reference):
    a, total = group(path)
    for (pages, budget, subject), arm in a.items():
        if subject == reference:
            continue
        if (pages, budget, reference) not in a:
            raise ValueError("unknown control")
        control = a[pages, budget, reference]
        assert set(arm) == set(control) == set(range(len(arm)))
        x = np.array([arm[k] for k in range(1, len(arm))])
        y = np.array([control[k] for k in range(1, len(arm))])
        assert (
            np.all(x[:, 0] != y[:, 0])
            and np.all(x[:, 1:3] > 0)
            and np.all(y[:, 1:3] > 0)
        )
        effects = (x[:, 1:3] / y[:, 1:3] - 1) * 100
        rng = np.random.default_rng(9988)
        samples = rng.integers(len(effects), size=(20000, len(effects)))
        p = np.percentile(np.median(effects[samples, 0], axis=1), [2.5, 97.5])
        row = dict(
            experiment=name,
            control=reference,
            arm=subject,
            pages=pages,
            budget=budget,
            rounds=len(x),
            bytes_per_trial=total,
            base_ms=np.median(y[:, 1]) * 1000,
            subject_ms=np.median(x[:, 1]) * 1000,
            median_delta_pct=np.median(effects[:, 0]),
            lo_pct=p[0],
            hi_pct=p[1],
            wins=int(sum(effects[:, 0] < 0)),
            first_pct=np.median(effects[x[:, 0] < y[:, 0], 0]),
            last_pct=np.median(effects[x[:, 0] > y[:, 0], 0]),
            base_cpu_s=np.median(y[:, 2]),
            cpu_s=np.median(x[:, 2]),
            cpu_delta_pct=np.median(effects[:, 1]),
            base_reserve_ms=np.median(y[:, 3]) * 1000,
            reserve_ms=np.median(x[:, 3]) * 1000,
        )
        assert all(isinstance(v, str) or math.isfinite(v) for v in row.values())
        yield {
            k: round(float(v), 5) if not isinstance(v, (int, str)) else v
            for k, v in row.items()
        }


if __name__ == "__main__":
    writer = None
    for file in sys.argv[2:]:
        name, value = file.split("=", 1)
        for r in summarize(name, Path(value), sys.argv[1]):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, r.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(r)
