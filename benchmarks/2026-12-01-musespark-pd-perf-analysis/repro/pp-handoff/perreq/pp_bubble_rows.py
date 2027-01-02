"""Keep a batch geometry only when all relaxed assignments agree.

Input and output tables must remain private. Run inside the log directory
with the job name, raw step directory and output directory as arguments.
"""

import sys
from pathlib import Path

import numpy as np
from rowfit29 import inputs, model, solve, validate_repeats

n, source, folder = sys.argv[1:]
log = Path(f"stall/{n}.prefill.gz")
ladder, slope = model(log)
print("ladder", ladder, slope)
base = str(Path(source) / n)
x, starts, short, probes = inputs(base, log)
broad = solve(x, starts, short, probes, 20, 72, 0, True)
alt = solve(x, starts, short, probes, 24, 96, 0, False)
assert len(broad) == len(alt) == len(x)
for i in range(len(x)):
    assert broad[i] <= alt[i]
    broad[i].update(alt[i])
validate_repeats(base, x, broad)
print("x", x.shape, "broad", len(broad), sum(len(z) > 0 for z in broad.values()))
step = []
uncertain = 0
owners = []
delays = []
for i in range(len(x)):
    options = broad[i]
    shapes = {tuple(sorted((p, t) for p, t, j in q)) for q in options}
    if len(shapes) != 1:
        uncertain += 1
        continue
    shape = next(iter(shapes))
    assert len(shape) == x[i, 1] and sum(t for p, t in shape) == x[i, 2]
    step.extend((i, p, t) for p, t in shape)
    ordered = {tuple(sorted(batch)) for batch in options}
    if len(ordered) == 1:
        labels = next(iter(ordered))
        owners.extend((i, p, t, j) for p, t, j in labels)
        for p, t, j in labels:
            if j >= 0:
                continue
            startp, fresh, checkpoint, _ = short[-j - 1]
            if startp == p and p // 131072 == (p + fresh) // 131072:
                delays.append(i - checkpoint)
print(
    "initial vs checkpoint range",
    len(delays),
    min(delays),
    max(delays),
    sum(d > 1 for d in delays),
)
print("unresolved", uncertain, "recovered", len(step))
np.savez(
    Path(folder) / (n + ".rows.npz"),
    x=x,
    owners=np.asarray(owners),
    rows=np.asarray(step),
    ladder=ladder,
    slope=slope,
)
