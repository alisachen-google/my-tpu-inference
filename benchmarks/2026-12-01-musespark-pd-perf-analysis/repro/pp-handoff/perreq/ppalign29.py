"""Make a common, checked prefix for ppstep_join on rotated PP8 logs.

Logs must begin at startup. Never infer the tail from the number of active
slots. Detect the unique launch offset where every reported batch matches
the executed token bucket, and require the batch sequence to match on all
eight stages. Output only the common span and preserve the input. Pass a
new output prefix and a UTC cutoff so that missing rotations fail closed.
"""

import argparse
from collections import defaultdict
from pathlib import Path

from ppstep_lib import is_fwd, sec
from trip29 import ORDER


def align(source, target, until):
    if source == target:
        raise ValueError("use a separate prefix")
    batches = defaultdict(list)
    batch_lines = []
    for line in Path(source + ".batch.tsv").open():
        v = line.split()
        rank = int(v[1])
        batch_lines.append((rank, len(batches[rank]), line))
        batches[rank].append(tuple(map(int, v[4:6])))
    assert set(batches) == set(range(len(ORDER)))
    count = min(map(len, batches.values()))
    assert count > 0 and all(
        row[:count] == batches[0][:count] for row in batches.values()
    )
    launches = defaultdict(list)
    for line in Path(source + ".runs.tsv").open():
        device, t, _, _, op = line.split()
        if is_fwd(op):
            launches[device].append((float(t), int(op.split("split")[1].split("_")[0])))
    keep = {}
    for i, device in enumerate(ORDER):
        calls = launches[device]
        start = min(v for t, v in calls)
        actual = [v - start + 1 for t, v in calls]
        wanted = [max(1, (tokens + 1023) // 1024) for _, tokens in batches[i]]
        offsets = [
            j
            for j in range(len(actual) - len(wanted) + 1)
            if actual[j : j + len(wanted)] == wanted
        ]
        if len(offsets) != 1:
            raise ValueError(f"stage {i} has {len(offsets)} alignments")
        off = offsets[0]
        assert calls[off + count - 1][0] >= sec(until)
        keep[device] = (off, off + count)
        print(i, len(wanted), off, len(actual) - off - len(wanted), count)
    with Path(target + ".batch.tsv").open("w") as dst:
        for i, j, line in batch_lines:
            if j < count:
                dst.write(line)
    seen = defaultdict(int)
    with Path(target + ".runs.tsv").open("w") as dst:
        for l in Path(source + ".runs.tsv").open():
            device, _, _, _, op = l.split()
            if device not in keep:
                continue
            a, b = keep[device]
            if a <= seen[device] < b:
                dst.write(l)
            if is_fwd(op):
                seen[device] += 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("target")
    p.add_argument("until")
    args = p.parse_args()
    align(args.source, args.target, args.until)
