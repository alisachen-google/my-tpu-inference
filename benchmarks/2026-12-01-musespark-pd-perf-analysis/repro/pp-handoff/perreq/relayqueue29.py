"""Queue envelope for serialized, independent host restores.
Use seconds from client start and the observed D store offer second.
No host or TPU latency is being inferred."""

import numpy as np

from aligned29 import NAMES


def score(x, speed, offset, nmin=256, busy_limit=None):
    record = []
    y = x[x[:, 9] >= nmin]
    for d in range(2):
        t = y[y[:, 0] == d]
        enter = np.maximum(t[:, 18], t[:, 19] - t[:, 15] + offset)
        seq = np.lexsort((t[:, 18], enter))
        last = 0.0
        for j in seq:
            row = t[j]
            start = enter[j]
            duration = row[9] / speed
            gap = max(0, last - start)
            if busy_limit is not None and gap > busy_limit:
                continue
            last = start + gap + duration
            record.append(
                [
                    row[9],
                    gap,
                    row[19] - last,
                    row[19] - row[17] - last,
                    row[19] - row[16] - last,
                    row[14],
                ]
            )
    q = np.array(record)
    total = np.sum(q[:, 0])
    return (
        len(q),
        int(total),
        int((q[:, 2] < 0).sum()),
        int(q[q[:, 2] < 0, 0].sum()),
        int((q[:, 2] < 1.0).sum()),
        int(q[q[:, 2] < 1.0, 0].sum()),
        round(np.quantile(q[:, 1], 0.95), 3),
        round(np.quantile(q[:, 2], 0.10), 3),
    )


if __name__ == "__main__":
    for n in [NAMES[0], *NAMES[2:]]:
        x = np.load(n + ".relay29.npy")
        print(n)
        for rate in (256, 512, 768, 1024, 1536, 2048):
            print(rate, *score(x, rate, 1))
        for rate in (256, 512, 768, 1024, 2048):
            print("idle", rate, *score(x, rate, 1, busy_limit=0))
        for ofs in [0, 0.5]:
            print("512, time", ofs, *score(x, 512, ofs))
        for cnt in (8, 32, 128, 512):
            print("512, min", cnt, *score(x, 512, 1, cnt))
