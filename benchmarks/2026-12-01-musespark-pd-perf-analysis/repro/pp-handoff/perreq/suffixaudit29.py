"""Reconcile likely transferred pages against decoder landing counters.
For rooms without the logged radix hit, infer a full transfer. The log
period is measured by receipt. The estimate uses client first token time,
so late output or a boundary-straddling room affects adjacent minutes.
"""

import re
from pathlib import Path

import numpy as np

from aligned29 import BOUNDS, NAMES


def live(stub):
    data = []
    for line in Path(stub + ".suffix29").read_text(errors="replace").splitlines():
        r = re.search(
            r"(\d\d):(\d\d):(\d\d) TP0 .*?rooms=(\d+) transfers=(\d+) pages=(\d+) largest=(\d+) multi=(\d+) .*?restores=(\d+) pieces=(\d+)",
            line,
        )
        if r:
            h, m, s, *counts = map(int, r.groups())
            data.append([3600 * h + 60 * m + s, *counts])
    return np.array(data)


def check(name, lo, hi):
    if "spep" in name:
        return
    x = np.load(name + ".brooms29.npy")
    for d, suf in enumerate(("decode", "decode2")):
        a = x[x[:, 0] == d]
        c = live(name + "." + suf)
        i = np.flatnonzero((c[:-1, 0] >= lo) & (c[1:, 0] < hi)) + 1
        assert np.all((np.diff(c[:, 0])[i - 1] >= 60) & (np.diff(c[:, 0])[i - 1] <= 62))
        receipts = c[i, 3]
        per = np.array(
            [
                [len(t), t[:, 14].sum(), np.ceil(t[:, 14] / c[j, 4]).sum()]
                for j in i
                for t in [a[(a[:, 2] >= c[j - 1, 0] * 1e6) & (a[:, 2] < c[j, 0] * 1e6)]]
            ]
        )
        counts = c[i, 1:].sum(0)
        print(
            name,
            d,
            "minutes",
            len(i),
            "actual vs inferred",
            "rooms",
            counts[0],
            int(per[:, 0].sum()),
            "pages",
            int(receipts.sum()),
            int(per[:, 1].sum()),
            "xfer",
            counts[1],
            int(per[:, 2].sum()),
            "cap",
            np.unique(c[i, 4]),
            "restores",
            counts[-2],
            "page r",
            round(np.corrcoef(receipts, per[:, 1])[0, 1], 4),
            flush=True,
        )
    a = x[(x[:, 2] >= 1e6 * (lo + 3)) & (x[:, 2] < 1e6 * (hi - 2))]
    print(
        "all",
        len(a),
        "positive hit",
        a[:, 15].sum(),
        "pages",
        a[:, 14].sum(),
        "fresh",
        a[:, 5].sum(),
    )
    for k, m in [
        ("large fresh", a[:, 5] >= 65536),
        ("small fresh, large D", (a[:, 5] < 8192) & (a[:, 14] >= 256)),
        ("other", (a[:, 5] < 65536) & ~((a[:, 5] < 8192) & (a[:, 14] >= 256))),
    ]:
        z = a[m]
        if k == "small fresh, large D":
            assert np.all(z[:, 16] + z[:, 17] + z[:, 5] == z[:, 4])
            print(
                "device and host hits at admission",
                z[:, 16].sum(),
                z[:, 17].sum(),
                "any device hits",
                sum(z[:, 16] > 0),
                "device beyond D hit",
                np.minimum((z[:, 16] - z[:, 13]).clip(min=0) // 256, z[:, 14]).sum(),
            )
            for rec in [0, 1]:
                g = z[z[:, 11] == rec]
                print(
                    "recall",
                    rec,
                    len(g),
                    "pages",
                    g[:, 14].sum(),
                    "fresh",
                    g[:, 5].sum(),
                    "device",
                    g[:, 16].sum(),
                    "host",
                    g[:, 17].sum(),
                )
        print(
            k,
            len(z),
            "positive hit",
            z[:, 15].sum(),
            "pages",
            z[:, 14].sum(),
            "fraction",
            round(z[:, 14].sum() / a[:, 14].sum(), 4),
            "held",
            z[:, 13].sum(),
            "offered",
            z[:, 10].sum(),
            "pulled",
            z[:, 11].sum(),
            "fresh",
            z[:, 5].sum(),
        )


if __name__ == "__main__":
    for name, span in zip(NAMES, BOUNDS):
        check(name, *span)
