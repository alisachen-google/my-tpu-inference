"""D program width changes around the first-token time. No request identity
on the device. Compare with a placebo time shift on the very same D and
on the other D; no width increase is assigned to a specific request.
"""

from pathlib import Path
import sys
import csv
import numpy as np


def scan(n, base, device):
    z = np.load(base / (n + ".ext.npz"))
    x, a = z["x"], z["ages"]
    day = int(x[0, 1].min() // 86400) * 86400
    last = a[:, 5] - day
    cp, ft = x[:, 4] - day, x[:, 5] - day
    lead = ft - cp
    valid = (
        (a[:, 0] >= 0)
        & (x[:, 3] <= a[:, 2])
        & (a[:, 2] <= a[:, 5])
        & (last <= ft)
        & (ft >= x[:, 1].min() - day + 60)
        & (ft <= ft.max() - 60)
    )
    for rank, label in enumerate(("decode", "decode2")):
        c = np.load(device / (n + "." + label + ".cycle86.npy"))
        st = c[:, 0]
        assert st[0] < ft[valid].min() - 0.1 < ft[valid].max() + 0.1 < st[-1]
        high = c[:, 2].max()
        rise = st[1:][(c[:-1, 3] > c[:-1, 2]) & (c[:-1, 1] < 50)]
        down = st[1:][(c[:-1, 3] < c[:-1, 2]) & (c[:-1, 1] < 50)]
        for mode, subset in (
            ("near", valid & (lead < 0.025) & (cp - last >= 0.1)),
            ("early", valid & (lead < 0.1) & (lead >= 0.025)),
            ("far", valid & (lead >= 0.25)),
            ("all", valid),
        ):
            for band, start, stop in (
                ("before", -0.100, -0.040),
                ("rise", -0.040, 0.005),
                ("narrow", -0.025, 0.0),
                ("after", 0.005, 0.050),
            ):
                for window, times in (("client", ft), ("check", cp), ("stage", last)):
                    for role, same in (("selected", True), ("other", False)):
                        t = times[subset & ((x[:, 0] == rank) == same)]
                        if len(t) == 0:
                            continue

                        def inside(edges):
                            return int(
                                np.sum(
                                    np.searchsorted(edges, t + stop)
                                    > np.searchsorted(edges, t + start)
                                )
                            )

                        prior = np.searchsorted(st, t + start) - 1
                        after = np.searchsorted(st, t + stop) - 1
                        clean = (c[prior, 1] <= 50) & (c[after, 1] <= 50)
                        yield dict(
                            run=n,
                            rank=rank,
                            group=mode,
                            band=band,
                            reference=window,
                            side=role,
                            cap=int(high),
                            n=len(t),
                            rise=inside(rise),
                            fall=inside(down),
                            clean=int(clean.sum()),
                            slack=int(np.sum(clean & (c[prior, 2] < high))),
                            filled=int(np.sum(clean & (c[after, 2] > c[prior, 2]))),
                        )


if __name__ == "__main__":
    w = None
    for n in sys.argv[3:]:
        for row in scan(n, *map(Path, sys.argv[1:3])):
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(row)
