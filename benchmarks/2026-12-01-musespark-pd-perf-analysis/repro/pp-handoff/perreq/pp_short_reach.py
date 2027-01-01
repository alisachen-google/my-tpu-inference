"""Short-bucket reach and possible global padding cost using per-step row fits.
Actual service is measured, not extrapolated to throughput.
"""

import csv
import sys
from pathlib import Path
import numpy as np
from pp_query_groups import blocks, features


def partial(p, w, size, static):
    """Count only whole unmasked global K blocks preceding the live Q rows."""
    if size != 512:
        raise ValueError(size)
    assert np.all(w <= size)
    before = np.where(w <= 256, 256, 512)
    after = (w + 127) // 128 * 128 if static else size
    return (after - before) * ((p + 1) // 1024) * 1024


def rows(n, table, base, mass, geometry):
    r = dict(np.load(table / (n + ".rows.npz")))
    a = np.load(base / (n + ".ext.npz"))["ages"]
    m = dict(np.load(mass / (n + ".edge.mass.npz")))
    v = np.load(geometry / (n + ".stages.npz"))["v"]
    x = r["x"]
    ok = m["valid"]
    terminal = a[ok, 1].astype(int)
    cnt = np.bincount(terminal, minlength=len(x))
    claim = np.bincount(terminal, m["total"][ok], minlength=len(x))
    service = v[:, 0, 2] - v[:, 0, 1]
    idx, p, w = r["rows"].T
    f = features(x, r["rows"], r["ladder"], float(r["slope"]))
    assert np.max(np.abs(x[:, 10] - service * 1000)) < 0.006
    for tag, mask in [
        ("all", x[:, 2] >= 1),
        ("short", x[:, 2] <= 512),
        ("tiny", x[:, 2] <= 256),
        ("big_short", (x[:, 2] > 256) & (x[:, 2] <= 512)),
        ("full", x[:, 2] > 512),
    ]:
        use = mask[idx] & (x[idx, 2] <= 512)
        old_cost = blocks(p[use], w[use])[1]

        def delta(static):
            d = partial(p[use], w[use], 512, static)
            assert (old_cost + d > 0).all()
            return float(np.sum(d) * r["slope"] / 1000)

        yield dict(
            run=n,
            group=tag,
            steps=int(mask.sum()),
            multi=int((mask & (x[:, 1] > 1)).sum()),
            resolved=int((mask & f["valid"]).sum()),
            requests=int(cnt[mask].sum()),
            pp0_s=round(service[mask].sum(), 6),
            claim_s=round(claim[mask].sum(), 6),
            extra_qk_s=round(delta(False), 6),
            unroll_qk_s=round(delta(True), 6),
        )


if __name__ == "__main__":
    writer = None
    for n in sys.argv[5:]:
        for row in rows(n, *map(Path, sys.argv[1:5])):
            if writer is None:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(row)
