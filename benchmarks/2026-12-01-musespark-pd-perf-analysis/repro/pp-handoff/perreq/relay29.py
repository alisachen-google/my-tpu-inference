"""Bound overlap of FULL pages at the D stage store and at the native receiver.
No full or partial prompt, content, key or request hash is saved."""

from pathlib import Path

import numpy as np

from aligned29 import BOUNDS, NAMES
from target_mix import extract
from turn_eviction import events, routes
from vacancy29 import ledger, recover


# Columns: rank group, prompt, fresh, output, TTFT, rate, offered pages,
# D resident pages, estimated incoming, potential overlap, remainder, bootstrap
# recall flag, overlap also covered by P hit, P recalled pages, recall time,
# offer/landed/admit to first, relative start/first, pull decision flag.
def records(name):
    profile = Path(name + ".r28")
    root = Path("ex29-final-events") / name
    rooms, _, _ = events(root)
    turns, _ = extract(profile)
    mapping = routes(profile, root / "router.log")
    if name != "ex29-ppo80-1":
        mapping.update(recover(profile, root, turns, mapping, rooms))
    table = ledger(turns, mapping, rooms)
    by = {}
    for r in np.load(name + ".brooms29.npy"):
        key = tuple(r[[1, 4, 6]])
        by[key] = r if key not in by else None
    lo, hi = BOUNDS[NAMES.index(name)]
    out = []
    for q in turns.values():
        r = by.get((round(q.start % 86400 * 1e6), q.prompt, q.output))
        if r is None or not (1e6 * (lo + 3) <= r[2] < 1e6 * (hi - 2)):
            continue
        _, z = table[q.start]
        if not z:
            continue
        o, b = z["store_offer"], z["bootstrap"]
        assert (int(o["offered_pages"]), int(b["recalled"])) == tuple(r[10:12])
        # This is an upper bound. D must continue to take its complete fresh SWA tail.
        device = r[13] // 256
        tmax = max(0, q.prompt - 2047) // 256
        local = max(0, min(tmax, r[10]) - device)
        fresh = r[14] - local
        hit = q.prompt - q.new

        def val(ev, k, d=0, z=z):
            return float((z.get(ev) or {}).get(k, d))

        def until_finish(ev, q=q, z=z, val=val):
            return q.start + q.ttft - val(ev, "time") if z.get(ev) else -1

        pulled = val("recall_done", "pages")
        assert local >= 0 and fresh >= 0
        xfer = max(0, min(tmax, r[10], hit // 256) - device)
        out.append(
            [
                r[0],
                q.prompt,
                q.new,
                q.output,
                q.ttft,
                q.rate,
                r[10],
                device,
                r[14],
                local,
                fresh,
                r[11],
                xfer,
                pulled,
                val("recall_landed", "took"),
                until_finish("store_offer"),
                until_finish("recall_landed"),
                until_finish("admit"),
                r[1] * 1e-6,
                r[2] * 1e-6,
                int(
                    z.get("recall_decision", {}).get("decision") == "pull"
                    if z.get("recall_decision")
                    else 0
                ),
            ]
        )
    return np.array(out)


def summary(x):
    big = (x[:, 8] >= 256) & (x[:, 2] < 8192)
    for label, mask in [
        ("all", x[:, 0] >= 0),
        ("possible", x[:, 9] > 0),
        ("256+", x[:, 9] >= 256),
        ("512+", x[:, 9] >= 512),
        ("large, small fresh", big),
        ("bootstrap recall", big & (x[:, 11] > 0)),
        ("no bootstrap recall flag", big & (x[:, 11] == 0)),
        ("confirmed", big & (x[:, 11] > 0) & (x[:, 13] == x[:, 6]) & (x[:, 14] > 0)),
        (
            "matches",
            big
            & (x[:, 11] > 0)
            & (x[:, 13] == x[:, 6])
            & (x[:, 14] > 0)
            & (x[:, 7] == 0)
            & (x[:, 12] == x[:, 9]),
        ),
        ("no bootstrap recall", big & (x[:, 11] == 0) & (x[:, 9] >= 256)),
    ]:
        t = x[mask]
        print(
            label,
            len(t),
            *np.sum(t[:, [6, 7, 8, 9, 10, 11, 12, 13]], axis=0).astype(int),
        )
        if label in ("matches", "no bootstrap recall", "256+") and len(t):
            print(
                "quantiles of recall, D offer to first, recall landed to first, P logged admit to first, TTFT, transfer",
                np.quantile(t[:, [14, 15, 16, 17, 4, 9]], [0.10, 0.50, 0.90], axis=0)
                .round(3)
                .tolist(),
            )
            print(
                "local >= 256, output, possible 32-page batches",
                int((t[:, 9] >= 256).sum()),
                int(t[:, 3].sum()),
                int(np.sum(np.ceil(t[:, 8] / 32) - np.ceil(t[:, 10] / 32))),
            )


if __name__ == "__main__":
    for n in [NAMES[0], *NAMES[2:]]:
        dat = records(n)
        np.save(n + ".relay29.npy", dat)
        print(n, len(dat), flush=True)
        summary(dat)
