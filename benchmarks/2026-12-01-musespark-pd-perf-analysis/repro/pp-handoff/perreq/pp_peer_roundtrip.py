"""D stage host -> P recall and P -> D HBM landing on the same prompt.
Only FULL positions are counted. No assumption that a host buffer is a
valid local tensor-parallel source, nor that a prefix always moves as bytes.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from page_events98 import REAL, WIN
from pp_peer_exposure import breakdown, join
from pp_recall_overlap import one


def ranges(prompt, held, landed, cache, useful_window=WIN, page=REAL):
    """Every counter is in logical token positions. Do not count padding."""
    if (
        page <= 0
        or useful_window < 0
        or np.any(
            (held < 0)
            | (held > prompt)
            | (cache < 0)
            | (cache > prompt)
            | (landed < 0)
            | (landed > prompt)
            | (held % page != 0)
            | (landed % page != 0)
        )
    ):
        raise ValueError("Invalid span")
    plain = np.maximum(landed - held, 0)
    hit = np.maximum(0, np.minimum(cache, landed) - held)
    safe = np.maximum(
        0,
        np.minimum(np.minimum(cache, landed), (prompt - useful_window) // page * page)
        - held,
    )
    assert np.all((0 <= safe) & (safe <= hit) & (hit <= plain))
    return plain, hit, safe


def early_hits(probe, pages, rank):
    """Count the partial, additional FULL hit at each earlier snapshot.
    Clamp negative gains. Only the last column is the actual admission probe.
    """
    all_hits = probe[np.arange(len(rank)), rank, :, 0]
    landing = all_hits[:, 5:6]
    if np.any(all_hits < 0) or np.any(all_hits[:, :5] > landing + pages[:, None]):
        raise ValueError("Bad timing probe")
    return np.maximum(0, all_hits[:, :5] - landing)


def groups(n, folder, decision, compact, clock, track, edge, device):
    d = json.loads((folder / (n + ".both")).read_bytes())
    y = dict(np.load(decision / (n + ".gate.npz")))
    (path,) = folder.glob(n + ".*.probe.npz")
    result = np.load(path)
    count = result["report"]
    ca, data, x, a = one(n, compact, clock, track)
    loaded = np.zeros(len(x), dtype=int)
    measured = np.zeros(len(x))
    for rec in data:
        dest = rec[-2]
        if dest is None:
            continue
        assert not loaded[dest] and rec[2] == a[dest, 9] and rec[2] > 0
        loaded[dest], measured[dest] = rec[2], rec[3]
    ranks = np.array([int(r[0]) for r in d["routes"]])
    gains = early_hits(result["probe"], count[:, 0], ranks)
    mapping = join(y, d, x)
    valid = np.load(edge / (n + ".edge.mass.npz"))["valid"]
    ids = np.flatnonzero((mapping >= 0) & valid[mapping])
    j = mapping[ids]
    z = dict(np.load(track / (n + ".ext.npz")))
    cycles = [
        np.load(device / (n + "." + tag + ".cycle86.npy"))
        for tag in ("decode", "decode2")
    ]
    budget, ledger = breakdown(z, valid, cycles)
    prompt = x[j, 7].astype(int)
    held = a[j, 7].astype(int)
    cached = (x[j, 9] + x[j, 10]).astype(int)
    landed = loaded[j]
    assert np.all(prompt == y["p"][ids])
    assert np.all(held + x[j, 11] == np.ceil(prompt / 256) * 256)
    plain, hits, stable = ranges(prompt, held, landed, cached)
    sticky = y["policy"][ids] == 0
    moved = y["policy"][ids] == 1
    large = y["admit"][ids] >= 256
    exact = y["ok"][ids]
    recalled = landed > 0
    for label, mask in {
        "linked": np.ones(len(j), bool),
        "landed": recalled,
        "round_trip": plain > 0,
        "held_at_least_offer": recalled & (plain == 0),
        "moved_large": moved & large,
        "sticky_large": sticky & large,
        "sticky_large_exact": sticky & large & exact,
        "sticky_large_both": sticky & large & exact & recalled,
        "sticky_large_both_no_hbm": sticky & large & exact & recalled & (held == 0),
        "sticky_large_no_pull": sticky & large & exact & ~recalled,
        "sticky_small": sticky & ~large & exact,
    }.items():
        idx = ids[mask]
        k = j[mask]
        sel = idx[y["ok"][idx]]

        def sum_int(values):
            return int(values[mask].sum())

        after, during, early = budget[k].sum(axis=0)
        gain = gains[sel]
        yield dict(
            run=n,
            group=label,
            n=len(k),
            is_exact=len(sel),
            pulled=int(recalled[mask].sum()),
            boot_flag=int((a[k, 8] > 0).sum()),
            rounds=int((plain[mask] > 0).sum()),
            positive_hold=int((held[mask] > 0).sum()),
            recv=int(x[k, 11].sum()),
            want=sum_int(prompt - held),
            recalled=sum_int(landed),
            both=sum_int(plain),
            cache_overlap=sum_int(hits),
            before_window=sum_int(stable),
            measured=measured[k].sum(),
            after=after,
            during=during,
            early=early,
            exact_rx=int(count[sel, 0].sum()) * 256,
            full=int(count[sel, 4].sum()) * 256,
            swa=int(count[sel, 5].sum()) * 256,
            first=int(count[sel, 1].sum()) * 256,
            forced=int(count[sel, 3].sum()) * 256,
            at_route=int(gain[:, 0].sum()) * 256,
            at_admit=int(gain[:, 1].sum()) * 256,
            minus_1=int(gain[:, 2].sum()) * 256,
            minus_5=int(gain[:, 3].sum()) * 256,
            minus_30=int(gain[:, 4].sum()) * 256,
            calls_at_route=int((gain[:, 0] > 0).sum()),
            inverted=int(y["inverted"][sel].sum()),
            after_route=int(gain[:, 0][~y["inverted"][sel]].sum()) * 256,
        )


if __name__ == "__main__":
    writer = None
    for name in sys.argv[8:]:
        for row in groups(name, *map(Path, sys.argv[1:8])):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(
                {k: v if isinstance(v, str) else round(v, 7) for k, v in row.items()}
            )
