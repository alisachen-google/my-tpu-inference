"""Inspect recurrence on each D before a long first token.

The other decoder is a same-clock comparison. A turn's new-token volume is
a coarse client measurement, not a byte count on the P-to-D link.
"""

import sys
from collections import defaultdict

import numpy as np

from compare_decodes import queues
from load_programs import load_samples, read_events

NAMES = [
    "ex29-ppf80-1",
    "ex29-spepf80-1",
    "ex29-ppk80-1",
    "ex29-ppo80-1",
    "ex29-ppc80-1",
]
BOUNDS = [
    (49103, 52322),
    (49103, 52322),
    (29208, 30099),
    (30290, 31120),
    (30290, 31120),
]
PARAMS = ["tail", "cost", "core", "draft", "target", "cycle", "gap", "bs", "tok", "q"]


def base(name, wid, lo, hi):
    role = "decode" + ("2" if wid else "")
    stub = name + "." + role
    tr = np.load(stub + ".rank29.npy", mmap_mode="r")
    j = np.arange(1, len(tr))
    j = j[(tr[j, :, 2].min(1) > 0) & (tr[j - 1, :, 2].min(1) > 0)]
    t = tr[j, 0, 0]
    j = j[(t >= lo * 1e6) & (t < hi * 1e6)]
    t = tr[j, 0, 0]
    assert (np.diff(t) > 0).all()
    sec = t // 1000000
    q = queues(stub + ".live29.gz")
    raw = load_samples(stub + ".live29.gz")
    attr = np.full((86400, 4), -1, dtype=np.int64)
    for s, z in raw.items():
        if s not in q or len(z) != len(q[s]):
            continue
        z = np.array(z)
        attr[s] = np.rint(
            [
                np.median(z[:, 0]),
                np.median(z[:, 1]),
                np.mean(np.array(q[s])[:, 2]),
                len(z),
            ]
        )
    bs, tok, depth, obs = attr[sec].T
    e = read_events("cmp-" + stub + ".events.gz")
    markers = np.array(
        [
            (int(time) % 86400000000, int(label.split("split")[1].split("_")[0]))
            for time, label, dur in e
            if label.startswith("dflash_draft_worker_")
        ]
    )
    del e
    ix = markers[:, 0].searchsorted(t)
    assert np.array_equal(markers[ix, 0], t)
    split = markers[ix, 1]
    start = tr[j, :, 0]
    finish = tr[j, :, 1]
    draft = (finish - start).mean(1)
    core = (finish.min(1) - start.max(1)).clip(min=0)
    prior = tr[j - 1, :, 2].max(1)
    prev_end = tr[j - 1, :, 3].max(1)
    target = prev_end - prior
    cycle = tr[j, :, 2].max(1) - prior
    gap = cycle - target - (finish.max(1) - start.max(1))
    assert min(gap) >= 0
    mat = np.stack(
        [
            100 * (core > 4000),
            (core - 1500).clip(min=0),
            core,
            draft,
            target,
            cycle,
            gap,
            bs,
            tok / 1e3,
            depth,
        ],
        axis=1,
    )
    return t, split, bs, tok, depth, obs, mat


def stats(name, lo, hi, *, suffix=False, recall=None):
    tab = np.load(name + ".brooms29.npy")
    keep = (
        (tab[:, 2] >= 1e6 * (lo + 3))
        & (tab[:, 2] < 1e6 * (hi - 2))
        & ((tab[:, 5] < 8192) & (tab[:, 14] >= 256) if suffix else tab[:, 5] >= 65536)
    )
    if recall is not None:
        keep &= tab[:, 11] == recall
    tab = tab[keep]
    print("suffix" if suffix else "fresh", "recall", recall)
    print(name, "events", len(tab), "by decoder", np.bincount(tab[:, 0]), flush=True)
    datasets = [base(name, w, lo, hi) for w in [0, 1]]
    for before, after in [(-1000, -500), (-1500, -1000), (-500, 0), (500, 1000)]:
        groups = []
        for w, (t, split, bs, tok, q, obs, m) in enumerate(datasets):

            def cover(role, t=t, before=before, after=after):
                centers = tab[tab[:, 0] == role, 2]
                a = np.sort(centers + 1000 * before)
                b = np.sort(centers + 1000 * after)
                return np.searchsorted(a, t, "right") > np.searchsorted(b, t, "right")

            exposed, other = cover(w), cover(1 - w)
            mask = exposed ^ other
            groups.append(
                (
                    np.full(mask.sum(), w),
                    exposed[mask],
                    split[mask],
                    bs[mask],
                    tok[mask],
                    q[mask],
                    obs[mask],
                    m[mask],
                    t[mask],
                )
            )
        w, x, split, bs, tok, q, obs, m, t = [np.concatenate(z) for z in zip(*groups)]
        print(
            before,
            "unique",
            sum(x),
            sum(~x),
            "own vs other",
            " ".join(
                f"{k}={a:.2f}/{b:.2f}"
                for k, a, b in zip(PARAMS[:7], m[x].mean(0), m[~x].mean(0))
            ),
            flush=True,
        )
        if before != -1000:
            continue
        for cols in [
            [w, split],
            [w, split, tok // 262144],
            [w, split, tok // 262144, q // 4],
            [w, split, tok // 262144, q // 4, bs],
        ]:
            cells = defaultdict(lambda: [[], []])
            for i, row in enumerate(zip(*cols)):
                if len(cols) > 2 and (obs[i] < 1 or q[i] < 0):
                    continue
                cells[row][int(x[i])].append(i)
            agg = np.zeros((2, m.shape[1]))
            weight = 0
            for a, b in cells.values():
                n = min(len(a), len(b))
                if n:
                    agg[0] += n * m[b].mean(0)
                    agg[1] += n * m[a].mean(0)
                    weight += n
            if weight:
                print(
                    "keyed",
                    len(cols),
                    weight,
                    " ".join(
                        f"{k}={a:.2f}/{b:.2f}"
                        for k, a, b in zip(PARAMS, *(agg / weight))
                    ),
                    flush=True,
                )
        for d in [0, 1]:
            print(
                "D",
                d,
                "tail by route",
                [
                    (int(i.sum()), round(float(m[i, 0].mean()), 3))
                    for i in ((w == d) & x, (w == d) & ~x)
                ],
            )


if __name__ == "__main__":
    for n, span in zip(NAMES, BOUNDS):
        if len(sys.argv) == 1 or n in sys.argv:
            stats(n, *span)
            if "spep" not in n:
                stats(n, *span, suffix=True)
                if n == NAMES[0]:
                    for recall in [0, 1]:
                        stats(n, *span, suffix=True, recall=recall)
