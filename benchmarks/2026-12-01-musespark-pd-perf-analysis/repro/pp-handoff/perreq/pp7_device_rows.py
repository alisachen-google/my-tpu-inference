"""Cross-check the last-stage timeline against actual D program rows.
Only short, adjacent cycles are used as evidence of spare D capacity.
Width increases lack a request identity. Vary the right boundary to
check for possible response buffering. All durations are descriptive.
"""

from pathlib import Path
import sys
import csv
import numpy as np
from pp7_draft_tail import read
from pp_prefill_demand import cover
from pp_result_wait import weights


def rows(n, mod, base, steps, device, age=0.5, trim=60):
    z = dict(np.load(base / (n + ".ext.npz")))
    x, a = z["x"], z["ages"]
    g = [z["q0"], z["q1"]]
    (cap,) = {int(v[:, 1].max()) for v in g}
    b, d, day = read(mod / (n + ".module"), z, np.load(steps / (n + ".rows.npz"))["x"])
    first, final = a[:, 2], a[:, 5]
    cp, ft = x[:, 4], x[:, 5]
    last = a[:, 1].astype(int)
    known = (a[:, 0] >= 0) & (x[:, 3] <= first) & (first <= final) & (final <= ft)
    end = np.maximum(cp, final)
    draft = np.minimum(end, np.maximum(final, d[last, 2] + day))
    next_fwd = np.r_[b[1:, 0] + day, np.inf][last]
    hand = np.minimum(end, np.maximum(draft, next_fwd))
    lo, hi = x[:, 1].min() + trim, ft.max() - trim
    for rank, label in enumerate(("decode", "decode2")):
        c = np.load(device / (n + "." + label + ".cycle86.npy"))
        st = c[:, 0] + day
        assert (
            st[0] < lo < hi < st[-1]
            and np.max(abs(np.diff(st) - c[:-1, 1] / 1000)) < 1e-6
        )
        assert np.array_equal(c[:-1, 3], c[1:, 2])
        assert c[:, 2].max() == cap and c[:, 2].min() >= 1
        enters = st[1:][(c[:-1, 3] > c[:-1, 2]) & (c[:-1, 1] < 50)]
        edge = np.r_[enters, np.inf][np.searchsorted(enters, final)]
        limit = np.minimum(ft, edge)
        m = known & (x[:, 0] == rank)
        guards = (0.025, 0.1, 0.25)
        split = (
            final,
            draft,
            hand,
            end,
            ft,
            *(np.maximum(hand, np.minimum(ft - q, end)) for q in guards),
            *(np.maximum(hand, np.minimum(end - q, end)) for q in guards),
            limit,
            np.minimum(end, limit),
            np.maximum(final, np.minimum(end, ft - 0.1)),
        )
        v = np.unique(
            np.concatenate(
                (
                    [lo, hi],
                    st,
                    *(t[m] for t in split),
                    *(t[:, 0] + off for t in g for off in (-age, 0.0, age)),
                )
            )
        )
        v = v[(v >= lo) & (v <= hi)]
        dt = np.diff(v)
        t = v[:-1] + dt * 0.5
        valid, under, both, pair = weights(g, t, age, cap)
        idx = np.searchsorted(st, t, side="right") - 1
        dur = c[idx, 1]
        free = cap - np.maximum(c[idx, 2], c[idx, 3])

        def count(x1, x2, pick=m):
            return cover(x1[pick], x2[pick], t)

        bulk = count(final, ft)
        mid = count(hand, end)
        parts = dict(
            forward_to_draft=count(final, draft),
            until_next=count(draft, hand),
            after_check=count(end, ft),
            tail=mid,
            tail_next_early=count(hand, end, m & (next_fwd < final)),
            tail_one=count(hand, end, m & (a[:, 0] == a[:, 1])),
            tail_small=count(hand, end, m & (x[:, 11] <= 4096)),
            tail_large=count(hand, end, m & (x[:, 11] >= 65536)),
            tail_near=count(hand, end, m & (ft - cp < 0.025)),
            tail_late=count(hand, end, m & (ft - cp >= 0.25)),
            tail_prior_active=count(
                hand,
                end,
                m & (a[:, 0] == a[:, 1]) & (next_fwd < final) & (x[:, 11] <= 4096),
            ),
        )
        for q, e1, e2 in zip(guards, split[5:8], split[8:]):
            parts[f"tail_ft{round(q * 1000)}"] = count(hand, e1)
            parts[f"tail_cp{round(q * 1000)}"] = count(hand, e2)

        def mass(y):
            return round(float(dt @ y), 6)

        def split_at(key, cut, pick):
            parts[key + "_all"] = count(final, cut, pick)
            parts[key + "_pre"] = count(final, np.minimum(end, cut), pick)
            parts[key + "_last"] = count(
                np.minimum(cut, hand), np.minimum(end, cut), pick
            )

        split_at("next", limit, m)
        split_at("hybrid", np.where(ft - cp < 0.025, limit, ft), m)
        split_at("clip", np.maximum(final, np.minimum(end, ft - 0.1)), m)
        for threshold in (0.025, 0.10, 0.25):
            split_at(
                "skip" + str(round(threshold * 1000)), ft, m & (ft - cp >= threshold)
            )
        for mode, host in (
            ("carry", valid * under[rank]),
            ("bracket", both * pair[rank]),
            ("device", np.full(len(t), cap)),
        ):
            for ms in (0, 25, 50, 100):
                if ms == 0 and mode == "device":
                    continue
                room = np.minimum(host, free) * (dur <= ms) if ms else host

                def assign(v):
                    return mass(np.minimum(room, v))

                val = assign(bulk)
                res = dict(
                    run=n,
                    mode=mode,
                    rank=rank,
                    ms=ms,
                    cap=cap,
                    space=mass(room),
                    post_forward=val,
                    tail_min=round(val - assign(bulk - mid), 6),
                )
                for k, value in parts.items():
                    res[k + "_max"] = assign(value)
                yield res


if __name__ == "__main__":
    roots = list(map(Path, sys.argv[1:5]))
    w = None
    for n in sys.argv[5:]:
        for row in rows(n, *roots):
            if w is None:
                w = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                w.writeheader()
            w.writerow(row)
