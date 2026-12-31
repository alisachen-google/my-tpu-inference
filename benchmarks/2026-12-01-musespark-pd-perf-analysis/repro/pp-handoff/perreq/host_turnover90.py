"""Attribute short decoder turnovers to observed PJRT host boundaries.

Only compare clean 0/2/4/0 copy and 0/1/1/0 gather patterns on all ranks.
"Before" includes any work or waiting between observable launches. PJRT
launches alone cannot identify a function or device busy time.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from paired_turnover89 import aggregate, compare, events
from pjrt_submission29 import normalized
from target_mix import extract

SUB = [
    "commit",
    "first",
    "spread",
    "stores",
    "middle",
    "new",
    "to_gather",
    "gather",
    "rest",
    "before_d",
    "copy_lag",
    "copy_span",
    "copy_lead",
    "commit_lead",
    "commit_to_copy",
    "lead_earliest",
]
FIELDS = [name + "_" + x for name in ["fall", "rise", "pair"] for x in SUB]


def get(data, key, typ):
    a, b, c = (data[f"{key}_{typ}_{j}"] for j in range(3))
    if len(a) != len(b) or len(b) != len(c) or np.any(a > b) or np.any(b > c):
        raise ValueError(f"unpaired PJRT track {key} {typ} {len(a)} {len(b)} {len(c)}")
    return np.column_stack((a, b, c))


def locate(lane, start, end, counts):
    """Locate exact start counts in disjoint windows on a single core."""
    if np.any(start > end):
        raise ValueError("overlap in host windows")
    a = lane[:, 0]
    left = a.searchsorted(start)
    right = a.searchsorted(end)
    return left, (right - left == counts).all(1)


def partition(base, draft, finish, copy, gather, draft_start):
    """Partition the interval up to the next draft host call.

    Use the envelope of advances across ranks, clipped to the same
    phase as in phase_tail30. Negative lead is submission *before*
    target end. Order is checked within each rank, not across ranks.
    """
    edge = np.clip(draft.max(1), base, draft_start)
    # shape: [event,rank,copy,point]. Roll out two extra copies on refill.
    first = copy[:, :, 0, 0]
    second = copy[:, :, 1, 1]
    if copy.shape[2] == 2:
        middle = last = second
    elif copy.shape[2] == 4:
        middle = copy[:, :, 2, 0]
        last = copy[:, :, 3, 1]
    else:
        raise ValueError("expected two or four copies")
    starts = gather[:, :, 0]
    finishes = gather[:, :, 1]
    ranks = np.concatenate(
        [
            finish[:, :, None],
            copy[:, :, :, :2].reshape(len(base), draft.shape[1], copy.shape[2] * 2),
            gather[:, :, :2],
            draft[:, :, None],
        ],
        axis=2,
    )
    if np.any(np.diff(ranks, axis=2) < 0):
        raise ValueError("overlapping PJRT host calls")
    marks = [
        base,
        finish.max(1),
        first.min(1),
        first.max(1),
        second.max(1),
        middle.max(1),
        last.max(1),
        starts.max(1),
        finishes.max(1),
        edge,
    ]
    cuts = np.clip(np.column_stack(marks), base[:, None], edge[:, None])
    cuts = np.maximum.accumulate(cuts, axis=1)
    widths = np.diff(cuts, axis=1)
    assert np.all(widths.sum(1) == edge - base)
    last_copy = copy[:, :, -1, 2].max(1)
    cols = [
        widths,
        edge - base,
        np.maximum(0, last_copy - np.maximum(first.min(1), base)),
        last_copy - first.min(1),
        first.max(1) - base,
        finish.max(1) - base,
        first.max(1) - finish.max(1),
        first.min(1) - base,
    ]
    result = np.column_stack(cols) / 1e3
    assert result.shape[1] == len(SUB)
    return result


def profile(stub, probes, cuts, cap, lo, hi):
    x = np.load(stub + ".cycle86.npy")
    q = np.load(stub + ".queue87.npy")
    times, depth, phase = events(x, q, cuts, cap, lo, hi)
    i = x[:, 0].searchsorted(times)
    tr, d, fd, k, t, ft, u, ok = normalized(stub)
    link = np.flatnonzero(ok[:-1] & ok[1:])
    if not np.array_equal(tr[link, :, 2].max(1), np.rint(x[:, 0] * 1e6)):
        raise ValueError("unaligned cycles")
    z = link[i[:, None] + np.arange(-1, 3)]
    assert (np.diff(z, axis=1) == 1).all()
    valid = np.ones(len(i), dtype=bool)
    cores = sorted(k[:-9] for k in probes if k.endswith("_commit_0"))
    if len(cores) != 8:
        raise ValueError("expected eight cores")
    tracks = []
    for r, core in enumerate(cores):
        phase_data = {}
        for typ, counts in (
            ("commit", [1] * 4),
            ("copy", [0, 2, 4, 0]),
            ("seed", [0, 1, 1, 0]),
            ("other", [0] * 4),
        ):
            if f"{core}_{typ}_0" not in probes and typ == "other":
                continue
            seq = get(probes, core, typ)
            ix, good = locate(seq, ft[z, r], d[z + 1, r], counts)
            valid &= good
            phase_data[typ] = seq, ix
        tracks.append(phase_data)

    def trace(name, h, width):
        return np.stack(
            [
                seq[index[valid, h, None] + np.arange(width)]
                for seq, index in (a[name] for a in tracks)
            ],
            axis=1,
        )

    rows = []
    for h, n in [(1, 2), (2, 4)]:
        j = z[valid, h]
        base = tr[j, :, 3].max(1)
        draft = d[j + 1]
        commit = trace("commit", h, 1)[:, :, 0, :]
        assert np.array_equal(commit[:, :, 2], tr[j, :, 5] + 1)
        result = partition(
            base,
            draft,
            commit[:, :, 1],
            trace("copy", h, n),
            trace("seed", h, 1)[:, :, 0, :],
            tr[j + 1, :, 0].max(1),
        )
        assert np.allclose(result[:, 9], cuts[i[valid] + h - 1, 1])
        # Subtract the control on this side, including early commit calls.
        c = 0 if h == 1 else 3
        control = cuts[i[valid] + c - 1, 1]
        cv = z[valid, c]
        b = tr[cv, :, 3].max(1)
        finish = trace("commit", c, 1)[:, :, 0, 1].max(1)
        post = np.clip((finish - b) / 1000, 0, control)
        result[:, 0] -= post
        result[:, 1] -= control - post
        result[:, 9] -= control
        rows.append(result)
    pairs = rows[0] + rows[1]
    assert np.allclose(pairs[:, 9], phase[valid, 1])
    assert np.allclose(pairs[:, :9].sum(1), pairs[:, 9])
    print(stub.split("/")[-1], "kept", valid.sum(), len(i), flush=True)
    return times[valid], depth[valid], np.column_stack((*rows, pairs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cycles", type=Path)
    p.add_argument("phases", type=Path)
    p.add_argument("pp")
    p.add_argument("sp")
    p.add_argument("cap", type=int)
    p.add_argument("--clients", type=Path, default=Path("perreq"))
    a = p.parse_args()
    windows = []
    for n in (a.pp, a.sp):
        data, skip = extract(a.clients / (n + ".jsonl"))
        assert not skip
        windows.append(
            (
                min(row.start for row in data.values()),
                max(row.end for row in data.values()),
            )
        )
    start = max(t for t, _ in windows)
    end = min(t for _, t in windows)
    origin = start // 86400 * 86400
    lo, hi = start - origin, end - origin
    assert 0 <= lo < hi <= 86400
    arms = []
    for n in (a.pp, a.sp):
        stats = []
        for role in ("decode", "decode2"):
            name = n + "." + role
            with np.load(name + ".prog90.npz") as probes:
                stats.append(
                    profile(
                        str(a.cycles / name),
                        probes,
                        np.load(a.phases / (name + ".phase89.npy")),
                        a.cap,
                        lo,
                        hi,
                    )
                )
        agg = aggregate(stats)
        arms.append(agg)
        np.savez(
            n + ".host90.npz",
            t=agg[0],
            depth=agg[1],
            metrics=agg[2],
            worker=np.repeat([0, 1], [len(part[0]) for part in stats]),
        )
    print(
        json.dumps({str(m): compare(arms, lo, hi, m, keys=FIELDS) for m in (0, 1, 4)})
    )


if __name__ == "__main__":
    main()
