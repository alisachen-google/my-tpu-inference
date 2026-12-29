"""Relate TP8 draft outliers to TC0 copy programs and PJRT submission.

Inputs as for pjrt_submission29, including the cmp-*.events.gz records.
A copy marker is a neighbor in time, without any assumption about the
transfer payload or cause. No inferred TPU counters.
"""

import sys
from collections import Counter

import numpy as np

from load_programs import read_events
from pjrt_submission29 import EXAMPLE, normalize


def distance(hay, needle):
    loc = hay.searchsorted(needle)
    left = needle - hay[(loc - 1).clip(min=0)]
    right = hay[loc.clip(max=len(hay) - 1)] - needle
    return np.minimum(
        np.where(loc > 0, left, np.inf), np.where(loc < len(hay), right, np.inf)
    )


def extract(stub):
    tr = np.load(stub + ".rank29.npy", mmap_mode="r")
    ag = stub.endswith(".unified")
    starts, finish, k, valid = normalize(stub, tr)
    assert valid.all()
    t = tr[:, 0, 0]
    sec = t // 1_000_000
    sub = np.load(stub + ".submit29.npy")
    batch = np.zeros(86400, dtype=np.int64)
    nt = batch.copy()
    for s, n, ctx, obs, *_ in sub:
        if obs >= 2:
            batch[int(s)] = n
            nt[int(s)] = ctx
    a, b = tr[:, :, 0], tr[:, :, 1]
    delay = (a - finish).min(1)
    pe = np.roll(tr[:, :, 3].max(1), 1)
    prev = np.roll(tr[:, :, 2].max(1), 1)
    pidx = np.roll(tr[:, :, 5].max(1), 1)
    event = read_events("cmp-" + stub + ".events.gz")
    marker = "ops_L483_split" if ag else "dflash_draft_worker_"
    pos = np.array([q for q, z in enumerate(event) if z[1].startswith(marker)])
    times = np.array([int(q[0]) % 86400000000 for q in event], dtype=np.int64)
    ev_times = times[pos]
    rank = ev_times.searchsorted(t)
    assert np.all(np.diff(times) >= 0)
    available = (rank < len(ev_times)) & (
        ev_times[rank.clip(max=len(ev_times) - 1)] == t
    )
    print(
        stub,
        "full rows",
        len(t),
        "intersect",
        available.sum(),
        "tc0",
        len(ev_times),
        flush=True,
    )
    assert available.mean() > 0.98
    closest = {}
    for name, key in [
        ("copy", "tt_jit_index_copy"),
        ("strided", "tt_jit_to_copy_as_strided"),
        ("spec", "spec_ops_"),
    ]:
        stamps = times[[i for i, z in enumerate(event) if z[1].startswith(key)]]
        closest[name] = (
            distance(stamps, t) if len(stamps) else np.repeat(np.inf, len(t))
        )
    same = (np.diff(rank, prepend=-100) == 1) & available & np.roll(available, 1)
    if ag:
        same &= tr[:, :, 5].min(1) > 0
    good = same & (tr[:, :, 2].min(1) > 0) & (np.roll(tr[:, :, 2].min(1), 1) > 0)
    out = dict(
        t=t,
        sec=sec,
        present=available,
        bs=batch[sec],
        kv=nt[sec],
        bucket=k,
        good=good,
        rank0=b[:, 0] - a[:, 0],
        dur=(b - a).mean(1),
        spread=np.ptp(a, axis=1),
        shared=(b.min(1) - a.max(1)).clip(min=0),
        start=a.max(1),
        end=b.max(1),
        resid=b.max(1) - a.max(1),
        first=starts.min(1),
        submit=finish.max(1),
        lead=delay,
        before=a.max(1) - pe,
        after=tr[:, :, 2].max(1) - b.max(1),
        cycle=tr[:, :, 2].max(1) - prev,
        prevgap=starts.min(1) - prev,
        prior_drain=a.max(1) - pidx,
        dsubmit=finish.max(1) - pe,
        prevmain=pe - prev,
        **closest,
    )
    print(
        stub,
        len(t),
        "paired",
        good.sum(),
        "minlead",
        delay.min(),
        "median",
        np.median(delay),
        Counter(k).most_common(3),
        flush=True,
    )
    np.savez(stub + ".burst29.npz", **out)


def combine(items):
    arms = [np.load(stub + ".burst29.npz") for stub in items]
    return {k: np.concatenate([a[k] for a in arms]) for k in arms[0].files}


def summarize(stubs):
    a = combine(stubs)
    v = a["good"]
    if len(stubs) > 1:
        v &= (a["sec"] >= 49103) & (a["sec"] < 52322)

    def sub(m):
        print(
            stubs[0],
            m.sum(),
            *[
                round(float(q), 3)
                for q in [
                    100 * m.sum() / v.sum(),
                    np.median(a["dur"][m]),
                    np.median(a["shared"][m]),
                    100 * np.mean(a["copy"][m] < 20000),
                    100 * np.mean(a["lead"][m] < 0),
                ]
            ],
        )

    sub(v)
    sub(v & (a["dur"] > 2000))
    sub(v & (a["dur"] > 5000))
    sub(v & (a["shared"] > 4000))


if __name__ == "__main__":
    if sys.argv[1:] == ["--summarize"]:
        print(
            "first stub, calls, share, median duration, median overlap, percent near index copy, percent negative lead"
        )
        for tags in [EXAMPLE[:1], EXAMPLE[1:3], EXAMPLE[3:]]:
            summarize(tags)
    else:
        for name in sys.argv[1:] or EXAMPLE:
            extract(name)
