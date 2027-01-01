"""Time the next main-model submission in steady AgentX decoder intervals.

Use the raw PJRT text logs and rank_cycle29 inputs in a private analysis
directory. Set BASE to the root above stall. Pass --extract once to read
the complete raw logs, then re-use the local schedule arrays. Match each
rank on its completion timestamp (the trace ranges end one µs earlier).
Check split agreement *within* each rank, since other ranks can use other
IDs. A schedule timestamp is host-side. It cannot measure MXU cycles.

AGG's fused verification/draft program follows a target. PP and SP have
a separate commit and a draft preceding the next target. Define one cycle
between successive starts of the main model on both implementations.
"""

import argparse
import gzip
import os
import re
from array import array
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from rank_cycle29 import groups

EXAMPLE = [
    "real29b.unified",
    *[
        x + "." + d
        for x in ("ex29-ppf80-1", "ex29-spepf80-1")
        for d in ("decode", "decode2")
    ],
]

STAMP = rb"I\d{4} (\d\d):(\d\d):(\d\d)\.(\d{6})\s+\d+ tpu_pjrt_client.cc:\d+\] "
CORE = rb"(\dx\dx\d_TC\d)"
SPLIT = rb"(?:dflash_draft_worker_\w*|ops_L483_|unquant_\w*|ops_L1933_)split(\d+)_fwd"
MARK = re.compile(
    STAMP
    + rb"(?:(Start|Finish) scheduling program "
    + SPLIT
    + rb" on device "
    + CORE
    + rb"|\("
    + CORE
    + rb"\)ExecutablesComplete\("
    + SPLIT
    + rb"\))"
)


def parse(stub, *, fused=False, capture_log=False):
    unified = stub.endswith(".unified")
    path = (
        Path("peer-cmp-real-server-raw.log.gz")
        if unified
        else Path(os.environ["BASE"], "stall", stub + ".gz")
    )
    draft, main = (
        (b"ops_L483_split", b"ops_L1933_split")
        if unified or fused
        else (b"dflash_draft_worker_", b"unquant_")
    )
    tracks = {
        prefix: defaultdict(lambda: [array("q") for _ in range(3)])
        for prefix in ("pjrt29", "tgt29")
    }
    with ExitStack() as stack, gzip.open(path) as f:
        log = (
            stack.enter_context(gzip.open(stub + ".live.gz", "wb", compresslevel=1))
            if capture_log
            else None
        )
        for line in f:
            if log is not None and (
                (b"Decode batch," in line and b" TP0 " in line)
                or b"Scheduler main thread pinned" in line
                or b"lean wrapper:" in line
                or b"direct call of a one-partition" in line
                or b"TPU async result-copy" in line
                or b"Dynamo installs" in line
            ):
                log.write(line)
            if draft not in line and main not in line:
                continue
            for match in MARK.finditer(line):
                key = match[7] or match[8]
                t = (
                    (int(match[1]) * 60 + int(match[2])) * 60 + int(match[3])
                ) * 1000000 + int(match[4])
                ev = {b"Start": 0, b"Finish": 1, None: 2}[match[5]]
                label = int(match[6] or match[9])
                assert label < 10000
                kind = "pjrt29" if draft in match[0] else "tgt29"
                tracks[kind][key][ev].append(t * 10000 + label)
    for kind, lanes in tracks.items():
        assert len(lanes) == 8, len(lanes)
        out = {
            k.decode() + "_" + str(i): np.asarray(v)
            for k, row in lanes.items()
            for i, v in enumerate(row)
        }
        np.savez(stub + "." + kind + ".npz", **out)


def align_launches(starts, finishes, completions):
    """Align a single missing start only if every finish closes one epoch.

    Program IDs repeat. A finish and the preceding finish bound exactly
    one possible launch interval on a serial host track. Require a complete,
    strictly ordered sequence of finishes and completions with identical
    split IDs. The absent launch gets a sentinel, never a derived timestamp.
    """
    assert 0 < len(starts) + 1 == len(finishes) == len(completions)
    assert len(starts) > 0
    a, b, c = (z // 10000 for z in (starts, finishes, completions))
    assert all(np.all(np.diff(z) > 0) for z in (a, b, c))
    assert np.all(b <= c)
    assert np.array_equal(finishes % 10000, completions % 10000)
    pos = np.searchsorted(b, a, side="left")
    assert pos[-1] < len(b) and np.all(np.diff(pos) > 0)
    assert np.all((pos == 0) | (a > b[np.maximum(pos - 1, 0)]))
    assert np.array_equal(starts % 10000, finishes[pos] % 10000)
    out = np.full_like(finishes, -1)
    out[pos] = starts
    return out


def order_pjrt(values, center_us):
    """Order the encoded PJRT events relative to the measured device interval.

    The host markers use time of day in microseconds with a split ID in
    the low four decimal digits. A launch late on the previous day can
    finish after midnight. Sorting each marker type by raw time would
    then pair starts to the wrong finishes. Use the nearest day to a
    single, short measurement for all three series. Never infer a missing
    timestamp or shift the split ID.
    """
    span = 86_400_000_000 * 10_000
    center = int(center_us) * 10_000
    if not 0 <= center < span:
        raise ValueError("Expected a within-day device measurement")
    if not np.issubdtype(values.dtype, np.signedinteger) or np.any(
        (values < 0) | (values >= span)
    ):
        raise ValueError("Invalid host event encoding")
    return np.sort((values - center + span // 2) % span - span // 2 + center)


def normalize(stub, tr, target=False, *, missing_start=None):
    header = "tgt29" if target else "pjrt29"
    data = np.load(stub + "." + header + ".npz")
    keys = sorted({k.rsplit("_", 1)[0] for k in data.files})
    assert len(keys) == 8
    out = []
    for i, k in enumerate(keys):
        device = tr[:, i, 1]
        if np.ptp(device) >= 43_200_000_000:
            raise ValueError("Need one unambiguous device interval")
        center_us = (int(np.min(device)) + int(np.max(device))) // 2
        js, jf, jc = (order_pjrt(data[k + "_" + str(j)], center_us) for j in range(3))
        p = jc // 10000
        y = tr[:, i, 3 if target else 1]
        idx = np.searchsorted(p, y + 1)
        ok = idx < len(p)
        idx = np.clip(idx, 0, len(p) - 1)
        if missing_start is not None and len(js) + 1 == len(jf) == len(jc):
            js = align_launches(js, jf, jc)
            absent = js[idx] == -1
            missing_start |= absent
            print(stub, header, k, "excluded missing launch", int(absent.sum()))
        assert len(js) == len(jf) == len(jc), (stub, k, len(js), len(jf), len(jc))
        ok &= (
            ((js[idx] == -1) | (js[idx] % 10000 == jc[idx] % 10000))
            & (jf[idx] % 10000 == jc[idx] % 10000)
            & (p[idx] == y + 1)
        )
        ok &= (js[idx] // 10000 <= jf[idx] // 10000) & (jf[idx] // 10000 <= p[idx])
        out.append((js[idx] // 10000, jf[idx] // 10000, jc[idx] % 10000, ok))
    start, finish, split, ok = np.stack(
        [np.column_stack(z) for z in out], axis=1
    ).transpose(2, 0, 1)
    valid = ok.min(1) > 0
    # Do not require ranks to compile with identical numeric IDs.
    for label in np.unique(split[valid, 0]):
        assert np.all(np.ptp(split[valid & (split[:, 0] == label)], axis=0) == 0), (
            stub,
            "label not unique",
            label,
        )
    return start, finish, split[:, 0], valid


def normalized(stub):
    tr = np.load(stub + ".rank29.npy", mmap_mode="r")
    missing = np.zeros(len(tr), dtype=bool)
    d, fd, k, ok = normalize(stub, tr, missing_start=missing)
    t, ft, u, good = normalize(stub, tr, True, missing_start=missing)
    print(
        stub,
        len(tr),
        "matched draft, target, ordered",
        ok.sum(),
        good.sum(),
        (good & ok).sum(),
        "unpaired",
        np.sum(tr[:, :, 2].min(1) == 0),
        flush=True,
    )
    idx = ok & good & ~missing
    assert ok.all() and np.all(good == (tr[:, :, 2].min(1) > 0))
    return tr, d, fd, k, t, ft, u, idx


COLS = [
    "wall",
    "main",
    "overhead",
    "draft",
    "transitions",
    "d_age",
    "t_age",
    "submit_d",
    "submit_t",
    "late_d",
    "late_t",
    "any_t_late",
    "takeoff",
    "queued_two_target",
    "queued_two_draft",
]


def timings(tr, fd, ft, i):
    """Measure phases on a caller-validated set of consecutive targets."""
    j = i + 1
    a = tr[i, :, 2].max(1)
    b = tr[i, :, 3].max(1)
    c = tr[j, :, 0].max(1)
    e = tr[j, :, 1].max(1)
    g = tr[j, :, 2].max(1)

    next_d = fd[j].max(1)
    next_t = ft[j].max(1)
    dm = (tr[j, :, 0] - fd[j]).min(1)
    tm = (tr[j, :, 2] - ft[j]).min(1)
    # Limit lead questions to the next contiguous event.
    arv = (
        np.column_stack(
            (
                g - a,
                b - a,
                (g - a) - (b - a),
                e - c,
                c - b + g - e,
                dm,
                tm,
                next_d - a,
                next_t - a,
                1000 * (next_d > b),
                1000 * (next_t > b),
                1000 * (tm < 0),
                1000 * (next_t < c),
                1000 * (next_t <= tr[i, :, 2].min(1)),
                1000 * (next_d <= tr[i, :, 0].min(1)),
            )
        )
        / 1000
    )
    assert np.min(arv[:, :5]) >= 0
    assert np.allclose(arv[:, 0], arv[:, 1] + arv[:, 2])
    assert np.allclose(arv[:, 2], arv[:, 3] + arv[:, 4])
    return arv


def compare(stub):
    tr, _, fd, _, _, ft, u, valid = normalized(stub)
    agg = stub.endswith(".unified")
    z = tr[:, 0, 2] // 1000000
    m = valid[:-1] & valid[1:] & (z[1:] == z[:-1]) & (u[1:] == u[:-1])
    if agg:
        m &= np.all(tr[1:, :, 5] > 0, axis=1)
    i = np.flatnonzero(m)
    arv = timings(tr, fd, ft, i)
    ref = np.load(stub + ".features29.npy")
    rows = []
    for sec, bs, nt, obs, count, *old in ref:
        lo, hi = np.searchsorted(z[i], [sec, sec + 1])
        assert hi - lo == count, (stub, sec, hi - lo, count)
        avg = arv[lo:hi].mean(0)
        assert abs(avg[0] - old[9]) < 1e-5
        rows.append([sec, bs, nt, obs, count, *avg])
    print("seconds", len(rows), len(ref), "sample cycle", len(i), flush=True)
    return np.array(rows)


def show(x, y, z):
    print("key", *COLS)
    for left, right, window in [(x, y, [0, 86400]), (z, y, [49103, 52322])]:
        for rows in [(1, 3), (4, 6), (6, 10), (1, 12)]:
            a, b = [groups(arr, rows, 2, 262144, window) for arr in (left, right)]
            both = sorted(a.keys() & b.keys())
            weights = [min(len(a[k]), len(b[k])) for k in both]
            print("match", rows, sum(weights))
            for g in a, b:
                if weights:
                    avg = np.average(
                        [np.mean(g[k], 0) for k in both], axis=0, weights=weights
                    )
                    print(
                        round(avg[1], 2),
                        round(avg[2] / 1e6, 3),
                        *[round(q.item(), 3) for q in avg[5:]],
                    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument(
        "--save",
        action="store_true",
        help="Export matched decoder seconds next to the private inputs",
    )
    args = parser.parse_args()
    if args.extract:
        with ProcessPoolExecutor(max_workers=5) as pool:
            list(pool.map(parse, EXAMPLE))
    records = [compare(s) for s in EXAMPLE]
    if args.save:
        for stub, data in zip(EXAMPLE, records, strict=True):
            np.save(stub + ".submit29.npy", data)
    show(records[0], np.vstack(records[1:3]), np.vstack(records[3:]))
