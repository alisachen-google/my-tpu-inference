"""Reconstruct client stream occupancy for the four West8 1P2D CC66 runs.

Run under the private profile root, with pp_busy_ranks.py --timeline outputs
in timeline/. A stall/<run>.manifest.json is the list of CDK output objects
in the same update order used by the collector. The diagnostic suffixes
decode.gz and decode2.gz use that order. Always resolve actual D ordinals
from pod indices. Other inputs are stall/<run>.router.log and
perreq/<run>.jsonl. Keep the per-request intermediates private.

The aggregate unit is one missing client stream for one second, independent
of token speed. No log sample is propagated into a later second.
"""

import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import orjson


def parse(n):
    base = Path("stall")
    manifest = json.loads((base / (n + ".manifest.json")).read_text())
    names = [f["name"] for f in manifest if f["name"].endswith("/diag-decode.txt.gz")]
    assert len(names) == 2
    out = {}
    for i, name in enumerate(names):
        pos = tuple(map(int, re.search(r"-sglang-server-(\d+)-(\d+)-", name).groups()))
        role = {(0, 1): "D0", (0, 2): "D1", (1, 0): "D1"}[pos]
        assert role not in out
        f = base / (n + ".decode" + ("2" if i else "") + ".gz")
        matching = [o for o in manifest if o["name"] == name]
        assert len(matching) == 1 and int(matching[0]["size"]) == f.stat().st_size
        rows = []
        ctr = 0
        with gzip.open(f, "rb") as src:
            for raw in src:
                if b"Decode batch" not in raw or b"TP0 " not in raw[:50]:
                    continue
                ctr += 1
                fields = dict(re.findall(rb"#([a-z0-9_-]+)-req: (\d+)", raw))
                if not all(
                    x in fields
                    for x in [
                        b"running",
                        b"prealloc",
                        b"transfer",
                        b"queue",
                        b"retracted",
                    ]
                ):
                    continue
                epoch = int(
                    datetime.fromisoformat(raw[1:20].decode())
                    .replace(tzinfo=UTC)
                    .timestamp()
                )
                rows.append(
                    [epoch]
                    + [
                        int(fields[x])
                        for x in [
                            b"running",
                            b"prealloc",
                            b"transfer",
                            b"queue",
                            b"retracted",
                        ]
                    ]
                )
        print(n, role, pos, ctr, len(rows), flush=True)
        assert len(rows) == ctr and ctr > 1000
        out[role] = np.asarray(rows, dtype=np.int64)
    np.savez_compressed("timeline/" + n + ".dec.npz", **out)


def server(url):
    pos = re.search(r"-sglang-server-(\d+)-(\d+)\.", url)
    return {(0, 1): 0, (0, 2): 1, (1, 0): 1}[(int(pos[1]), int(pos[2]))]


def lines(path):
    with path.open("rb") as f:
        yield from f


def match(n):
    dec = defaultdict(list)
    for raw in lines(Path("stall", n + ".router.log")):
        line = raw.decode()
        if "routing decision {" not in line:
            continue
        r = json.loads(line.split("routing decision ")[1])
        if r["pool"] != "decode":
            continue
        t = (
            datetime.strptime(line.split("[")[2].split("]")[0], "%Y-%m-%d %H:%M:%S,%f")
            .replace(tzinfo=UTC)
            .timestamp()
        )
        dec[r["key"]].append((t, server(r["decision"]), r["policy"], r["room"]))
    events = []
    miss = []
    seen = set()
    total = 0
    union = []
    for line in lines(Path("perreq", n + ".jsonl")):
        row = orjson.loads(line)
        m = row["metadata"]
        v = row["metrics"]
        if m["benchmark_phase"] != "profiling" or m["was_cancelled"]:
            continue
        start = m["request_start_ns"] / 1e9
        first = start + v["time_to_first_token"]["value"] / 1000
        end = first + v["decode_duration"]["value"] / 1000
        total += 1
        union.append((first, end))
        opts = [
            r
            for r in dec[m["x_correlation_id"]]
            if start - 0.005 <= r[0] <= first + 0.005
        ]
        if len(opts) != 1 or opts[0][3] in seen:
            miss.append((len(opts), first, end))
            continue
        t, d, pol, room = opts[0]
        assert start <= first <= end and t <= first
        seen.add(room)
        events.append(
            (start, t, first, end, d, pol, v["input_sequence_length"]["value"])
        )
    assert len(seen) + len(miss) == total
    assert (
        total
        == json.loads(Path("stall", n + ".summary.json").read_text())[
            "num_requests_successful"
        ]
    )
    print(n, "profiled", total, "unmatched", Counter(r[0] for r in miss), flush=True)
    np.savez_compressed(
        "timeline/" + n + ".client.npz",
        events=np.rec.fromrecords(
            events, names="start,dispatch,first,end,decoder,policy,isl"
        ),
        spans=np.array(union),
        unmatched=np.asarray(miss, dtype=float),
    )


folder = Path("timeline")
names = ["f29-pp66-4", "f29-pp66-3", "f29-pp66-8", "f29-spep66-8"]


def active(a, b, t):
    return np.searchsorted(np.sort(a), t, side="right") - np.searchsorted(
        np.sort(b), t, side="right"
    )


def decode(n, d, lo, hi):
    v = np.load(folder / (n + ".dec.npz"))[d]
    v = v[(v[:, 0] >= lo) & (v[:, 0] < hi)]
    assert np.max(v[:, 1]) == 4 and np.max(v[:, 5]) == 0
    t = v[:, 0] - lo
    num = np.bincount(t, minlength=hi - lo)
    z = np.stack(
        [np.bincount(t, weights=v[:, i], minlength=hi - lo) for i in range(1, 5)]
    )
    return np.divide(z, num, out=np.full_like(z, np.nan), where=num > 0)


def compute(n, mode, allx, shift=0):
    left = max(allx[x]["utc"][0] for x in names[2:])
    right = min(allx[x]["utc"][-1] for x in names[2:]) + 1
    sv = allx[n]
    lo = sv["utc"][0]
    hi = sv["utc"][-1] + 1
    if mode != "all":
        lo = left
        hi = right
        if mode == "middle":
            lo += 300
            hi -= 300
    mask = (sv["utc"] >= lo) & (sv["utc"] < hi)
    secs = hi - lo
    c = np.load(folder / (n + ".client.npz"))
    a = c["events"].view(np.recarray)
    unmatched = c["unmatched"]
    assert len(unmatched) == 0 or (unmatched[:, 1] == unmatched[:, 2]).all()
    t = np.unique(
        np.r_[
            np.arange(lo, hi + 1),
            a.first.clip(lo, hi),
            a.end.clip(lo, hi),
            a.dispatch.clip(lo, hi),
        ]
    )
    dt = np.diff(t)
    t = t[:-1]
    idx = t.astype(np.int64) - lo
    cnt = np.stack(
        [active(a.first[a.decoder == d], a.end[a.decoder == d], t) for d in [0, 1]]
    )
    assert np.all(cnt >= 0) and np.array_equal(
        cnt.sum(axis=0), active(c["spans"][:, 0], c["spans"][:, 1], t)
    )
    # Demand has reached the router but the first token may still be pending
    # at any point on the P/D path. This is not a network transfer timer.
    pending = np.stack(
        [active(a.dispatch[a.decoder == d], a.first[a.decoder == d], t) for d in [0, 1]]
    )
    assert np.all(pending >= 0)
    lack = np.maximum(0, 4 - cnt)
    extra = np.maximum(0, cnt - 4)
    common = 2 * lack.min(axis=0)
    asym = lack.max(axis=0) - lack.min(axis=0)
    howmany = lambda x: np.sum(dt * x)
    loss = howmany(lack.sum(axis=0))
    assert abs(loss - howmany(common + asym)) < 0.001
    full = howmany(lack[0] * (cnt[1] >= 4) + lack[1] * (cnt[0] >= 4))
    tot = {
        "name": n,
        "window": mode,
        "seconds": int(secs),
        "streams_per_D": howmany(cnt.sum(axis=0)) / secs / 2,
        "both_short_s": howmany((cnt < 4).all(axis=0)),
        "all_full_s": howmany((cnt >= 4).all(axis=0)),
        "short_s": loss,
        "excess_s": howmany(extra.sum(axis=0)),
        "parallel_short_s": howmany(common),
        "asym_s": howmany(asym),
        "peer_full_short_s": full,
    }
    data = np.stack([decode(n, "D" + str(i), lo + shift, hi + shift) for i in [0, 1]])[
        :, :, idx
    ]
    pb = sv["P0_busy"][mask][idx]
    db = np.stack([sv["D0_busy"][mask][idx], sv["D1_busy"][mask][idx]])
    pq = sv["queue"][mask][idx]
    peer_full = cnt[::-1] >= 4
    waiting = data[:, 3, :]
    transfer = data[:, 2, :]
    pre = data[:, 1, :]
    total = lambda m: float((lack * m * dt).sum())
    tot["delay_s"] = shift
    tot["paired_with_demand_s"] = howmany(common * (pending >= lack).all(axis=0))
    tot["paired_D0_D1_submitted_s"] = howmany(common * (pending >= 1).all(axis=0))
    tot["paired_both_queues_empty_xfer_s"] = howmany(
        common * ((waiting == 0) & (transfer > 0)).all(axis=0)
    )
    tot["paired_any_unknown_s"] = howmany(common * (~np.isfinite(waiting)).any(axis=0))
    tot["paired_P_ge90_s"] = howmany(common * (pb >= 0.9))
    tot["paired_P_lt50_s"] = howmany(common * (pb < 0.5))
    tot["paired_P_queue5_s"] = howmany(common * (pq >= 5))
    tot["D0_streams"] = howmany(cnt[0]) / secs
    tot["D1_streams"] = howmany(cnt[1]) / secs
    tot["D0_busy"] = howmany(db[0]) / secs
    tot["D1_busy"] = howmany(db[1]) / secs
    tot["P_busy"] = howmany(pb) / secs
    tot["unmatched_zero_duration"] = len(unmatched)
    measures = {
        "peer_at_cap_wait": peer_full & (waiting[::-1] > 0),
        "peer_at_cap_obs": peer_full & np.isfinite(waiting[::-1]),
        "peer_at_cap_wait_selfempty": peer_full & (waiting[::-1] > 0) & (waiting == 0),
        "self_no_wait": waiting == 0,
        "self_no_wait_transfer": (waiting == 0) & (transfer > 0),
        "self_no_wait_transfer_pre": (waiting == 0) & (transfer > 0) & (pre > 0),
        "self_wait": waiting > 0,
        "self_unknown": ~np.isfinite(waiting),
        "p_queue_ge5": pq >= 5,
        "p_queue_unknown": pq < 0,
        "p_busy_ge90": pb >= 0.9,
        "D_idle": 1 - db,
    }
    for label, indicator in measures.items():
        tot[label + "_s"] = total(indicator)
    assert (
        abs(loss - tot["self_wait_s"] - tot["self_no_wait_s"] - tot["self_unknown_s"])
        < 0.001
    )
    return {
        k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
        for k, v in tot.items()
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with integrity checks enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    allx = {n: np.load(folder / (n + ".seconds.npz")) for n in names}
    rows = []
    for n in names:
        parse(n)
        match(n)
        for mode in ("all", "overlap", "middle") if n in names[2:] else ("all",):
            for shift in (0, -1, 1) if mode == "overlap" else (0,):
                rows.append(compute(n, mode, allx, shift))
    with args.out.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
