"""Compare eight execution tracks within each TP8 decoder.

Run from the directory containing stall/ using --seconds 3600 NAME [...]
or pass the nominal duration of a shorter pilot. Requires numpy and orjson.
Use unmodified, complete Perfetto JSON and the matching server logs.
Do not run on captures crossing UTC midnight or containing restarts.

A draft interval includes synchronization. The overlap with the previous
target and the time before the last rank starts can intersect. Counters
cover whole minutes, so associations do not establish why a rank waited.
"""

import argparse
import collections
import gzip
import itertools
from pathlib import Path

import numpy as np
import orjson

from landing_tail import COUNTERS


def sec(stamp):
    return sum(k * int(x) for x, k in zip(stamp.split(":"), (3600, 60, 1)))


def extract(name, seconds):
    path = Path("stall", name + ".trace.json.gz")
    labels = {}
    tracks = collections.defaultdict(list)
    a, b = map(sec, Path("stall", name + ".collect.txt").read_text().split()[2:5:2])
    assert 0 <= a < b < 86400 and b - a >= seconds
    b = a + seconds
    # These chrome trace exports are compact JSON. Use the full JSON parser to
    # preserve nested arguments. Keep only the measured part of the three ops.
    with gzip.open(path) as stream:
        events = orjson.loads(stream.read())
    for e in events:
        if (
            e["ph"] == "M"
            and e["name"] == "thread_name"
            and e["args"]["name"].startswith("tpu-execution:")
        ):
            labels[e["pid"], e["tid"]] = e["args"]["name"].split(":", 1)[1]
    for e in events:
        if e["ph"] != "X":
            continue
        nameop = e["name"]
        if nameop.startswith("dflash_draft_worker_"):
            op = 0
        elif nameop.startswith("unquant_"):
            op = 1
        elif nameop.startswith("block_spec_worker_"):
            op = 2
        else:
            continue
        t = e["ts"] % 86400000000
        if (a - 2) * 1e6 < t < (b + 1) * 1e6 and (e["pid"], e["tid"]) in labels:
            tracks[e["pid"], labels[e["pid"], e["tid"]]].append(
                (int(t), op, int(t + e["dur"]))
            )
    del events
    groups = collections.defaultdict(dict)
    for (pid, label), ts in tracks.items():
        if not any(k == 0 for _, k, _ in ts):
            continue
        ts.sort()
        marks = []
        for i, (s, k, e) in enumerate(ts):
            if k != 0:
                continue
            if i + 2 < len(ts) and ts[i + 1][1] == 1 and ts[i + 2][1] == 2:
                m = ts[i + 1]
                f = ts[i + 2]
                marks.append((s, e, m[0], m[2], f[0], f[2]))
            else:
                marks.append((s, e, 0, 0, 0, 0))
        groups[pid][label] = np.array(marks, dtype=np.int64)
    assert len(groups) in (1, 2, 3), [(k, len(v)) for k, v in groups.items()]
    for pos, (pid, items) in enumerate(sorted(groups.items())):
        role = "decode" + (str(pos + 1) if pos else "")
        keys = sorted(items)
        assert len(keys) == 8 and keys[0] == "0x0x0_TC0"
        base = items[keys[0]][:, 0]
        offsets = []
        rows = []
        for key in keys:
            z = items[key]
            # At log boundaries counts may differ by one. Pick a single
            # ordinal offset for the entire trace and audit elapsed skew.
            candidates = []
            for shift in range(-6, 7):
                left = max(0, -shift)
                right = min(len(z) - shift, len(base))
                score = np.median(
                    np.abs(
                        base[left:right:29] - z[left + shift : right + shift : 29, 0]
                    )
                )
                candidates.append((score, shift))
            err, offset = min(candidates)
            assert err < 3000, (pid, key, err, offset)
            offsets.append(offset)
            rows.append(len(z))
        left = max(0, -min(offsets))
        right = min(n - d for n, d in zip(rows, offsets))
        cube = np.stack(
            [items[k][left + d : right + d] for k, d in zip(keys, offsets)], axis=1
        )
        print(
            name,
            role,
            "tracks",
            keys[0],
            pid.split("server-")[-1][:3],
            "counts",
            min(rows),
            max(rows),
            "shifts",
            offsets,
            flush=True,
        )
        assert role in ("decode", "decode2", "decode3")
        mask = (cube[:, :, 0].min(1) >= a * 1e6) & (cube[:, :, 5].max(1) < b * 1e6)
        ok = mask & (cube[:, :, 5].min(1) > 0)
        skew = np.ptp(cube[ok, :, 0], axis=1) / 1e3
        print(
            "valid",
            int(ok.sum()),
            len(ok),
            "start skew ms",
            np.round(np.quantile(skew, [0.50, 0.90, 0.99, 0.999, 1]), 3),
            flush=True,
        )
        assert ok.sum() > 0.98 * mask.sum()
        yield role, a, b, cube, ok


def earlier_target_overlap(cube, sample):
    """Intersect TC0's draft with the union of all prior target intervals."""
    begin = cube[sample, 0, 0]
    end = cube[sample, 0, 1]
    prev = cube[sample - 1, :, 2:4]
    assert np.all(prev[:, :, 0] <= prev[:, :, 1])
    order = prev[:, :, 0].argsort(axis=1)
    extent = begin.copy()
    shared = np.zeros_like(begin)
    for lane in order.T:
        start, finish = prev[np.arange(len(sample)), lane].T
        shared += np.maximum(0, np.minimum(finish, end) - np.maximum(start, extent))
        extent = np.maximum(extent, finish)
    assert np.all(shared <= end - begin)
    return shared


def counters(name, role):
    with gzip.open(Path("stall", name + "." + role + ".gz")) as stream:
        for line in stream:
            if b"[raiden-landing]" in line and b" TP0 " in line[:48]:
                match = COUNTERS.search(line)
                if match:
                    yield (sec(line[12:20].decode("ascii")), *map(int, match.groups()))


def lane_stats(name, role, a, b, cube, ok):
    start = cube[ok, :, 0]
    stop = cube[ok, 0, 1]
    duration = stop - start[:, 0]
    skew = np.ptp(start, axis=1)
    slow = duration > 4000
    prev = np.flatnonzero(ok)[slow]
    prev = prev[prev > 0]
    prev = prev[(cube[prev - 1, :, 3] > 0).all(axis=1)]
    busy = earlier_target_overlap(cube, prev)
    early = np.minimum(skew, duration)
    assert np.all(duration >= 0)
    stat = np.array(
        [
            len(duration),
            slow.sum(),
            duration[slow].sum(),
            early[slow].sum(),
            len(prev),
            busy.sum(),
            np.maximum(duration - 4000, 0).sum(),
        ]
    )
    windows = list(counters(name, role))
    rows = []
    for left, right in itertools.pairwise(windows):
        i = left[0]
        j, rooms, calls, pages, _, _, restores, *_ = right
        if not a <= i < j <= b or not 55 <= j - i <= 65:
            continue
        index = (start[:, 0] >= (i + 1) * 1e6) & (start[:, 0] < j * 1e6)
        if index.sum() < 100:
            continue
        rows.append(
            [
                pages,
                calls,
                rooms,
                restores,
                index.sum(),
                slow[index].sum(),
                skew[index].mean() / 1000,
            ]
        )
    return stat, rows


def summarize(label, stats, windows):
    n, k, total, early, previous, shared, tail = np.sum(stats, axis=0)
    print(
        label,
        "steps slow % seconds capped_start_spread prev_count prev_target_overlap excess_over_4ms",
        n,
        k,
        round(k * 100 / n, 3),
        round(total / 1e6, 3),
        round(early / 1e6, 3),
        previous,
        round(shared / 1e6, 3),
        round(tail / 1e6, 3),
    )
    if len(windows) < 4:
        return
    w = np.array(sorted(windows, key=lambda t: t[0]))
    half = len(w) // 2
    for group, x in [("low", w[:half]), ("high", w[-half:])]:
        print(
            label,
            group,
            len(x),
            "windows mean_pages calls rooms restores steps slow% mean_skew_ms",
            *np.round(x[:, :4].mean(axis=0), 3),
            int(x[:, 4].sum()),
            round(100 * x[:, 5].sum() / x[:, 4].sum(), 3),
            round(x[:, 6].mean(), 3),
        )
    print(label, "sum pages calls rooms restores", *w[:, :4].sum(axis=0).astype(int))
    if np.all(np.ptp(w[:, [0, 1, 2, 6]], axis=0) > 0):
        print(
            label,
            "corr pages vs skew calls rooms",
            *np.round(np.corrcoef(w[:, [0, 6, 1, 2]].T)[0, 1:], 3),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument(
        "--save", type=Path, help="Existing directory for per-worker rank intervals"
    )
    args = parser.parse_args()
    for name in args.names:
        stats = []
        windows = []
        for role, a, b, cube, valid in extract(name, args.seconds):
            if args.save:
                with (args.save / f"{name}.{role}.rank29.npy").open("xb") as out:
                    np.save(out, cube)
            counts, rows = lane_stats(name, role, a, b, cube, valid)
            summarize(name + " " + role, [counts], rows)
            stats.append(counts)
            windows.extend(rows)
        summarize(name + " total", stats, windows)
