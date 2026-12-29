"""Join the measured unified run's TP0 prefill launches to all eight Perfetto tracks.

Reject incomplete alignment. The two split IDs below belong to this revision and
the first timestamp offset is not assumed. The client window is passed as the
already normalized event file from first_track.py.
"""

import gzip
import re
import statistics as st
import sys
from pathlib import Path

import orjson


def load(trace, first):
    fseq = orjson.loads(gzip.open(first, "rb").read())
    reference = [
        (t, int(s.split("split")[1].split("_")[0]), d)
        for t, s, d in fseq
        if s.startswith("ops_L1933_split")
        and int(s.split("split")[1].split("_")[0]) >= 17
    ]
    assert reference and {z for _, z, _ in reference} == {23, 24}
    a, b = reference[0][0], reference[-1][0]
    raw = orjson.loads(gzip.open(trace, "rb").read())
    threads = {
        (q["pid"], q["tid"]): q["args"]["name"].split(":")[-1]
        for q in raw
        if q.get("name") == "thread_name"
        and re.fullmatch(r"tpu-execution:.*_TC[01]", q["args"]["name"])
    }
    assert len(threads) == len(set(threads.values())) == 8
    tracks = {v: [] for v in threads.values()}
    for q in raw:
        if q.get("ph") != "X" or not (a - 3000000 <= q["ts"] <= b + 3000000):
            continue
        t = threads.get((q["pid"], q["tid"]))
        if t is None:
            continue
        m = re.fullmatch(r"ops_L1933_split(\d+)_fwd", q["name"])
        if not m:
            continue
        z = int(m[1])
        if z < 17:
            continue
        tracks[t].append((q["ts"], z, q["dur"]))
    del raw
    for t, line in tracks.items():
        line.sort()
        # Select the unique offset with ALL buckets matching. Use time as an independent check.
        n = len(reference)
        (j,) = [
            i
            for i in range(len(line) - n + 1)
            if all(v[1] == w[1] for v, w in zip(line[i:], reference))
        ]
        row = line[j : j + n]
        tracks[t] = row
        lag = [abs(v[0] - w[0]) for v, w in zip(row, reference)]
        # TP rank entry can be skewed by queued work. Check that each
        # collective overlaps rank zero and separately that the rank's
        # completion is closer to this launch than to either neighbor.
        a_end = [v[0] + v[2] for v in row]
        b_end = [v[0] + v[2] for v in reference]
        assert all(
            max(v[0], w[0]) < min(v[0] + v[2], w[0] + w[2])
            for v, w in zip(row, reference)
        )
        assert all(
            abs(x - y) < min([abs(x - b_end[l]) for l in (i - 1, i + 1) if 0 <= l < n])
            for i, (x, y) in enumerate(zip(a_end, b_end))
        )
        print(
            "max absolute completion delta us",
            t,
            max(abs(x - y) for x, y in zip(a_end, b_end)),
        )
        if t == "0x0x0_TC0":
            assert reference == row
        print(t, len(row), max(lag), round(sum(x[2] for x in row) / 1e6, 3))
    return [
        (
            (t % 86400000000) / 1e6,
            z,
            (
                max(v[i][0] + v[i][2] for v in tracks.values())
                - min(v[i][0] for v in tracks.values())
            )
            / 1000,
            *[tracks[k][i][2] / 1000 for k in sorted(tracks)],
        )
        for i, (t, z, _) in enumerate(reference)
    ]


def match(events, logs):
    f = []
    for l in gzip.open(logs, "rt"):
        if " TP0 " not in l or "Prefill batch," not in l:
            continue
        hh, mm, ss = map(int, l[12:20].split(":"))
        n, new, cache, hbm, host, run, queue, pending = (
            int(q) for q in re.findall(r"#[^:]+: (\d+)", l)
        )
        assert new > 0 and new <= 8192 and cache == hbm + host
        f.append(
            (
                hh * 3600 + mm * 60 + ss,
                23 + int(new > 4096),
                n,
                new,
                cache,
                host,
                run,
                queue,
                pending,
            )
        )
    n = len(events)
    (j,) = [
        i
        for i in range(len(f) - n + 1)
        if all(q[1] == w[1] for q, w in zip(f[i:], events))
    ]
    pairs = list(zip(events, f[j : j + n]))
    lag = [u[0] - v[0] for u, v in pairs]
    assert max(abs(d) for d in lag) < 1.1
    print("log delta", min(lag), st.median(lag), max(lag), "s")
    return [
        dict(
            t=u[0],
            bucket=(v[1] - 22) * 4096,
            rows=v[2],
            new=v[3],
            prefix=v[4],
            host=v[5],
            running=v[6],
            q=v[7],
            pending=v[8],
            wall_span=u[2],
            ms=u[3:],
        )
        for u, v in pairs
    ]


if __name__ == "__main__":
    trace, first, logs, dest = sys.argv[1:]
    rows = match(load(trace, first), logs)
    print(
        "total rows, tokens, padded, cached, host",
        len(rows),
        *[sum(r[k] for r in rows) for k in ("new", "bucket", "prefix", "host")],
    )
    Path(dest).write_bytes(orjson.dumps(rows))
