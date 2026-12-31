"""Join decode-side stage-store offers to a private request timeline.

The CRI timestamp is when the logger's message reached the container log.
It can follow the CPU allocation and can be delayed by logging.
No request identifiers are exported. Only save the local array privately.
"""

import argparse
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from phase_tail30 import route_index
from turn_eviction import routes


def collect(archive, d):
    files = [
        p
        for p in sorted(archive.rglob("sglang-server.0.*.gz"))
        if p.parent.parent.name.endswith("-decode-" + str(d))
    ]
    assert files
    rx = re.compile(
        rb"ev=store_offer room=(\d+) .*?\bprompt=(\d+) offered_pages=(\d+) reason=(\S+)"
    )
    with subprocess.Popen(
        ["gzip", "-dc", *map(str, files)], stdout=subprocess.PIPE
    ) as feed:
        z = subprocess.run(
            ["rg", "-a", "-F", "ev=store_offer "],
            stdin=feed.stdout,
            capture_output=True,
        )
        assert z.returncode == 0 and feed.wait() == 0
    found = {}
    for l in z.stdout.splitlines():
        assert b" TP0 " in l[:120]
        t = datetime.fromisoformat(
            l.split(b" ", 1)[0].decode().replace("Z", "+00:00")
        ).astimezone(timezone.utc)
        m = rx.search(l)
        assert m
        room = m[1].decode()
        found.setdefault(room, []).append([t.timestamp() % 86400, int(m[2]), int(m[3])])
    print(
        archive.name,
        d,
        "logs",
        sum(map(len, found.values())),
        "unique",
        len(found),
        "repeated",
        sum(len(v) != 1 for v in found.values()),
        "duplicate stamps",
        sum(len(v) != len(set(y[0] for y in v)) for v in found.values()),
        flush=True,
    )
    return found


def join(name, archive, events, clients, clocks):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(2) as pool:
        offers = list(pool.map(lambda d: collect(archive / name, d), (0, 1)))
    path = clients / (name + ".jsonl")
    folder = events / name
    routed = routes(path, folder / "router.log")
    choices = route_index(folder)
    rows = np.load(clocks / (name + ".69.npz"))["rows"]
    by_start = {v: i for i, v in enumerate(rows[:, 0])}
    assert len(by_start) == len(rows)
    result = np.full((len(rows), 2), np.nan)
    for l in path.open("rb"):
        r = json.loads(l)
        meta = r["metadata"]
        if meta["benchmark_phase"] != "profiling" or meta.get("was_cancelled"):
            continue
        t = meta["request_start_ns"] / 1e9
        i = by_start.get(t % 86400)
        if i is None:
            continue
        route = routed[t]
        d = choices[route["decision"]]
        room = str(route["room"])
        assert rows[i, 3] == d and np.isnan(result[i]).all()
        if room in offers[d]:
            matches = [
                v
                for v in offers[d][room]
                if rows[i, 0] - 0.25 <= v[0] <= rows[i, 1] + 0.25
                and int((rows[i, 5] - 1) // 256) * 256 == v[1]
            ]
            if len(matches) != 1:
                continue
            assert not any(
                rows[i, 0] - 0.25 <= v[0] <= rows[i, 1] + 0.25
                and int((rows[i, 5] - 1) // 256) * 256 == v[1]
                for v in offers[1 - d].get(room, [])
            )
            x, p, n = matches[0]
            assert p == (int(rows[i, 5]) - 1) // 256 * 256
            result[i] = [x, n]
    matched = np.isfinite(result[:, 0])
    gap = result[:, 0] - rows[:, 0]
    margin = rows[:, 1] - result[:, 0]
    print(
        name,
        len(rows),
        matched.sum(),
        int((gap < 0).sum()),
        int((margin < 0).sum()),
        np.nanpercentile(gap, [0, 25, 50, 90, 99, 100]).round(4),
        flush=True,
    )
    assert matched.sum() >= 0.98 * len(rows)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "events", "clients", "clocks", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("names", nargs="+")
    a = p.parse_args()
    for name in a.names:
        data = join(name, a.archive, a.events, a.clients, a.clocks)
        np.save(a.out / (name + ".offers105.npy"), data)
