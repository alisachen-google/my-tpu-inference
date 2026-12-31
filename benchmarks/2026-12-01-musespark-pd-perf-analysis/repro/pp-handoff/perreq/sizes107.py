"""Join PP stage-layout offer costs to decoded offer clocks without room IDs."""

import argparse
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

OFFER = re.compile(
    rb"ev=store_offer .*?\bprompt=(\d+) offered_pages=(\d+) reason=\S+ stored_pages=(\d+) landing_pages=(\d+) resumable_pages=(\d+)"
)


def details(folder, d):
    files = [
        p
        for p in sorted(folder.rglob("sglang-server.0.*.gz"))
        if p.parent.parent.name.endswith("-decode-" + str(d))
    ]
    assert files
    with subprocess.Popen(
        ["gzip", "-dc", *map(str, files)], stdout=subprocess.PIPE
    ) as feed:
        r = subprocess.run(
            ["rg", "-a", "-F", "ev=store_offer "],
            stdin=feed.stdout,
            capture_output=True,
        )
        assert r.returncode == 0 and feed.wait() == 0
    by_time = {}
    for line in r.stdout.splitlines():
        m = OFFER.search(line)
        if not m:
            continue
        assert b" TP0 " in line[:110]
        stamp = (
            datetime.fromisoformat(
                line.split(b" ", 1)[0].decode().replace("Z", "+00:00")
            ).timestamp()
            % 86400
        )
        prompt, offered, stored, landing, resumable = map(int, m.groups())
        assert (
            offered == resumable <= stored
            and stored + landing <= prompt // 256
            and prompt % 256 == 0
        )
        by_time.setdefault((stamp, prompt, offered), set()).add((stored, landing))
    return by_time


def collect(name, archives, clocks, offers):
    rows = np.load(clocks / (name + ".69.npz"))["rows"]
    data = np.load(offers / (name + ".offers105.npy"))
    assert len(data) == len(rows)
    with ThreadPoolExecutor(2) as ex:
        logs = list(ex.map(lambda d: details(archives / name, d), [0, 1]))
    y = np.full((len(data), 4), -1, dtype=int)
    for i, (stamp, n) in enumerate(data):
        p = (int(rows[i, 5]) - 1) // 256
        if np.isfinite(stamp):
            z = logs[int(rows[i, 3])].get((stamp, p * 256, n), set())
            if len(z) == 1:
                y[i] = [p, int(n), *next(iter(z))]
    assert (y[:, 0] >= 0).sum() >= 0.99 * len(y)
    return y


def summary(name, y):
    p, r, s, l = y[y[:, 0] >= 0].T
    needs = np.minimum(s + l + 1, p)
    print(
        name,
        len(y),
        len(p),
        "early",
        int((needs < p).sum()),
        "p",
        p.sum(),
        "needed",
        needs.sum(),
        "trace off",
        np.minimum(s + 1, p).sum(),
        "old M tok",
        np.round(p.sum() * 256 / 1e6, 3),
        "new M tok",
        np.round(needs.sum() * 256 / 1e6, 3),
        "saved",
        np.round(1 - needs.sum() / p.sum(), 4),
        "offer",
        np.sum(r > 0),
        "stored",
        np.sum(s > 0),
        "landing",
        np.sum(l > 0),
        "pct",
        np.percentile(np.column_stack([p, needs]), [50, 90, 95, 99], axis=0)
        .astype(int)
        .tolist(),
        flush=True,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for k in ["archive", "clocks", "offers", "out"]:
        a.add_argument(k, type=Path)
    a.add_argument("names", nargs="+")
    args = a.parse_args()
    for name in args.names:
        y = collect(name, args.archive, args.clocks, args.offers)
        np.save(args.out / (name + ".lengths107.npy"), y)
        summary(name, y)
