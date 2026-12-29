"""Join the selected D and client first token to profiling turns. No prefix names leave RAM."""

import gzip
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from target_mix import extract
from turn_eviction import routes
from vacancy29 import ledger, recover


def link(name):
    p = Path(name + ".r28")
    folder = Path("ex29-final-events") / name
    turns, _ = extract(p)
    rooms = defaultdict(dict)
    for path in sorted(folder.glob("*.part")):
        with path.open(errors="replace") as lines:
            for line in lines:
                if not line.startswith("[20") or "[dram-offload-trace]" not in line:
                    continue
                m = dict(re.findall(r"(\w+)=(\S+)", line))
                ev = m.get("ev")
                if ev not in {"admit", "store_offer", "bootstrap"} or m["room"] == "0":
                    continue
                m["time"] = (
                    datetime.fromisoformat(line[1:20]).replace(tzinfo=UTC).timestamp()
                )
                r = rooms[m["room"]]
                r[ev] = m if ev not in r else None
    mapping = routes(p, folder / "router.log")
    base = {t for t, route in mapping.items() if route}
    # Duplicate client start times in the second pilot rule out this fallback.
    if name != "ex29-ppo80-1":
        mapping.update(recover(p, folder, turns, mapping, rooms))
    table = ledger(turns, mapping, rooms)
    seen = {}
    named = {}
    for wid, suf in enumerate(["decode", "decode2"]):
        suffix = Path(name + "." + suf + ".suffix29")
        if name.startswith("ex29-pp"):
            for line in suffix.read_text(errors="replace").splitlines():
                r = re.search(
                    r"Raiden pipeline room (\d+): this decode holds (\d+) tokens, receives (\d+) pages",
                    line,
                )
                if r:
                    assert r[1] not in named
                    named[r[1]] = (wid, int(r[2]), int(r[3]))
        with gzip.open(name + "." + suf + ".live29.gz", "rt", errors="replace") as r:
            for line in r:
                m = re.search(r"ev=store_offer room=(\d+) ", line)
                if m and m[1] != "0":
                    seen[m[1]] = wid if m[1] not in seen else None
    out = []
    ctr = Counter()
    ids = Counter()
    for q in turns.values():
        worker, room = table[q.start]
        if not room:
            ctr["unpaired"] += 1
            continue
        key = str(mapping[q.start]["room"])
        d = seen.get(key)
        if d is None:
            ctr["no unique D"] += 1
            continue
        o = room["store_offer"]
        boot = room["bootstrap"]
        a = room["admit"]
        assert str(o["room"]) == key and str(boot["room"]) == key
        assert q.start <= q.start + q.ttft <= q.end + 0.001
        ids[d, worker] += 1

        def now(x):
            return round((x % 86400) * 1e6)

        logged = int(key in named)
        w, held, pages = named.get(key, (d, -1, -1))
        if logged:
            assert w == d and held % 256 == 0
            assert pages + held // 256 == (q.prompt + 255) // 256
            ctr["prefix_logged"] += 1
        elif name.startswith("ex29-pp"):
            held, pages = 0, (q.prompt + 255) // 256

        def pagesize(v):
            return int(v) if v.isdigit() else -1

        out.append(
            (
                d,
                now(q.start),
                now(q.start + q.ttft),
                now(q.end),
                q.prompt,
                q.new,
                q.output,
                now(o["time"]),
                now(boot["time"]),
                now(a["time"]),
                int(o["offered_pages"]),
                int(boot["recalled"]),
                q.start in base,
                held,
                pages,
                logged,
                pagesize(a["device"]),
                pagesize(a["host"]),
            )
        )
    print(
        name,
        len(turns),
        len(out),
        ctr,
        sorted(ids.values()),
        "original",
        sum(r[12] for r in out),
        flush=True,
    )
    assert len(ids) == 2 and len({d for d, w in ids}) == len({w for d, w in ids}) == 2
    np.save(name + ".brooms29.npy", np.array(out, dtype=np.int64))


if __name__ == "__main__":
    for k in [
        "ex29-ppf80-1",
        "ex29-spepf80-1",
        "ex29-ppk80-1",
        "ex29-ppo80-1",
        "ex29-ppc80-1",
    ]:
        link(k)
