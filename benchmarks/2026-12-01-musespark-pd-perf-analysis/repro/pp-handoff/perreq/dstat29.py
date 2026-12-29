"""Group sampled decode load by preallocation waiting and served row cap."""

import collections as co

from pathlib import Path
import re, os, statistics as st
import gzip
from decoder_gaps import sec


def roles(n):
    """One log per distinct D worker. Count only TP0."""
    for i in range(1, 5):
        role = "decode" + (str(i) if i > 1 else "")
        if (
            not Path(f"stall/{n}.{role}.gz").exists()
            and not samplefile(n, role).exists()
        ):
            if i == 1:
                raise FileNotFoundError(f"Missing decoder logs for {n}")
            break
        yield role


def samplefile(n, r):
    return Path(os.environ.get("TMPDIR", "/tmp")) / "qdecode29" / f"{n}.{r}.dlogs"


def lines(n, r):
    """An optional prefiltered file speeds repeat scans of very large logs."""
    if samplefile(n, r).exists():
        with samplefile(n, r).open(errors="replace") as src:
            yield from src
    else:
        with gzip.open(f"stall/{n}.{r}.gz", "rb") as src:
            for l in src:
                if b"Decode batch," in l and b"TP0 " in l:
                    yield l.decode(errors="replace")


def dlogs(n, r):
    a, b = map(sec, Path("stall/" + n + ".collect.txt").read_text().split()[2:5:2])
    if a >= b:
        raise ValueError("Expected a same-day timed interval")
    for l in lines(n, r):
        t = sec(l[12:20])
        if t < a or t >= b:
            continue
        x = re.search(
            r"running-req: (\d+).*?full token usage: ([.\d]+).*?window_\d+ token usage: ([.\d]+).*?pre-allocated usage: ([.\d]+).*?prealloc-req: (\d+), #transfer-req: (\d+).*?#queue-req: (\d+)",
            l,
        )
        if x:
            rows, full, win, transfer, pend, xf, ready = map(float, x.groups())
            yield t, rows, full, win, transfer, pend, xf, ready, rows + xf + ready


def summary(n, cap):
    print(
        n,
        cap,
        "n mean rows full win alloc pending transfer ready live P95 full max_live",
    )
    for r in roles(n):
        data = list(dlogs(n, r))
        for key, f in [
            ("all", lambda z: True),
            ("pre", lambda z: z[5] > 0),
            ("room", lambda z: z[5] > 0 and z[1] < cap and not z[7]),
            ("empty", lambda z: z[5] > 0 and not z[6] and not z[7]),
        ]:
            cut = [z for z in data if f(z)]
            if cut:
                print(
                    r,
                    key,
                    len(cut),
                    *(round(st.mean(z), 2) for z in list(zip(*cut))[1:]),
                    sorted(x[2] for x in cut)[int(0.95 * len(cut))],
                    max(x[-1] for x in cut),
                )


def pressure(n, cap, metadata=None, pool_capacity=None):
    """Exposure to the specified metadata and request pool limits.

    Weight each observed decoder-second equally, averaging repeated
    log records within it. Exclude unobserved seconds. These are samples
    of pressure only. Neither a free row nor a nonempty queue proves that
    a request can execute. Default to 2x and 3x only on the original recipe. Use the actual
    limits on patched or nondefault builds.
    """
    if metadata is None:
        metadata = 2 * cap
    if pool_capacity is None:
        pool_capacity = 3 * cap
    if not (cap > 0 and metadata > 0 and pool_capacity >= cap):
        raise ValueError("Invalid capacity")
    data = co.defaultdict(list)
    for r in roles(n):
        for x in dlogs(n, r):
            data[r, x[0]].append(x)
    marks = co.Counter()
    for vals in data.values():
        for t, rows, full, win, alloc, pend, xf, ready, live in vals:
            wait = pend > 0
            short = rows < cap and not ready
            meta = xf >= metadata
            pool = live >= pool_capacity
            for k, x in dict(
                observed=True,
                run=rows,
                backlog=wait,
                room=short,
                opportunity=wait and short,
                limited=wait and short and (meta or pool),
                only_meta=wait and short and meta and not pool,
                low=wait and short and (meta or pool) and full < 0.75 and win < 0.75,
                spare_if=(cap - rows) if wait and short and (meta or pool) else 0,
                meta=wait and meta,
                pool=wait and pool,
                other=wait and not (meta or pool),
            ).items():
                marks[k] += x / len(vals)
    print(
        n,
        round(marks["run"] / marks["observed"], 3),
        *[
            round(marks[k], 1)
            for k in (
                "observed",
                "backlog",
                "pool",
                "meta",
                "other",
                "room",
                "opportunity",
                "limited",
                "only_meta",
                "low",
                "spare_if",
            )
        ],
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profiles", nargs="+", metavar="NAME:ACTIVE_ROWS[:METADATA:POOL]")
    p.add_argument("--detail", action="store_true")
    a = p.parse_args()
    print(
        "name avg_rows observed backlog pool meta other room opportunity limited only_meta low spare_if"
    )
    for x in a.profiles:
        n, c, *limits = x.split(":")
        if len(limits) not in (0, 2):
            p.error("Provide both metadata and pool capacity, or neither")
        pressure(n, int(c), *map(int, limits))
        if a.detail:
            summary(n, int(c))
