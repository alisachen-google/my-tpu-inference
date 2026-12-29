"""Replay a PP write length floor and long offer refresh on identical traffic.

Use storesize.py inputs, the #48 tree and a trusted local REPLAY_DIR. Only
suppress recorded short writes. Keep issued offers, decoder assignments,
other writes and local hits fixed. Estimate the change in fresh input at
the same admissions. No time or changed PP ballot schedule is simulated.
"""

import argparse
import os
from collections import Counter
from pathlib import Path

import leaf_replay
import storesize as s
from refresh_replay29 import simulate, usable


def explain(run, calls, key, pages, windows, minimum, refresh):
    # Report only operations on the deepest affected branch within one stream.
    mod = s.load_store(os.environ["TREE"])
    tok = s.Tokens(run.requests[run.rooms[key]["req"]]["d"])
    target = set(tok.d)
    (batch,) = [b for b in calls if any(c[:2] == ("offer", key) for c in b)]
    st = mod.StageLayoutStore(
        page_size=s.PAGE,
        pages=pages,
        window_pages=s.WIN,
        windows=windows,
        resume_stride_pages=s.STRIDE,
        refresh_min_pages=refresh,
    )
    lost = []

    def evict(n):
        if n.digest in target:
            lost.append((n.depth, n.stamp < 0))

    st.on_evict = evict
    last = []
    for i, c in enumerate(batch):
        if c[0] == "push":
            if len(c[1]) * s.PAGE < minimum:
                continue
            q = s.Tokens(c[1])
            if st.retain("", q, with_window=True):
                continue
            buf = st.reserve("", q, with_window=True, window_ends=c[2])
            if buf is not None:
                st.commit(buf)
            if c[1][-1] in target or lost:
                last.append(
                    (
                        i,
                        len(c[1]),
                        len(lost),
                        lost[0][1] if lost else None,
                        st.explain("", tok)["resumable_pages"],
                    )
                )
                lost.clear()
        elif c[1] == key:
            print(
                "replay",
                minimum,
                refresh,
                "last three relevant writes (ordinal,pages,lost,returned,remaining)",
                last[-3:],
            )
            return st.explain("", tok)["resumable_pages"]
        elif "req" in run.rooms.get(c[1], {}):
            st.match("", s.Tokens(run.requests[run.rooms[c[1]]["req"]]["d"]))
    raise ValueError("missing replay offer")


def compare(run, reference, control, changed, start, finish):
    count = Counter()
    loss = (0, None)
    assert control.keys() == changed.keys() == reference.keys()
    for room, c in reference.items():
        q = run.rooms.get(room)
        if not q or "admit" not in q or not start <= q["admit"][0] < finish:
            continue
        count["scored"] += 1
        if max(abs(c[i] - c[i + 2]) for i in range(2)) > 1:
            continue
        count["agreement"] += 1
        own = run.own.get(room, 0) if q["recalled"] else q["admit"][1]
        delta = usable(changed[room], own, q["p"]) - usable(control[room], own, q["p"])
        if delta > 0:
            count["better"] += 1
            count["saved"] += delta
        if delta < 0:
            count["worse"] += 1
            count["lost"] -= delta
            if -delta > loss[0]:
                loss = (-delta, room)
    return count, loss


def inspect(name, pages, windows, minimum, refresh, detail):
    run = leaf_replay.load(name)
    calls = run.calls
    header = Path(s.K.BASE, "stall", name + ".collect.txt").read_text().split()
    start, finish = s.sec(header[2]), s.sec(header[4])
    assert 0 <= start < finish and min(pages, windows, minimum, refresh) > 0
    table = {}
    print(name, "pages, windows, stride", pages, windows, s.STRIDE)
    for fl, ref in [(0, 0), (minimum, 0), (0, refresh), (minimum, refresh)]:
        run.calls = [
            [c for c in batch if c[0] != "push" or len(c[1]) * s.PAGE >= fl]
            for batch in calls
        ]
        dropped = sum(map(len, calls)) - sum(map(len, run.calls))
        stats, offers = simulate(run, pages, windows, ref)
        table[fl, ref] = offers
        print(
            "floor, refresh, writes removed, computed, landed pages, evicted pages",
            fl,
            ref,
            dropped,
            run.computed(offers, start, finish - start),
            stats["landed_pages"],
            stats["evicted_pages"],
            flush=True,
        )
    run.calls = calls
    base = table[0, 0]
    for left, right in [
        ((0, 0), (minimum, 0)),
        ((0, 0), (0, refresh)),
        ((0, 0), (minimum, refresh)),
        ((0, refresh), (minimum, refresh)),
        ((minimum, 0), (minimum, refresh)),
    ]:
        counts, loss = compare(run, base, table[left], table[right], start, finish)
        print("delta on common reference", left, right, dict(counts), flush=True)
        if detail and left == (0, 0) and right == (minimum, 0) and loss[1] is not None:
            key = loss[1]
            print(
                "worst return lost",
                loss[0],
                "prompt",
                run.rooms[key]["p"],
                "measured hit",
                run.rooms[key]["admit"][1],
            )
            for (fl, ref), offers in table.items():
                n = explain(run, calls, key, pages, windows, fl, ref)
                assert n == offers[key][1]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("pages", type=int)
    p.add_argument("windows", type=int)
    p.add_argument("--minimum", type=int, default=4096)
    p.add_argument("--refresh", type=int, default=512)
    p.add_argument("--detail", action="store_true")
    a = p.parse_args()
    inspect(**vars(a))
