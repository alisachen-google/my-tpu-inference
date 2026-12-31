"""Evaluate PP stage-store capacity using actual pushes and offers.

Run in the setting documented in storesize.py. Page lineage uses trace blocks.
The admission times, pushes, requests, source D and local P hits stay fixed.
No output includes token IDs, room IDs or per-request rows. The first setting
is the measured control. Report all modeled changes relative to that control.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import leaf_replay
import storesize as s


def layout(store, stage_gib, local_gb, ratio):
    if not all(isinstance(x, int) and x > 0 for x in (stage_gib, local_gb, ratio)):
        raise ValueError("a disabled local size would fall back to ratio sizing")
    pages, windows = store.size_store(
        budget_bytes=8 * stage_gib * 2**30,
        page_bytes=8 * 2**20,
        window_page_bytes=28 * 2**20,
        window_pages=8,
        pages_per_window_page=ratio,
    )
    local_pages = local_gb * 10**9 // 2**20 + 1
    stage_mib = 8 * pages + 8 * 28 * windows
    assert stage_mib <= stage_gib * 8192 and pages == ratio * 8 * windows
    return dict(
        stage_gib=stage_gib,
        local_gb=local_gb,
        ratio=ratio,
        pages=pages,
        windows=windows,
        stage_mib=stage_mib,
        local_slots=local_pages * s.PAGE,
        total_mib=stage_mib + 8 * local_pages,
    )


def run_at(store, run, shape):
    out = {}
    stats = Counter()
    for stream in run.calls:
        st, matches = run.replay(store, stream, shape["pages"], shape["windows"])
        stats.update(st.stats)
        assert not out.keys() & matches.keys()
        out.update(matches)
    return out, stats


def new_tokens(prompt, own, available):
    if not 0 <= own <= prompt or available < 0:
        raise ValueError("invalid prefix")
    offered = min(available, prompt // s.PAGE) * s.PAGE
    return prompt - (offered if offered - own >= 2048 else own)


def benefit(run, offers, t0, t1, ref=None):
    values = {}
    totals = Counter()
    for room, q in run.rooms.items():
        if "admit" not in q or not t0 <= q["admit"][0] < t1:
            continue
        own = run.own.get(room, 0) if q["recalled"] else q["admit"][1]
        old = offers.get(room)
        offered = old[1] if old else 0
        cost = new_tokens(q["p"], own, offered)
        live = q["p"] - q["admit"][1]
        totals.update(
            requests=1,
            computed=cost,
            live=live,
            matched=old is not None,
            own_missing=bool(q["recalled"] and room not in run.own),
        )
        if old:
            stored, _, logged_stored, logged_resume = old
            totals.update(
                exact=offered == logged_resume,
                near=abs(offered - logged_resume) <= 1,
                same_stored=stored == logged_stored,
                offered_pages=offered,
                logged_pages=logged_resume,
                no_window=bool(stored and not offered),
            )
        if ref is not None:
            change = ref[room][0] - cost
            if change:
                agree = old is not None and ref[room][1] == old[3]
                totals.update(
                    better=change > 0,
                    worse=change < 0,
                    saved=max(0, change),
                    spent=max(0, -change),
                    matched_net=change if agree else 0,
                    exact_changes=agree,
                )
        values[room] = (cost, offered)
    return values, totals


def main(name, grid):
    header = (
        Path(os.environ.get("H", s.K.BASE), "stall", name + ".collect.txt")
        .read_text()
        .split()
    )
    t0, t1 = s.sec(header[2]), s.sec(header[4])
    assert 3500 < t1 - t0 < 3800
    store = s.load_store(os.environ["TREE"])
    run = leaf_replay.load(name)
    assert len(run.calls) == int(os.environ.get("DECODERS", "2")) and all(
        len(stream) > 0 for stream in run.calls
    )
    ref = None
    for params in grid:
        shape = layout(store, *params)
        offers, stats = run_at(store, run, shape)
        curr, totals = benefit(run, offers, t0, t1, ref)
        assert totals["computed"] == run.computed(offers, t0, t1 - t0)
        if ref is None:
            ref = curr
            base = totals["computed"]
        assert curr.keys() == ref.keys()
        print(
            json.dumps(
                {
                    **shape,
                    **totals,
                    "delta": round(100 * (totals["computed"] / base - 1), 3),
                    "evicted": stats["evicted_pages"],
                    "new": stats["landed_pages"],
                    "reused": stats["reused_pages"],
                    "no_room": stats["no_room"],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("run")
    cli.add_argument("grid", nargs="*", help="stage_GiB:local_GB:pages_per_window_page")
    a = cli.parse_args()
    main(
        a.run,
        [
            tuple(map(int, x.split(":")))
            for x in (
                a.grid
                or ["60:6:12", "64:1:12", "60:6:10", "60:6:14", "64:1:10", "64:1:14"]
            )
        ],
    )
