"""Upper bound on recovery using only the committed sliding-window slots.

Use a private trusted local replay index. The request order, placement,
successful pushes, expiry order and touches stay those of the parent store.
Slot labels for the window pool refer to the same page path as FULL labels.
No payloads or per-request keys are exported.
"""

from collections import Counter, defaultdict
import contextlib
import argparse
import csv
import sys
from pathlib import Path
import leaf_replay
import storesize as s
from pp_window_geometry import actual, geometry, solve
from pp_window_replay import useful


def bound(run, mod, calls, left, right):
    out = defaultdict(Counter)
    st = mod.StageLayoutStore(
        page_size=s.PAGE,
        pages=47520,
        windows=495,
        window_pages=s.WIN,
        resume_stride_pages=s.STRIDE,
    )
    swa = {}
    for ev, *p in calls:
        if ev == "push":
            tokens, ends = p
            tok = s.Tokens(tokens)
            if st.retain("", tok, with_window=True):
                continue
            slot = st.reserve("", tok, with_window=True, window_ends=ends)
            if slot is None:
                continue
            if slot.window:
                for pos in slot.window[len(tokens) :]:
                    swa.pop(pos, None)
            for i, pos in slot.window_reads:
                swa[pos] = tokens[i]
            st.commit(slot)
            continue
        room, actual_full, actual_end = p
        q = run.rooms.get(room)
        if not q or "req" not in q:
            continue
        ids = run.requests[q["req"]]["d"]
        tok = s.Tokens(ids)
        z = st.explain("", tok)
        m = st.match("", tok)
        d, e = z["stored_pages"], z["resumable_pages"]
        assert e == (m.num_pages if m else 0)
        if d <= e or "admit" not in q or not left <= q["admit"][0] < right:
            continue
        own = run.own.get(room, 0) if q["recalled"] else q["admit"][1]
        orig = useful((d, e), own, q["p"])
        if orig >= d * s.PAGE:
            continue
        held = {swa[i] for i in st._window_refs if i in swa}
        span = 0
        last = e
        exact = d == actual_full and e == actual_end
        near = 0
        assert all(key in held for key in ids[max(0, e - s.WIN) : e])
        for k in range(max(0, e - s.WIN + 1), d):
            span = span + 1 if ids[k] in held else 0
            if span == min(k + 1, s.WIN) or span >= s.WIN:
                last = k + 1
        improved = useful((d, last), own, q["p"]) - orig
        assert improved >= 0
        end_coverage = [key in held for key in ids[max(0, d - s.WIN) : d]]
        if end_coverage[-1]:
            near = len(end_coverage) - sum(end_coverage)
        for group in ["all"] + (["exact"] if exact else []):
            out[group]["largest"] = max(improved, out[group]["largest"])
            out[group].update(
                n=1,
                remaining=d * s.PAGE - orig,
                extended=last > e,
                longer=improved > 0,
                tokens=improved,
                end_covered=last == d,
                end_only=int(end_coverage[-1] and near > 0),
                one_missing=int(near == 1),
                one_potential=(d * s.PAGE - orig) * (near == 1),
                head_missing=int(near == 1 and not end_coverage[0]),
                head_potential=(d * s.PAGE - orig)
                * (near == 1 and not end_coverage[0]),
                holes=int(not end_coverage[-1]),
            )
    return out


def summarize(n, run, mod):
    time = Path("stall", n + ".collect.txt").read_text().split()
    a, b = s.sec(time[2]), s.sec(time[4])
    link, _ = actual(n, run)
    for mode in ("prior", "latest", "earliest"):
        calls = [list(z) for z in run.calls]
        for (j, i), g in link.items():
            k, br, ends = run.calls[j][i]
            if geometry(ends) == g:
                continue
            v = solve(len(br), *g, ends, mode)
            assert v
            calls[j][i] = (k, br, v)
        for idx, events in enumerate(calls):
            for group, z in bound(run, mod, events, a, b).items():
                yield dict(run=n, mode=mode, side=idx, subset=group, **z)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tree")
    p.add_argument("runs", nargs="+")
    args = p.parse_args()
    wr = None
    mod = s.load_store(args.tree)
    for n in args.runs:
        with contextlib.redirect_stdout(sys.stderr):
            run = leaf_replay.load(n)
        for r in summarize(n, run, mod):
            if not wr:
                wr = csv.DictWriter(sys.stdout, fieldnames=list(r), lineterminator="\n")
                wr.writeheader()
            wr.writerow(r)
            sys.stdout.flush()
        del run
