"""Pin a stage offer through the matched client's first token as a stress proxy.

Uses the public stage-store replay model with constrained window layout.
One-second log clocks and inferred lineage limit precision. Hold until
first-token time, or for a fixed number of following store events. Validate
the logical contents of every offer again at unpin. This is not a device
or payload test. Input logs, routing records and pickle caches must be trusted.
"""

import argparse
import collections
import contextlib
import csv
import math
import sys
from pathlib import Path

import leaf_replay
import storesize as s
from pp_store_gap import events
from pp_window_geometry import actual, geometry, solve
from pp_window_replay import useful


def times(name, run):
    for j, role in enumerate(("d", "d2")):
        ts = []
        for t, e, f in events(Path("stall", name + "." + role + ".live.txt"), "TP0"):
            if e == "store_push" and f["result"] == "stored":
                k = "push"
            elif e == "store_offer" and "landing_pages" in f:
                k = "offer"
            else:
                continue
            z = run.calls[j][len(ts)]
            assert z[0] == k
            if k == "offer":
                assert z[1] == f["room"]
            else:
                assert len(z[1]) * s.PAGE == int(f["len"])
            ts.append(t % 86400)
        assert len(ts) == len(run.calls[j]) and ts == sorted(ts)
        yield ts


def act(mod, run, calls, ts, policy):
    store = mod.StageLayoutStore(
        page_size=s.PAGE,
        pages=47520,
        window_pages=s.WIN,
        windows=495,
        resume_stride_pages=s.STRIDE,
    )
    stats = collections.Counter()
    refs = []
    snapshots = {}
    full = [None] * 47520
    swa = [None] * (495 * s.WIN)

    def finish(now):
        kept = []
        for until, m, labels in refs:
            if until > now:
                kept.append((until, m, labels))
                continue
            assert [full[i] for i in m.pages] == labels
            assert [swa[i] for i in m.window] == labels[-s.WIN :]
            store.unpin(m)
            stats.update(
                checked=1, checked_full=len(m.pages), checked_swa=len(m.window)
            )
        refs[:] = kept

    for i, (t, c) in enumerate(zip(ts, calls)):
        now = t if policy == "first" else i
        finish(now)
        if c[0] == "push":
            tokens = s.Tokens(c[1])
            if store.retain("", tokens, with_window=True):
                continue
            landing = store.reserve("", tokens, with_window=True, window_ends=c[2])
            if not landing:
                stats.update(declined=1)
                continue
            for a, b in enumerate(landing.new_pages, landing.first_new_page):
                full[b] = c[1][a]
            for a, b in landing.window_reads:
                swa[b] = c[1][a]
            store.commit(landing)
            stats.update(
                landed=1,
                pages=len(landing.new_pages),
                reads=len(landing.window_reads),
                no_read=not landing.new_pages and not landing.window_reads,
            )
            continue
        room = c[1]
        q = run.rooms.get(room)
        if not q or "req" not in q:
            continue
        req = run.requests[q["req"]]
        assert q["p"] == req["p"]
        cap = max(0, (q["p"] - 1) // s.PAGE)
        labels = req["d"][:cap]
        stats.update(truncated=len(labels) < len(req["d"]))
        tok = s.Tokens(labels)
        z = store.explain("", tok)
        m = store.match("", tok)
        assert (m.num_pages if m else 0) == z["resumable_pages"]
        snapshots[room] = (z["stored_pages"], z["resumable_pages"], c[2], c[3])
        if m is None:
            continue
        store.pin(m)
        if policy == "first":
            # Round up and keep all events in the same wall-clock second.
            through = max(t + 1, math.ceil(req["f"]))
            assert through - t < 1800
        else:
            through = i + 1 + int(policy)
        refs.append((through, m, labels[: m.num_pages]))
        stats["peak"] = max(stats["peak"], len(refs))
    finish(math.inf)
    assert not store.has_pins()
    stats.update(
        donor=store.stats.get("extension_window_pages_found", 0),
        joined=store.stats.get("resumed_between_windows", 0),
        evicted=store.stats["evicted_pages"],
        superseded=store.stats["superseded_windows"],
    )
    return stats, snapshots


def simulate(tree, run, calls, stamps, policy):
    stats = collections.Counter()
    offers = {}
    mod = s.load_store(str(tree))
    for call, ts in zip(calls, stamps):
        v, w = act(mod, run, call, ts, policy)
        assert not set(offers).intersection(w)
        v["peak"] = max(v["peak"], stats["peak"]) - stats["peak"]
        stats.update(v)
        offers.update(w)
    return stats, offers


def report(name, args):
    with contextlib.redirect_stdout(sys.stderr):
        run = leaf_replay.load(name)
    meta = Path("stall", name + ".collect.txt").read_text().split()
    a, b = s.sec(meta[2]), s.sec(meta[4])
    pulled = {
        f["room"]: int(f["pages"])
        for t, k, f in events(Path("stall", name + ".p.live.txt"), "PP0")
        if k == "recall_done" and int(f["pulled"])
    }
    link, _ = actual(name, run)
    stamps = list(times(name, run))
    for case in args.cases:
        calls = [list(c) for c in run.calls]
        for (j, i), g in link.items():
            k, br, ends = calls[j][i]
            if geometry(ends) != g:
                v = solve(len(br), *g, ends, case)
                assert v
                calls[j][i] = (k, br, v)
        for policy in args.holds:
            base, ref = simulate(args.base, run, calls, stamps, policy)
            for tag, tree in args.arm:
                stats, obs = simulate(tree, run, calls, stamps, policy)
                assert obs.keys() == ref.keys()
                spread = {"all": collections.Counter(), "exact": collections.Counter()}
                for room, z in ref.items():
                    q = run.rooms[room]
                    if "admit" not in q or not a <= q["admit"][0] < b:
                        continue
                    own = run.own.get(room, 0) if q["recalled"] else q["admit"][1]
                    before = useful(z, own, q["p"])
                    gain = useful(obs[room], own, q["p"]) - before
                    for key in ["all", "exact"] if z[:2] == z[2:] else ["all"]:
                        spread[key].update(
                            req=1,
                            work=q["p"] - before,
                            net=gain,
                            more=gain > 0,
                            less=gain < 0,
                            saved=max(gain, 0),
                            lost=max(-gain, 0),
                            landed_positive=int(
                                gain > 0
                                and pulled.get(room) == z[1]
                                and q["admit"][1] == z[1] * s.PAGE
                            ),
                            landed_effect=gain
                            if pulled.get(room) == z[1]
                            and q["admit"][1] == z[1] * s.PAGE
                            else 0,
                            matched_base=int(before == q["admit"][1]),
                            matched_effect=gain if before == q["admit"][1] else 0,
                        )
                for key, x in spread.items():
                    yield dict(
                        run=name,
                        case=case,
                        hold=policy,
                        arm=tag,
                        subset=key,
                        **x,
                        **{
                            f"{pre}_{k}": src[k]
                            for pre, src in (("base", base), ("new", stats))
                            for k in (
                                "truncated",
                                "peak",
                                "checked",
                                "checked_full",
                                "checked_swa",
                                "landed",
                                "declined",
                                "donor",
                                "pages",
                                "reads",
                                "no_read",
                                "joined",
                                "evicted",
                                "superseded",
                            )
                        },
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("runs", nargs="+")
    p.add_argument("--arm", nargs=2, action="append", required=True)
    p.add_argument("--cases", nargs="+", default=["prior"])
    p.add_argument("--holds", nargs="+", default=["0", "first", "32"])
    args = p.parse_args()
    wr = None
    for name in args.runs:
        for r in report(name, args):
            if not wr:
                wr = csv.DictWriter(sys.stdout, fieldnames=list(r), lineterminator="\n")
                wr.writeheader()
            wr.writerow(r)
            sys.stdout.flush()
