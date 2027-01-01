"""Evaluate store policy on inferred page lineage and recorded D event order.

From an analysis directory, use a local, trusted block index via TRACES.
REPLAY_DIR is optional for local trusted caches. The public table contains
no ids or addresses. The reconstruction does not simulate reactions by P
or D, in-flight pins, or changes to writes, transfer order, and workload.
"""

import argparse
import collections
import contextlib
import csv
import sys
from pathlib import Path

import leaf_replay
import storesize as s


def simulate(run, tree, pages, windows):
    mod = s.load_store(str(tree))
    stats = collections.Counter()
    seen = {}
    for calls in run.calls:
        store, offers = run.replay(mod, calls, pages, windows)
        assert not set(offers).intersection(seen)
        assert store.used_pages <= pages and store.used_windows <= windows
        stats.update(store.stats)
        seen.update(offers)
    return stats, seen


def useful(v, own, prompt):
    end = min(prompt // s.PAGE, v[1]) * s.PAGE
    return end if end >= own + 2048 else own


def compare(name, run, parent, arm, pages, windows):
    header = Path(s.K.BASE, "stall", name + ".collect.txt").read_text().split()
    a, b = s.sec(header[2]), s.sec(header[4])
    assert 0 <= a < b
    u, ref = simulate(run, parent, pages, windows)
    v, obs = simulate(run, arm, pages, windows)
    assert ref.keys() == obs.keys()
    before = run.computed(ref, a, b - a)
    after = run.computed(obs, a, b - a)
    split = collections.defaultdict(collections.Counter)
    for room, z in ref.items():
        q = run.rooms.get(room)
        if not q or "admit" not in q or not a <= q["admit"][0] < b:
            continue
        r = obs[room]
        assert z[2:] == r[2:]
        drift = max(abs(z[k] - z[k + 2]) for k in (0, 1))
        own = run.own.get(room, 0) if q["recalled"] else q["admit"][1]
        prev, nxt = useful(z, own, q["p"]), useful(r, own, q["p"])
        gain = nxt - prev
        for subset in (
            ["all"]
            + (["within"] if drift <= 1 else [])
            + (["exact"] if drift == 0 else [])
        ):
            split[subset].update(
                rooms=1,
                original=q["p"] - prev,
                changed=q["p"] - nxt,
                more=int(gain > 0),
                less=int(gain < 0),
                saved=max(0, gain),
                lost=max(0, -gain),
                net=gain,
                more_offer=max(0, r[1] - z[1]),
                less_offer=max(0, z[1] - r[1]),
                actual=q["p"] - q["admit"][1],
                seen_positive=int(z[3] > 0),
                offers=int(z[1] > 0),
            )
    assert split["all"]["net"] == before - after
    for k, d in split.items():
        yield dict(
            run=name,
            pages=pages,
            windows=windows,
            subset=k,
            whole_before=before,
            whole_after=after,
            **d,
            reference_dropped=u["superseded_windows"],
            candidate_dropped=v["superseded_windows"],
            reordered=v["window_reclaim_reordered"],
            prev_pages=u["evicted_pages"],
            next_pages=v["evicted_pages"],
            prev_windows=u["evicted_windows"],
            next_windows=v["evicted_windows"],
            prev_busy=u["busy"],
            next_busy=v["busy"],
            prev_resumed=u["resumed_at_spare"],
            next_resumed=v["resumed_at_spare"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("runs", nargs="+")
    p.add_argument("--sizes", default="47520:495")
    a = p.parse_args()
    writer = None
    for n in a.runs:
        with contextlib.redirect_stdout(sys.stderr):
            run = leaf_replay.load(n)
        for pair in a.sizes.split(","):
            pages, windows = map(int, pair.split(":"))
            for row in compare(n, run, a.control, a.candidate, pages, windows):
                if writer is None:
                    writer = csv.DictWriter(
                        sys.stdout, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
                sys.stdout.flush()
        del run
