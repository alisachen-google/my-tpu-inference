"""Separate observed zero-offer cases from existing recall transfers.

Bits indicate fallback retention, window splice and reuse on a shorter
write respectively. Check a matched initial D offer and P admission.
The proxy can predict a new transfer but cannot observe one from the
original run. Group by original evidence before comparing any variants.
"""

import argparse
from collections import Counter
import contextlib
import csv
from pathlib import Path
import sys

from pp_resume_pins import (
    actual,
    events,
    geometry,
    leaf_replay,
    s,
    simulate,
    solve,
    times,
    useful,
)


def bucket(z, before, admitted, read, recalled):
    if z[:2] != z[2:]:
        return "D-mismatch"
    if before != admitted:
        return "P-mismatch"
    if recalled:
        if read and read == z[1] and admitted == read * s.PAGE:
            return "read"
        return "other-read"
    if read:
        return "other-read"
    return "no-offer" if not z[1] else "unused-offer"


def counterfactual(n, opts):
    with contextlib.redirect_stdout(sys.stderr):
        run = leaf_replay.load(n)
    meta = Path("stall", n + ".collect.txt").read_text().split()
    a, b = s.sec(meta[2]), s.sec(meta[4])
    pulled = {
        f["room"]: int(f["pages"])
        for _, k, f in events(Path("stall", n + ".p.live.txt"), "PP0")
        if k == "recall_done" and int(f["pulled"])
    }
    link, _ = actual(n, run)
    stamps = list(times(n, run))
    for case in opts.cases:
        calls = [list(c) for c in run.calls]
        for (j, i), g in link.items():
            k, br, ends = calls[j][i]
            if geometry(ends) != g:
                v = solve(len(br), *g, ends, case)
                assert v
                calls[j][i] = (k, br, v)
        for policy in opts.holds:
            base, ref = simulate(opts.base, run, calls, stamps, policy)
            for i in range(1, 8):
                flags = f"{i:03b}"
                stats, obs = simulate(opts.variants / flags, run, calls, stamps, policy)
                assert obs.keys() == ref.keys()
                roll = {"all": Counter()}
                for room, z in ref.items():
                    q = run.rooms[room]
                    if "admit" not in q or not a <= q["admit"][0] < b:
                        continue
                    admit = q["admit"][1]
                    own = run.own.get(room, 0) if q["recalled"] else admit
                    before = useful(z, own, q["p"])
                    after = useful(obs[room], own, q["p"])
                    gain = after - before
                    group = bucket(z, before, admit, pulled.get(room), q["recalled"])
                    for key in ["all", group]:
                        c = roll.setdefault(key, Counter())
                        c.update(
                            req=1,
                            work=q["p"] - before,
                            net=gain,
                            more=gain > 0,
                            less=gain < 0,
                            saved=max(0, gain),
                            lost=max(0, -gain),
                            new_remote=after > own and before == own,
                            no_remote=after == own and before > own,
                            extended_reads=after > before > own,
                        )
                        c["biggest"] = max(c["biggest"], gain)
                        c["worst"] = min(c["worst"], gain)
                for key, c in roll.items():
                    yield dict(
                        run=n,
                        case=case,
                        hold=policy,
                        bits=flags,
                        group=key,
                        **c,
                        **{
                            x: base[x] - stats[x] if key == "all" else ""
                            for x in ("pages", "reads", "evicted", "declined")
                        },
                        **{
                            x: stats[x] if key == "all" else ""
                            for x in (
                                "checked_full",
                                "checked_swa",
                                "peak",
                                "no_read",
                                "joined",
                                "donor",
                            )
                        },
                    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("variants", type=Path)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--cases", nargs="+", default=["prior"])
    ap.add_argument("--holds", nargs="+", default=["first"])
    opts = ap.parse_args()
    writer = None
    for name in opts.names:
        for r in counterfactual(name, opts):
            if writer is None:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=list(r), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(r)
            sys.stdout.flush()
