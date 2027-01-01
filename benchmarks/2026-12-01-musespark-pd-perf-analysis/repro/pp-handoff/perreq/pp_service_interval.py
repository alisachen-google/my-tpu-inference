"""Apply the actual prefill selectors and integrate recorded decode pressure.

Condition on an observed first admission consistent with the chosen LPF
arrival proxy and all known pending long requests. Only earlier events
update the selectors. The selectors cannot see later queue states.
A positive score means selected D had vacancy and waiting transfers
while the alternative D had ready work. Negative indicates the reverse.
Integrate only where both queue gauges are recent. Original scheduling
determines the labels, so neither duration nor sum is saved wall time.
"""

import argparse
from pathlib import Path
import csv
import sys
import numpy as np
from pp_reports_replay import load, snapshot
from pp_suffix_order import users, choose
from pp_service_age import label


def curve(q, cap, age):
    ticks = np.unique(
        np.concatenate([g[:, 0] + shift for g in q for shift in (0, age)])
    )
    mid = (ticks[1:] + ticks[:-1]) * 0.5
    seen, y, v = label(q, mid, cap, age, 0)
    marks = np.array([seen, y > 0, y < 0, v > 0, v < 0]).T.astype(float)
    area = np.vstack((np.zeros(5), np.cumsum(np.diff(ticks)[:, None] * marks, axis=0)))

    def total(at):
        z = np.clip(at, ticks[0], ticks[-1])
        i = np.minimum(ticks.searchsorted(z, side="right") - 1, len(ticks) - 2)
        return area[i] + (z - ticks[i])[..., None] * marks[i]

    return total


def decisions(x, q, cap, opts, policies):
    stage, penalty = opts.stages, opts.penalty
    actors = [
        (p, p.DecodeService(stage), users(x, opts.arrival, 256)) for p in policies
    ]
    ref = actors[0][2]

    def key(req):
        return True, req.arrival_seq * penalty - len(req.origin_input_ids)

    rep = snapshot(x, q, cap, opts.age)
    events = sorted((r[col], col, i) for i, r in enumerate(x) for col in (3, 4))
    ptr = 0
    left, right = x[:, 1].min() + 60, x[:, 1].max() - 60
    observed = (x[:, 6] > x[:, 3]) & (x[:, 6] >= left) & (x[:, 6] < right)
    for h in np.argsort(x[:, 6], kind="stable"):
        if not observed[h]:
            continue
        now = x[h, 6]
        while ptr < len(events) and events[ptr][0] < now:
            _, col, k = events[ptr]
            for p, s, r in actors:
                if col == 3:
                    s.bootstrap(r[k], rep[k])
                else:
                    s.checkpoint(r[k])
            ptr += 1
        other = np.flatnonzero((x[:, 3] < now) & (x[:, 6] > now + opts.margin))
        if not len(other) or min(key(ref[i]) for i in other) < key(ref[h]):
            continue
        ids = sorted([h, *other], key=lambda i: ref[i].arrival_seq)
        chosen = [choose(p, s, [r[i] for i in ids], key, penalty) for p, s, r in actors]
        assert all(
            0 <= key(ref[i])[1] - key(ref[h])[1] <= 4 * stage * penalty for i in chosen
        )
        # Transfer preference is restricted to a single peer.
        assert x[chosen[0], 0] == x[chosen[2], 0] and x[chosen[1], 0] == x[chosen[3], 0]
        assert (chosen[0] == chosen[1]) == (chosen[2] == chosen[3])
        yield [h, *chosen]


def score(tape, opts, policies):
    with np.load(tape) as z:
        x = z["x"]
        q = [z["q0"], z["q1"]]
    (cap,) = {int(g[:, 1].max()) for g in q}
    total = curve(q, cap, opts.age)
    picks = np.asarray(list(decisions(x, q, cap, opts, policies)), dtype=int)
    name = tape.name.split(".")[0]
    head, rep, adj, wire, both = picks.T
    seq = x[head, 6]
    for direct, old, new in [
        ("queue-LPF", head, rep),
        ("adjusted-LPF", head, adj),
        ("adjusted-queue", rep, adj),
        ("both-wire", wire, both),
        ("both-adjusted", adj, both),
        ("wire-queue", rep, wire),
    ]:
        hit = new != old
        a, b, t = old[hit], new[hit], seq[hit]
        paired = x[a, 0] != x[b, 0]
        assert np.all(paired) or not np.any(paired)
        nt = x[b, 6] - t
        ot = x[a, 6] - t
        # For a reversal we could promote the observed head again. In
        # either direction the original issue separation bounds one view.
        delay = np.abs(nt - ot)
        first = x[b, 5] - x[b, 6]
        check = x[b, 4] - x[b, 6]
        unique = np.zeros(len(t), bool)
        seen = set()
        for k, pair in enumerate(zip(a, b)):
            if not seen.intersection(pair):
                unique[k] = True
                seen.update(pair)
        # Separate non-repeated request pairs and a non-overlapping time
        # window ending at the next changed decision in this comparison.
        for tag, left, right in (
            ("early", 1, 5),
            ("main", 3, 8),
            ("unique", 3, 8),
            ("exclusive", 3, np.minimum(8, np.diff(t, append=t[-1:] + 8) + 3)),
            ("early-exclusive", 1, np.minimum(5, np.diff(t, append=t[-1:] + 4) + 1)),
            ("issue-gap", 1, np.minimum(8, delay)),
            ("after-check", check, np.minimum(check + 3, 8)),
            ("after-first", first, np.minimum(first + 3, 12)),
        ):
            valid = (unique if tag == "unique" else np.ones(len(t), bool)) & (
                np.asarray(right) > left
            )
            lo = t[valid] + (left if np.isscalar(left) else left[valid])
            hi = t[valid] + (right if np.isscalar(right) else right[valid])
            v = total(hi) - total(lo)
            sign = x[b[valid], 0] == 0
            assoc = [
                (v[:, i] * sign + v[:, j] * (~sign)).sum()
                for i, j in [(1, 2), (2, 1), (3, 4), (4, 3)]
            ]
            if not paired.any():
                assoc = [0.0] * 4
            token = first - (x[a, 5] - x[a, 6])
            issued = check - (x[a, 4] - x[a, 6])
            result = dict(
                run=name,
                cap=cap,
                comparison=direct,
                span=tag,
                eligible=len(head),
                changes=len(t),
                valid=valid.sum(),
                cross=paired.sum(),
                earlier=(token[valid] < 0).sum(),
                offered_delta=int((x[b[valid], 11] - x[a[valid], 11]).sum()),
            )
            vals = [
                (hi - lo).sum(),
                v[:, 0].sum(),
                *assoc,
                assoc[0] - assoc[1],
                assoc[2] - assoc[3],
                token[valid].sum(),
                issued[valid].sum(),
            ]
            result.update(
                {
                    k: round(float(value), 5)
                    for k, value in zip(
                        (
                            "elapsed",
                            "observed",
                            "toward",
                            "away",
                            "vacant_toward",
                            "vacant_away",
                            "net",
                            "net_vacant",
                            "service_delta",
                            "checkpoint_delta",
                        ),
                        vals,
                        strict=True,
                    )
                }
            )
            yield result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("parent", "arm", "wire", "both"):
        p.add_argument(k, type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--age", type=float, default=0.5)
    p.add_argument("--margin", type=float, default=0.05)
    p.add_argument("--arrival", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--stages", type=int, default=8)
    p.add_argument("--penalty", type=int, default=4096)
    a = p.parse_args()
    assert min(a.age, a.stages, a.penalty) > 0 and a.margin >= 0
    policies = [load(f) for f in (a.parent, a.arm, a.wire, a.both)]
    writer = None
    for file in a.paths:
        for r in score(file, a, policies):
            if not writer:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=list(r), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(r)
        sys.stdout.flush()
