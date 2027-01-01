"""Locate earlier continuation passes that a restored prefix might join.

Only a counterfactual screen. Treat the later hit as available earlier and
the original continuing row as fixed. Never substitute the diagnostic FULL
length for a validated window. D gauge times and PP0 launch are on host
clocks. Selection, free KV, other requests and stage placement can change.
"""

from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
import csv
import sys
import numpy as np
from pp_prefill_demand import queue
from pp_room_phases import events
from sglang_tpu.pp_chunks import StepCostModel


def loaded(n, z, source, obs, diag):
    x, a = z["x"], z["ages"]
    h = a[:, 0] >= 0
    who = {
        (
            r["admit"][0],
            int(r["admit"][2]["prompt"]),
            int(r["admit"][2]["device"]) + int(r["admit"][2]["host"]),
        ): r["bootstrap"][2]
        for r in obs.values()
        if r.get("admit") and r.get("bootstrap")
    }
    boot_device = np.zeros(len(a)) - 1
    for j in np.flatnonzero(h):
        k = (x[j, 4], int(x[j, 7]), int(x[j, 9] + x[j, 10]))
        rec = who[k]
        boot_device[j] = int(rec["device"])
        assert boot_device[j] + int(rec["host"]) == a[j, 6]
    hit = x[:, 9] + x[:, 10]
    tail = x[:, 7] - hit
    stable = (
        h & (x[:, 9] > 0) & (x[:, 10] == a[:, 6]) & (x[:, 10] > 0) & (boot_device == 0)
    )
    short = tail < 4096
    table = {
        (i, p, orig): (w, full, prom, load, need)
        for i, w, orig, full, prom, load, p, need in diag
    }
    anchors = covered = same = 0
    for j in np.flatnonzero(stable & ~short):
        key = int(a[j, 0]), int(hit[j]), int(x[j, 7])
        if key in table:
            _, _, prom, load, need = table[key]
            assert need == tail[j]
            anchors += 1
            covered += int(load > prom)
            same += int(load == hit[j] and prom == a[j, 6])
    waits = a[:, 2] - x[:, 3]
    print(
        n,
        "anchors",
        anchors,
        covered,
        same,
        "short",
        int(np.sum(stable & short)),
        file=sys.stderr,
    )
    for kind, mask in (
        ("all", h),
        ("window", stable),
        ("short", h & short),
        ("short-window", stable & short),
    ):
        for lo in (0, 0.25, 1, 5):
            m = mask & (waits >= lo)
            yield dict(
                run=n,
                kind=kind,
                lower=lo,
                requests=m.sum(),
                long_before=int((a[m, 6] + 4096 <= x[m, 7]).sum()),
                hits_up=int((hit[m] > a[m, 6]).sum()),
                hits_down=int((hit[m] < a[m, 6]).sum()),
                changes=int((hit[m] - a[m, 6]).sum()),
                wait=round(waits[m].sum(), 4),
                matched=anchors if kind == "window" and lo == 0 else "",
                loaded=covered if kind == "window" and lo == 0 else "",
                exact=same if kind == "window" and lo == 0 else "",
            )
    source["candidate"] = stable & short


def check(n, z, rows, mask, samples=None, moves=None):
    x, a = z["x"], z["ages"]
    q = [z["q0"], z["q1"]]
    (cap,) = {int(g[:, 1].max()) for g in q}
    batches, owners = rows["x"], rows["owners"]
    day = int(x[0, 1] // 86400) * 86400
    stamps = day + batches[:, 0]
    assert np.all(np.diff(stamps) >= 0)
    states = [queue(g, stamps, 0.5) for g in q]
    buckets = list(range(1024, 8193, 1024))
    cost = StepCostModel(
        buckets,
        dict(zip(buckets, rows["ladder"])),
        float(rows["slope"]),
        300.0,
        1024,
        (327932, 64, 512),
        True,
    )
    block = defaultdict(list)
    last = Counter()
    for i, p, w, j in owners.tolist():
        if j:
            block[j].append(i)
            last[j] = max(last[j], p + w)
    # Internal one-row continuations guarantee no new request has already
    # spent that step's row budget. Require the previous and next chunk.
    passages = {}
    for i, p, w, j in owners.tolist():
        if j <= 0 or batches[i, 1] != 1 or w <= 1024 or w % 1024:
            continue
        if not (i - 1 in block[j] and i + 1 in block[j]):
            continue
        if w != batches[i, 2]:
            continue
        top = last[j] - p
        if top <= w:
            continue
        limits = [
            lim
            for lim in buckets
            if lim >= batches[i, 9] and cost.chunk(p, top, 0, 0.0, 0.0, lim, 0) == w
        ]
        if not limits:
            continue
        passages[i] = (p, w, top, limits)
    print(n, "solo continuation passes", len(passages), file=sys.stderr)

    def allowed(p, w, prefix, work, limit):
        if w + (-(-work // 256) * 256) > 8192:
            return False
        return (
            cost.chunk(prefix, work, w, w * p, w * w, limit, cost.pairs(w, p)) >= work
        )

    for lag in (0.05, 0.25, 0.5):
        tally = {}
        busy = {}
        # First feasible pass per candidate. Also limit a pass to one
        # candidate in earliest observed launch order.
        for tag in ("strict", "loose", "top", "certain", "spare", "bounded"):
            for exposure in ("all", "empty"):
                for single in (0, 1):
                    k = tag, exposure, single
                    tally[k] = Counter()
                    busy[k] = set()
        for h in np.argsort(a[:, 0]):
            if not mask[h]:
                continue
            prefix = int(x[h, 9] + x[h, 10])
            work = int(x[h, 7]) - prefix
            prev = int(a[h, 6])
            previous_work = int(x[h, 7]) - prev
            assert 0 < work < 4096
            seen, (run, _, tr, ready) = states[int(x[h, 0])]
            lo = stamps.searchsorted(x[h, 3] + lag)
            hi = stamps.searchsorted(a[h, 2] - lag)
            picked = set()
            for i in range(lo, hi):
                if i not in passages:
                    continue
                p, w, remaining, limits = passages[i]
                if work >= remaining:
                    continue
                for tag, limit in (
                    ("strict", limits[0]),
                    ("loose", limits[-1]),
                    ("top", 8192),
                    ("certain", 8192),
                    ("spare", 8192),
                    ("bounded", 8192),
                ):
                    if tag in ("certain", "spare", "bounded"):
                        # A continuation with >=8 full steps left saturates
                        # pending_step_limit by itself. The observed step still
                        # has to match a prediction at that cap.
                        if remaining < 8 * 8192 or 8192 not in limits:
                            continue
                    if previous_work < remaining and allowed(
                        p, 1024, prev, previous_work, limit
                    ):
                        continue
                    if not allowed(p, 1024, prefix, work, limit):
                        continue
                    chunk = max(
                        j
                        for j in range(1024, w + 1, 1024)
                        if allowed(p, j, prefix, work, limit)
                    )
                    if tag == "spare" and chunk != w:
                        continue
                    if tag == "bounded" and chunk + cost.granularity < w:
                        continue
                    vacant = bool(
                        seen[i] and run[i] < cap and tr[i] > 0 and ready[i] == 0
                    )
                    for ex in ["all", "empty"] if vacant else ["all"]:
                        for single in (0, 1):
                            k = tag, ex, single
                            if k in picked or (single and i in busy[k]):
                                continue
                            picked.add(k)
                            busy[k].add(i)
                            if (
                                samples is not None
                                and lag == 0.25
                                and single
                                and tag
                                in ("strict", "loose", "certain", "spare", "bounded")
                            ):
                                samples.writerow(
                                    [
                                        n,
                                        tag,
                                        ex,
                                        p,
                                        w,
                                        remaining,
                                        chunk,
                                        limit,
                                        prev,
                                        prefix,
                                        work,
                                        float(rows["slope"]),
                                        *rows["ladder"],
                                    ]
                                )
                            if (
                                moves is not None
                                and lag == 0.25
                                and single
                                and tag != "top"
                            ):
                                moves[tag, ex].append((i, h))
                            tally[k].update(
                                changes=1,
                                earlier=float(a[h, 2] - stamps[i]),
                                solo=int(a[h, 0] == a[h, 1]),
                                work=work,
                                shift=w - chunk,
                                full=int(w == chunk),
                                empty=int(vacant),
                                conservative=int(
                                    prefix >= x[h, 7] - 4096 and previous_work >= 4096
                                ),
                                previous=int(previous_work),
                                unchanged=int(chunk + work <= w),
                            )
        for (tag, ex, single), v in tally.items():
            yield dict(
                run=n,
                lag=lag,
                limit=tag,
                scope=ex,
                unique=single,
                candidates=int(mask.sum()),
                steps=len(passages),
                **{
                    k: round(v[k], 5)
                    for k in (
                        "changes",
                        "earlier",
                        "solo",
                        "work",
                        "shift",
                        "full",
                        "empty",
                        "conservative",
                        "previous",
                        "unchanged",
                    )
                },
            )


if __name__ == "__main__":
    base, demand, clocks, diag, out = map(Path, sys.argv[1:6])
    with (
        (out / "bounds.csv").open("w") as handle,
        (out / "anchors.csv").open("w") as file,
        (
            (out / "cases.csv").open("w")
            if "--cases" in sys.argv[6:]
            else nullcontext()
        ) as handle2,
    ):
        # Per-case numeric shapes for a CPU check. Keep only in the
        # private, deidentified scratch area, outside the report tree.
        samples = csv.writer(handle2, lineterminator="\n") if handle2 else None
        a = b = None
        for f in sorted(demand.glob("*.ext.npz")):
            name = f.name.split(".")[0]
            z = dict(np.load(f))
            marks = events(clocks / (name + ".cri"))
            rows = dict(np.load(base / (name + ".rows.npz")))
            info = {}
            for r in loaded(name, z, info, marks, np.load(diag / (name + ".diag.npy"))):
                if not a:
                    a = csv.DictWriter(file, fieldnames=list(r), lineterminator="\n")
                    a.writeheader()
                a.writerow(r)
            for item in check(name, z, rows, info["candidate"], samples):
                if not b:
                    b = csv.DictWriter(
                        handle, fieldnames=list(item), lineterminator="\n"
                    )
                    b.writeheader()
                b.writerow(item)
