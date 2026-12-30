"""Screen a bounded wait in the decoder admission policy on a fixed trace.

Input is a single private experiment, its assigned requests and its device
cycles from stable30. One ordinary admission opportunity per decoder step
is assumed. The same order, inputs, release proxy and fitted service model
are held fixed across all policies. This replay makes no TPU timing claims.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from satmodel30 import fit, routed, saturated

COUNTS = Counter()
SINK = None


def capture_decision(
    current, before, rows, chosen, mode, cap, floor, limit, relief, bypass
):
    if cap <= len(current) or not before:
        return
    cfg = {
        "cap": cap,
        "budget": limit,
        "floor": floor,
        "idle_passes": relief,
        "bypasses": bypass,
    }
    idx = {row[0]: i for i, row in enumerate(rows)}
    expected = [idx[row[0]] for row in chosen]
    counters = [
        [0 if i in expected and relief else row[3], row[4]]
        for i, row in enumerate(rows)
    ]
    state = [current, before, expected, counters, mode, cfg]
    COUNTS[mode] += 1
    if COUNTS[mode] <= 100 and len(before) <= 20:
        SINK.write(json.dumps(state) + "\n")


def worker(turns, curves, cap, floor, limit, al, relief, bypass, ready, longest):
    # Entries are (index, prompt, order, idle pass count, overtakes).
    order = {id(t): i for i, t in enumerate(sorted(turns, key=lambda t: t.start))}
    sequence = [[i, t.prompt, order[id(t)], 0, 0] for i, t in enumerate(turns)]
    times = [t.start + t.ttft for t in turns]
    times = [v - times[0] for v in times]
    assert times == sorted(times)
    now = exposure = vacant = out = 0.0
    pos = overrides = 0
    live, pending, rates, waits = [], [], [], []
    while live or pending or pos < len(sequence):
        if not live and not pending and ready:
            now = max(now, times[pos])
        seats = cap - len(live)
        while pos < len(sequence):
            if ready:
                if times[pos] > now + 1e-9:
                    break
            elif len(pending) >= seats + 5:
                break
            pending.append(sequence[pos])
            pos += 1
        if pending and longest and seats:
            pending.sort(key=lambda q: q[2] * 4096 - q[1])
        if SINK and seats and pending:
            before = [[r[1], r[3], r[4]] for r in pending]
            check = True
            override = False
        else:
            check = False
        total = sum(z[0] for z in live)
        chosen = []
        first = None
        skipped = []
        for row in pending:
            if len(chosen) >= seats:
                break
            charge = row[1]
            if (
                limit > 0
                and len(live) + len(chosen) >= floor
                and charge + total > limit
            ):
                if not chosen and first is None:
                    first = row
                if relief and first is row and row[3] >= relief:
                    overrides += 1
                    override = True
                else:
                    if len(skipped) >= bypass:
                        break
                    seats = min(seats, len(chosen) + bypass - row[4])
                    skipped.append((row, len(chosen)))
                    continue
            total += charge
            chosen.append(row)
        for row, k in skipped:
            row[4] += len(chosen) - k
            assert row[4] <= bypass
        if check:
            mode = (
                "relief"
                if override
                else "backfill"
                if chosen and skipped and chosen[0] is not pending[0]
                else "fit"
                if chosen
                else "counted"
                if relief
                else "wait"
            )
            if first is not None and not chosen and relief:
                first[3] += 1
            capture_decision(
                [r[0] for r in live],
                before,
                pending,
                chosen,
                mode,
                cap,
                floor,
                limit,
                relief,
                bypass,
            )
            if first is not None and not chosen and relief:
                first[3] -= 1
        for row in chosen:
            pending.remove(row)
            turn = turns[row[0]]
            work = max(1, turn.output - 1)
            live.append([turn.prompt, work, now, work, turn.rate > 0])
            if ready:
                waits.append(now - times[row[0]])
        n = len(live)
        assert 0 < n <= cap
        # Advance to the first of a completion, a ready arrival or a
        # newly earned admission. Blocked users accrue one pass per cycle.
        base, slope, lo, hi = curves[n]
        ms = base + slope * total / 1e6
        step = ms / 1000
        cycles = min(r[1] for r in live) / al
        if n < cap:
            if ready and pos < len(sequence):
                cycles = min(cycles, max(1, np.ceil((times[pos] - now) / step)))
            if first is not None and not chosen and relief:
                cycles = min(cycles, relief - first[3])
            elif pending and chosen:
                cycles = min(cycles, 1)
        assert cycles > 0
        if first is not None and not chosen and relief:
            first[3] += int(np.ceil(cycles - 1e-10))
        dt = cycles * step
        now += dt
        if pending:
            vacant += dt * (cap - n)
        exposure += n * dt
        if not lo <= total / 1e6 <= hi:
            out += dt
        remaining = []
        for row in live:
            row[1] -= cycles * al
            if row[1] > 1e-6:
                remaining.append(row)
            elif row[-1]:
                rates.append(row[3] / (now - row[2]))
        live = remaining
    assert len(rates) == sum(t.rate > 0 for t in turns)
    if not longest and not ready and not relief and not bypass:
        a, span, _, _ = saturated(turns, curves, cap, floor, limit, 0, al)
        np.testing.assert_allclose(a, rates, rtol=1e-5)
        assert abs(span - now) < 1e-5
    return now, exposure, rates, overrides, vacant, out, waits


def run(args):
    groups, _ = routed(args.name, args.events, [])
    curves = fit(np.load(args.cycles / (args.name + ".stable.npy")), args.cap)
    tokens = sum(t.total for g in groups.values() for t in g)
    for ready in (False, True):
        for longest in (False, True):
            for limit, bypass, relief in [(0, 0, 0), (args.limit, 0, 0)] + [
                (args.limit, args.bypass, r) for r in args.passes
            ]:
                runs = [
                    worker(
                        g,
                        curves,
                        args.cap,
                        args.floor,
                        limit,
                        args.al,
                        relief,
                        bypass,
                        ready,
                        longest,
                    )
                    for g in groups.values()
                ]
                span = max(w[0] for w in runs)
                active = sum(w[0] for w in runs)
                speed = np.quantile([s for w in runs for s in w[2]], 0.1)
                waits = [t for w in runs for t in w[6]]
                print(
                    json.dumps(
                        {
                            "name": args.name,
                            "feed": "observed" if ready else "saturated",
                            "order": "lpf" if longest else "fifo",
                            "limit": limit,
                            "bypass": bypass,
                            "passes": relief,
                            "p90": round(speed, 2),
                            "tpc": round(tokens / span / (4 * (1 + len(groups))), 2),
                            "running": round(sum(w[1] for w in runs) / active, 4),
                            "override": sum(w[3] for w in runs),
                            "vacant": round(
                                sum(w[4] for w in runs) / active / args.cap, 5
                            ),
                            "extrapolated": round(sum(w[5] for w in runs) / active, 4),
                            "wait90": round(np.quantile(waits, 0.9), 4)
                            if waits
                            else None,
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("events", type=Path)
    p.add_argument("cycles", type=Path)
    p.add_argument("cap", type=int)
    p.add_argument("floor", type=int)
    p.add_argument("limit", type=int)
    p.add_argument("--bypass", type=int, default=5)
    p.add_argument("--al", type=float, default=4.05)
    p.add_argument("--passes", nargs="+", type=int, default=[0, 4, 16, 64, 128])
    p.add_argument("--samples", type=Path)
    cfg = p.parse_args()
    if cfg.samples:
        with cfg.samples.open("x") as SINK:
            run(cfg)
    else:
        run(cfg)
