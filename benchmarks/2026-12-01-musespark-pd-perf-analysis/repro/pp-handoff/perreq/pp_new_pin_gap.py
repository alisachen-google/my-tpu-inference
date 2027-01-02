"""Check a two-worker first-pin filter with the real MiniLB policy on fixed clocks.

Requires the private pp_feedback_index, pp_feedback_active and TP0 queue
files from the routing analysis. The queue is a proxy for the router poll.
Use no preallocation backlog as a conservative proxy for prealloc_ready=0.
Only aggregate counts are emitted. Neither queue clocks nor available KV are
recomputed after assignment changes.
"""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from pp_feedback_route import Charge, Config, module, replay


def sample(queue, stamps):
    tables = []
    valid = []
    for j in (0, 1):
        q = queue[queue[:, 0] == j]
        assert len(q) and np.all(np.diff(q[:, 1]) >= 0)
        idx = np.searchsorted(q[:, 1], stamps, side="left") - 1
        valid.append((idx >= 0) & (stamps - q[idx, 1] <= 500000))
        tables.append(q[idx])
    return np.stack(tables, axis=1), valid[0] & valid[1]


def opportunities(n, events, holds, queue):
    e = events[events[:, -1] >= 0]
    i = e[:, -1].astype(int)
    row = np.arange(len(i))
    dest = e[:, 2].astype(int)
    q, ok = sample(queue, e[:, 0] * 1000)
    cur, peer = q[row, dest], q[row, 1 - dest]
    load = e[row, 5 + dest]
    alt = e[row, 6 - dest]
    # Established default resident-KV soft spill thresholds. Actual hard
    # guardrails and the outstanding-dispatch fence are checked online.
    spill = (alt >= 1e6) & (alt > load * 1.25) & (alt - load >= 5e5)
    cold = e[:, 3] < 0
    gap = (
        ok
        & cold
        & ~spill
        & (cur[:, 7] > 0)
        & (peer[:, 7] == 0)
        & (peer[:, 2] < cur[:, 2])
    )
    available = gap & (peer[:, 4] == 0)
    # For diagnostics only, observe the gap 1s before the first token
    # and allow a full row for the request itself. Never use for routing.
    later, paired = sample(queue, holds[i, 1] * 1000 - 1000000)
    a, b = later[row, dest], later[row, 1 - dest]
    still = a[:, 2] + a[:, 7] > 1 + b[:, 2] + b[:, 7]
    elapsed = holds[i, 1] - e[:, 0]
    check = gap & paired & (elapsed >= 1000)
    return dict(
        name=n,
        turns=len(i),
        observed=ok.sum(),
        new=cold.sum(),
        near=gap.sum(),
        spare=available.sum(),
        follow_up=check.sum(),
        still_heavier=(check & still).sum(),
    )


def adapter(lib, enabled, samples, known):
    class Loads(lib.EngineLoads):
        def __init__(self, **kw):
            super().__init__(prefer_ready_gap=enabled, **kw)
            self.index = -1

        def get(self, url, metric):
            if url in ("a", "b") and metric == "num_running_reqs":
                return samples[self.index, int(url == "b"), 2]
            return super().get(url, metric)

    class Policy(lib.SessionAffinityPolicy):
        def select(self, **kw):
            loads = self.loads
            loads.index += 1
            k = loads.index
            for j, url in enumerate(("a", "b")):
                loads._ready.pop(url, None)
                if known[k]:
                    r = samples[k, j]
                    loads._ready[url] = (loads.clock() + 0.5, int(r[7]), int(r[4]))
            return super().select(**kw)

    return SimpleNamespace(
        **{**vars(lib), "EngineLoads": Loads, "SessionAffinityPolicy": Policy}
    )


def scenarios(lib, n, events, holds, queue):
    events = events.copy()
    events[:, 4] = np.round(events[:, 4] * 0.955)
    time = events[:, 0].astype(np.int64)
    prof = events[:, -1] >= 0
    for period, phase in [(0, 0), (500, 0), (500, 250), (250, 0)]:
        tick = time - ((time - time[0] + phase) % period if period else 0)
        samples, ok = sample(queue, tick * 1000)
        ok &= prof
        args = dict(poll=period, phase=phase)
        off = adapter(lib, False, samples, ok)
        ctrl, _, _ = replay(off, events, Config(), **args)
        on = adapter(lib, True, samples, ok)
        change = Charge(holds, 1.0, 250)
        enabled, picks, scores = replay(
            on, events, Config(), control=ctrl, charge=change, **args
        )
        j = np.arange(len(picks))
        assert np.all((picks[:, 1] < 0) == (events[:, 3] < 0))
        chosen = picks[:, 0]
        redirect = (
            (scores[j, chosen] > scores.min(axis=1) + 1) & prof & (picks[:, 1] < 0)
        )
        moves = (chosen != events[:, 2]) & prof
        index = events[prof, -1].astype(int)
        sec = (holds[index, 2] - holds[index, 1]) / 1000

        def heavier(d):
            return round(max(np.bincount(d[prof].astype(int), weights=sec)), 4)

        yield dict(
            name=n,
            period_ms=period,
            phase_ms=phase,
            turns=prof.sum(),
            monitored=ok.sum(),
            redirects=redirect.sum(),
            changed=moves.sum(),
            new_changed=(moves & (picks[:, 1] < 0)).sum(),
            old_spills=((events[:, 3] > 0) & prof).sum(),
            new_spills=((picks[:, 1] > 0) & prof).sum(),
            base_heavier_s=heavier(events[:, 2]),
            test_heavier_s=heavier(chosen),
            clipped=change.clips,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["policy", "folder", "queues", "out"]:
        p.add_argument(key, type=Path)
    p.add_argument("names", nargs="+")
    a = p.parse_args()
    lib = module(a.policy)
    obs = []
    res = []
    for n in a.names:
        inputs = (
            n,
            np.load(a.folder / (n + ".route.npy")),
            np.load(a.folder / (n + ".holds.npy")),
            np.loadtxt(a.queues / (n + ".qq"), dtype=np.int64),
        )
        obs.append(opportunities(*inputs))
        res.extend(scenarios(lib, *inputs))
    for name, rows in [("opportunities", obs), ("replay", res)]:
        with (a.out / (name + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
