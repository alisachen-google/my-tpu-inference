"""Test candidates under alternative approximations of availability.

Decisions only use active lengths, the currently eligible part of the queue
and their existing admission order. Release times are exogenous proxies.
Snapshot imputation is *not* an observation of FIFO or admission eligibility.
It assigns the reported waiting count to the next client first tokens,
subject to first PP checkpoint and request start lower bounds. This is a
sensitivity case only. Use pp_adaptive_join on actual decode admission traces.
"""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from balance_replay30 import worker
from pp_adaptive_join import Select, load
from target_mix import Turn


def available(x, q, phase, policy):
    first = x[:, 0] + x[:, 1]
    t0 = np.nan_to_num(phase[:, 1], nan=np.inf)
    lower = np.minimum(first, np.maximum(t0, x[:, 0]))
    assert np.all(np.diff(first) >= 0)
    if policy in ("first", "continuous"):
        return first
    if policy == "admit":
        return lower
    if policy != "snapshot":
        raise ValueError(policy)
    assert np.all(q[:, -1] >= 0) and np.all(q[:, -1] == q[:, -1].astype(int))
    # At the next first token we have at least that many streams released.
    # A snapshot can also raise that bound. Missing snapshots never make
    # a client available beyond its first token.
    count = np.searchsorted(first, q[:, 0], side="right")
    end = np.maximum.accumulate(count + q[:, -1].astype(int))
    i = np.searchsorted(end, np.arange(1, len(first) + 1))
    return np.maximum(lower, np.minimum(first, np.r_[q[:, 0], np.inf][i]))


class Candidate:
    def __init__(self, policy):
        self.policy = policy
        self.mass = 0
        self.n = 0
        self.time_tokens = 0
        self.time_rows = 0
        self.previous_tokens = 0
        self.previous_rows = 0
        self.last_n = 0
        self.last_total = 0

    def progress(self, n, tokens, step):
        self.time_tokens += step * tokens
        self.time_rows += step * n
        self.previous_tokens += step * self.last_total
        self.previous_rows += step * self.last_n

    def __call__(self, waiting, running, slots, mode, limit):
        if not running:
            return waiting[:slots]
        pending = waiting[:]
        lengths = [len(x.origin_input_ids) for x in running]
        total = sum(lengths)
        self.n += len(lengths)
        self.mass += sum(v * v for v in lengths) if self.policy == "rms" else total
        avg = (
            math.isqrt(self.mass // self.n)
            if self.policy == "rms"
            else self.mass // self.n
        )
        if self.policy == "steps" and self.time_rows:
            avg = self.time_tokens // self.time_rows
        if self.policy == "prior" and self.previous_rows:
            avg = self.previous_tokens // self.previous_rows
        out = []
        for i in range(slots):
            n = len(running) + i
            valid = 1
            while (
                valid < min(len(pending), limit + 1)
                and pending[valid - 1].decode_join_bypasses < limit
            ):
                valid += 1
            c = [len(x.origin_input_ids) for x in pending[:valid]]
            goal = avg
            if self.policy == "local":
                goal = (total + sum(c)) // (n + len(c))
            elif self.policy == "queue":
                goal = sum(c) // len(c)
            elif self.policy == "blend":
                goal = (avg + sum(c) // len(c)) // 2
            elif self.policy == "max":
                goal = max(avg, sum(c) // len(c))
            elif self.policy == "mix":
                goal = (avg + (total + sum(c)) // (n + len(c))) // 2
            elif self.policy == "scaled":
                goal = avg * 5 // 4
            want = goal * (n + 1) - total
            if self.policy == "edge":
                want = max(c) if total < avg * n else min(c)
            elif self.policy == "extreme":
                want = max(c) if total * len(c) < sum(c) * n else min(c)
            if self.policy == "preserve":
                j = min(range(valid), key=lambda j: max(0, c[j] - want))
            else:
                j = min(range(valid), key=lambda j: abs(c[j] - want))
            for k in range(j):
                pending[k].decode_join_bypasses += 1
            out.append(pending.pop(j))
            total += c[j]
        self.last_total = total
        self.last_n = len(running) + slots
        return out


def read(base, ph, release):
    workers = []
    for d in base["rank"]:
        tag = "d%d" % d
        x = base[tag]
        phase = ph[tag]
        q = base["q%d" % d]
        times = available(x, q, phase, release)
        seq = np.argsort(times, kind="stable")
        turns = [
            Turn(
                float(x[i, 0]),
                0,
                int(x[i, 2]),
                int(x[i, 3]),
                0,
                float(x[i, 1]),
                float(x[i, 4]),
                0,
            )
            for i in seq
        ]
        known = None
        if release in ("snapshot", "admit"):
            incoming = np.where(np.isnan(phase[:, 0]), x[:, 0], phase[:, 0])
            order = np.argsort(np.argsort(incoming, kind="stable"), kind="stable")
            known = {
                id(t): (int(order[j]), float(times[j]))
                for j, t in zip(seq, turns, strict=True)
            }
        workers.append((turns, known))
    return workers


def evaluate(path, helpers, cfg):
    base = np.load(path, allow_pickle=False)
    name = path.name.split(".")[0]
    ph = np.load(path.with_name(name + ".phase.npz"), allow_pickle=False)
    timing = {i: tuple(float(x) for x in line) for i, line in enumerate(base["fit"], 1)}
    args = SimpleNamespace(cap=len(timing), penalty=4096, al=cfg.al)
    for release in cfg.release:
        workers = read(base, ph, release)
        for limit in cfg.limits:
            args.bypasses = limit
            for policy in cfg.policy:
                target = {"lpf": 0, "fixed": 196608, "live": -1}.get(policy, 1)
                trials = []
                for rows, known in workers:
                    select = Select(helpers) if target != 1 else Candidate(policy)
                    trials.append(
                        worker(
                            rows,
                            args,
                            timing,
                            select,
                            target,
                            release == "continuous",
                            True,
                            observed=known,
                            clamp=cfg.clamp,
                            progress=getattr(select, "progress", None),
                        )
                    )
                rates = [r for t in trials for r in t[0]]
                waits = [r for t in trials for r in t[7]]
                elapsed = max(t[1] for t in trials)
                yield dict(
                    name=name,
                    cap=args.cap,
                    release=release,
                    limit=limit,
                    policy=policy,
                    n=sum(len(t) for t, k in workers),
                    missing=int(base["omitted"]),
                    p90=round(float(np.percentile(rates, 10)), 3),
                    elapsed=round(elapsed, 3),
                    wait90=round(float(np.percentile(waits, 90)), 3) if waits else None,
                    wait99=round(float(np.percentile(waits, 99)), 3) if waits else None,
                    outside=round(
                        100 * sum(t[3] for t in trials) / sum(t[1] for t in trials), 3
                    ),
                    joins=sum(t[4] for t in trials),
                    opp=sum(t[5] for t in trials),
                    changed=sum(t[6] for t in trials),
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--al", type=float, default=4.05)
    p.add_argument("--limits", type=int, nargs="+", default=[5])
    p.add_argument(
        "--release", nargs="+", default=["continuous", "first", "snapshot", "admit"]
    )
    modes = "lpf fixed live local queue blend max mix scaled rms edge extreme preserve prior steps".split()
    p.add_argument("--policy", nargs="+", choices=modes, default=modes)
    p.add_argument("--clamp", action="store_true")
    cfg = p.parse_args()
    helpers = load(cfg.source)
    for path in cfg.paths:
        for record in evaluate(path, helpers, cfg):
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
