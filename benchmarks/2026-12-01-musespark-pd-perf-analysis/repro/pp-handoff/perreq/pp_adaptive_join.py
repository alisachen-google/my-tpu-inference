"""Screen an automatic decode admission rule against LPF and a fixed goal.

Run inside the private analysis directory. Pass a trusted source checkout
and the same timed routes, stable cycles and physical cap as the source run.
Use --clocks and --scratch together for observed queue times. Otherwise
the two sensitivity cases are ordered, continuous supply and observed
first-token timestamps as releases. Neither simulates a full P/D system.
Use the same workload and timing model for every alternative. The policy
cannot read outputs or future releases. Only aggregate results are printed.
"""

import argparse
import ast
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from balance_replay30 import worker
from satmodel30 import fit, routed


def load(source):
    path = source / "python/sglang/srt/disaggregation/decode.py"
    names = {"_balanced_decode_joins", "_decode_join_target", "_DecodeJoinContext"}
    members = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
    ]
    assert {f.name for f in members} == names
    ns = dict(
        dataclass=dataclass,
        __name__=__name__,
        is_health_check_req=lambda _: False,
        decode_admission_key=lambda: True,
        envs=SimpleNamespace(
            SGLANG_DECODE_JOIN_TARGET_TOKENS_PER_REQUEST=SimpleNamespace(get=lambda: -1)
        ),
    )
    exec(compile(ast.Module(body=members, type_ignores=[]), str(path), "exec"), ns)
    return ns["_decode_join_target"], ns["_balanced_decode_joins"]


class Select:
    def __init__(self, ops):
        self.target, self.reorder = ops
        self.scheduler = SimpleNamespace()

    def __call__(self, waiting, running, slots, mode, limit):
        goal = self.target(self.scheduler, running, waiting) if mode == -1 else mode
        if goal <= 0:
            return waiting[:slots]
        return self.reorder(waiting, running, slots, goal, limit)


def simulate(cfg):
    helpers = load(cfg.source)
    timing = fit(np.load(cfg.data / (cfg.name + ".stable.npy")), cfg.cap, cfg.width)
    assert bool(cfg.clocks) == bool(cfg.scratch)
    omitted = []
    groups, _ = routed(cfg.name, cfg.events, omitted, timed_routes=True)
    exact = None
    missing = len(omitted)
    if cfg.clocks:
        from pp_decode_joins import joined

        selected = joined(cfg.name, cfg.clocks, cfg.events, cfg.scratch)
        exact = {}
        keys = {t.start for group in groups.values() for t in group}
        observed = defaultdict(list)
        for rank, event, turn, _, _ in selected.values():
            if turn.start not in keys:
                continue
            keys.remove(turn.start)
            observed[rank].append(turn)
            exact[id(turn)] = (event.arrival, event.queue)
        missing += len(keys)
        assert set(groups) == set(observed)
        groups = observed
        for g in groups.values():
            g.sort(key=lambda t: exact[id(t)][1])
    for window in [False] if exact else [True, False]:
        for limit in cfg.limits:
            cfg.bypasses = limit
            for mode in (0, cfg.fixed, -1):
                trials = [
                    worker(
                        g,
                        cfg,
                        timing,
                        Select(helpers),
                        mode,
                        window,
                        True,
                        observed=exact,
                    )
                    for g in groups.values()
                ]
                rates = [r for t in trials for r in t[0]]
                waits = [r for t in trials for r in t[7]]
                yield dict(
                    name=cfg.name,
                    release="queue" if exact else "continuous" if window else "first",
                    limit=limit,
                    mode=mode,
                    missing=missing,
                    n=sum(map(len, groups.values())),
                    p90=round(float(np.percentile(rates, 10)), 3),
                    elapsed=round(max(t[1] for t in trials), 3),
                    wait90=round(float(np.percentile(waits, 90)), 3) if waits else None,
                    wait99=round(float(np.percentile(waits, 99)), 3) if waits else None,
                    outside_pct=round(
                        sum(t[3] for t in trials) / sum(t[1] for t in trials) * 100, 3
                    ),
                    joins=sum(t[4] for t in trials),
                    opportunities=sum(t[5] for t in trials),
                    changed=sum(t[6] for t in trials),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("events", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("name")
    parser.add_argument("cap", type=int)
    parser.add_argument("--clocks", type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--al", type=float, default=4.05)
    parser.add_argument("--fixed", type=int, default=196608)
    parser.add_argument("--width", type=int, default=131072)
    parser.add_argument("--limits", type=int, nargs="+", default=[1, 2, 4, 5])
    parser.add_argument("--penalty", type=int, default=4096)
    args = parser.parse_args()
    assert min(args.limits) > 0 and args.fixed > 0
    for row in simulate(args):
        print(json.dumps(row), flush=True)
