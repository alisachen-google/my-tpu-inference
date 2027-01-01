"""Additional bootstrap touches between the existing full waiting-queue passes.

No change to the request order. All candidates consult only known resident
queues. Run with the baseline scheduler, independently of a production patch.
"""

import argparse
import csv
import sys
from pathlib import Path

import torch
from pp_logical_paths import PAGE, WIDTH, paths

from pp_touch_index import arrange, trace, verify
from pp_touch_replay import Refresh, h, pools, sched


def additional(mode, b, prior, call, interval):
    if mode == "none" or call % interval == 0:
        return []
    if mode == "new":
        return [j for j in b if j not in prior]
    if mode == "oldest":
        return b[:1]
    if mode == "latest":
        return b[-1:]
    if mode == "round":
        return b[call % len(b) : call % len(b) + 1] if b else []
    if mode == "each8":
        return b if call % 8 == 0 else []
    if mode == "part8":
        return b[call % 8 :: 8]
    if mode == "part16":
        return b[call % 16 :: 16]
    if mode == "part32":
        return b[call % 32 :: 32]
    raise ValueError(mode)


class Extra(Refresh):
    def __init__(self, sets, keep, mode, phase):
        super().__init__(sets, keep, "lru", phase, True)
        self.mode = mode
        self.prior = set()
        self.extra = 0

    def __call__(self, seq, cache):
        before = self.runner._waiting_prefix_refresh_calls
        for w, b in self.sets.get(seq, ()):
            exposed = b[: sched.envs.SGLANG_WAITING_PREFIX_REFRESH_BOOTSTRAP_MAX.get()]
            subset = additional(
                self.mode,
                exposed,
                self.prior,
                before,
                sched.WAITING_PREFIX_REFRESH_INTERVAL,
            )
            assert len(set(subset)) == len(subset) and set(subset).issubset(exposed)
            for j in reversed(subset):
                sched.touch_waiting_prefix(self.keys[j], cache)
            self.extra += len(subset)
            self.prior = set(exposed)
            self.sets[seq] = [(w, b)]
            super().__call__(seq, cache)
            before += 1
            assert self.runner._waiting_prefix_refresh_calls == before


def main():
    ap = argparse.ArgumentParser()
    for k in ("source", "stages", "mass", "clients"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--device", type=int, required=True)
    ap.add_argument("--ratio", type=int, default=48)
    ap.add_argument("--phase", type=int, default=0)
    ap.add_argument(
        "--plans",
        nargs="+",
        default=[
            "none",
            "new",
            "oldest",
            "latest",
            "round",
            "part16",
            "part8",
            "each8",
        ],
    )
    ap.add_argument("--mode", default="native")
    a = ap.parse_args()
    torch.set_num_threads(1)
    h.copy_ahead_module.install(cache_cls=h.UnifiedRadixCache)
    name = a.source.stem
    y, t, s = trace(a.stages, a.mass, a.clients, name)
    verify(a.source, y)
    raw = list(paths(a.source, "arrival"))
    data, keep, sets = arrange(raw, y, t, s, "route", 4096)
    cap = pools(a.device, 419840, a.ratio)
    limits = tuple(k // PAGE * WIDTH for k in (*cap, 10937600, 1562624))
    out = None
    for mode in a.plans:
        candidate = Extra(sets.copy(), keep, mode, a.phase)
        row = candidate.simulate(data, limits, a.mode)
        assert row.pop("extra") == candidate.extra, (
            "use a parent without arrival refresh"
        )
        result = dict(
            name=name,
            ratio=a.ratio,
            phase=a.phase,
            plan=mode,
            extra=candidate.extra,
            **row,
        )
        if out is None:
            out = csv.DictWriter(
                sys.stdout, fieldnames=list(result), lineterminator="\n"
            )
            out.writeheader()
        out.writerow(result)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
