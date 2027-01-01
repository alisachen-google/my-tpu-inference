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


def select(mode, w, b, prior_w, prior_b, index):
    previous = prior_w | prior_b
    wb = [j for j in w if j not in prior_w]
    bb = [j for j in b if j not in prior_b]
    if mode == "first":
        return [], bb
    if mode == "ready":
        return wb, bb
    if mode == "union":
        return [j for j in wb if j not in previous], bb
    if mode == "last-ready":
        return [j for j in wb if j in prior_b], bb
    if mode == "ready-only":
        return wb, []
    if mode == "head":
        return w[:1], bb
    if mode == "first8":
        return w if not index % 8 else wb, b if not index % 8 else bb
    if mode == "step8":
        return wb, [j for j in b if j in bb or j % 8 == index % 8]
    if mode == "step16":
        return wb, [j for j in b if j in bb or j % 16 == index % 16]
    if mode == "new-half":
        return [j for j in wb if j not in prior_b], [
            j for j in bb if j in b[: max(1, len(b) // 2)]
        ]
    if mode == "allready":
        return w, bb
    raise ValueError(mode)


class Extra(Refresh):
    def __init__(self, sets, keep, mode, phase):
        super().__init__(sets, keep, "lru", phase, True)
        self.mode = mode
        self.prior = set()
        self.prior_w = set()
        self.extra = 0

    def __call__(self, seq, cache):
        before = self.runner._waiting_prefix_refresh_calls
        for w, b in self.sets.get(seq, ()):
            exposed = b[: sched.envs.SGLANG_WAITING_PREFIX_REFRESH_BOOTSTRAP_MAX.get()]
            waiting = w[: sched.WAITING_QUEUE_PREFIX_MATCH_MAX]
            if before % sched.WAITING_PREFIX_REFRESH_INTERVAL:
                ew, eb = select(
                    self.mode, waiting, exposed, self.prior_w, self.prior, before
                )
                assert set(ew).issubset(waiting) and set(eb).issubset(exposed)
                assert not set(ew) & set(eb)
                for j in reversed(eb):
                    sched.touch_waiting_prefix(self.keys[j], cache)
                for j in reversed(ew):
                    sched.touch_waiting_prefix(self.keys[j], cache)
                self.extra += len(ew) + len(eb)
            self.prior = set(exposed)
            self.prior_w = set(waiting)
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
        default="first ready union last-ready ready-only head first8 step8 step16 allready".split(),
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
