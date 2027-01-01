"""Observe both D prefix trees at route and admission without affecting eviction.
Run from the serving checkout with the same environment as dual98.py. This
probe uses the FULL-device-only rule for D before the trailing SWA window.
Individual probe output belongs only in the private scratch directory.
"""

import json
import sys
from array import array
from itertools import accumulate
from pathlib import Path

import numpy as np
import torch

from dual98 import cp, fixture, replay
from page_events98 import REAL, WIN, events
from pp_d_miss_pages import AGES, REASONS, PerAdmission


def page_key(starts, path, n, ps):
    out = array("q")
    if n < 0 or ps < 1:
        raise ValueError("Invalid page geometry")
    for segment in path:
        if n <= 0:
            break
        if not (0 <= segment < len(starts) - 1):
            raise ValueError("Invalid segment")
        stop = min(starts[segment + 1], starts[segment] + n)
        for p in range(starts[segment], stop):
            out.extend(array("q", [p]) * ps)
        n -= stop - starts[segment]
    if n:
        raise ValueError("Missing key")
    return cp.RadixKey(out)


def earlier(route, at):
    # Millisecond precision for route, recorded to the second plus 500ms,
    # clipped to the client interval, for the admission time proxy.
    return min(route, at)


class Peer(PerAdmission):
    def __init__(self, sizes, pair, split, rank, out, ps):
        rows = pair["rows"]
        routes = pair["routes"]
        self.all_rows = rows
        self.ranges = slice(None, split) if rank == 0 else slice(split, None)
        self.jobs = rows[self.ranges]
        super().__init__(sizes, len(self.jobs))
        self.paths = list(accumulate(sizes, initial=1))
        self.ordered = iter(sorted(events(self.jobs)))
        self.offset = split if rank else 0
        self.rank = rank
        self.out = out
        self.todo = []
        self.physical = ps
        for i, ((dst, stamp, *_), row) in enumerate(zip(routes, rows, strict=True)):
            if (i < split) != (dst == 0):
                raise ValueError("Rank mismatch")
            start = row[0]
            bound = earlier(stamp, start)
            for slot, at in enumerate(
                (bound, start, bound - 1.0e6, bound - 5.0e6, bound - 30.0e6)
            ):
                self.todo.append((at, i, slot))
        self.todo = sorted(self.todo, reverse=True)

    def bind(self, cache, pages, ps):
        super().bind(cache, pages, ps)
        self.lookup = cache.tree_core.match_full_device_prefix

    def query(self, index, slot):
        row = self.all_rows[index]
        n = max(0, (row[3] - WIN) // REAL)
        hit = pinned = 0
        if n:
            k = page_key(self.paths, row[-1], n, self.physical)
            hit, _, pinned = self.lookup(k)
            assert 0 <= hit <= n * self.physical and hit <= pinned
            assert hit % self.physical == pinned % self.physical == 0
        self.out[index, self.rank, slot] = (
            hit // self.physical,
            pinned // self.physical,
        )

    def flush(self, now):
        while self.todo and self.todo[-1][0] <= now:
            when, i, slot = self.todo.pop()
            self.query(i, slot)

    def begin(self, t, event, p, o):
        stamp, i, kind, _ = next(self.ordered)
        assert t == stamp and kind == event
        self.flush(t)
        if kind == 0:
            self.query(i + self.offset, 5)
        super().begin(t, event, p, o)


def trial(pair, rank, out, full, window, ps):
    sizes = pair["sizes"]
    place = Peer(sizes, pair, pair["split"], rank, out, ps)
    stats, costs = replay(
        (sizes, place.jobs), full, window, True, ps, 0, True, placement=place
    )
    if stats.get("f_blocked") or stats.get("w_blocked"):
        raise ValueError("Insufficient pool space for fixed admissions")
    assert next(place.ordered, None) is None and len(costs) == len(place.jobs)
    if place.todo:
        raise ValueError("Cannot extrapolate beyond the last event on a decoder")
    report = np.full((len(costs), 1 + len(REASONS) + len(AGES)), -1, dtype=int)
    for (i, got), m in zip(costs, place.moves, strict=True):
        assert sum(m[k] for k in REASONS) == got
        report[i] = [got, *[m[k] for k in REASONS + AGES]]
        p = place.jobs[i][3]
        total = (p + REAL - 1) // REAL
        predicted = total - out[i + place.offset, rank, 5, 0]
        if predicted != got:
            raise ValueError(f"FULL lookup diverged at {i}, delta={predicted - got}")
    assert report.min() >= 0
    return report


def run(folder, prior, n, full, window):
    pair = json.loads((folder / (n + ".both")).read_bytes())
    rows = pair["rows"]
    out = np.full((len(rows), 2, 6, 2), -1, dtype=int)
    target = []
    old = {}
    if prior:
        code = n.split("-")[1][2:]
        for line in (prior / (code + ".idle")).read_text().splitlines():
            if line.startswith("REPLAY "):
                _, who, rest = line.split(" ", 2)
                old[int(who)] = np.array(json.loads(rest)["rows"])
        assert set(old) == {0, 1}
    for rank in range(2):
        report = trial(pair, rank, out, full, window, 4)
        if prior:
            np.testing.assert_equal(report, old[rank])
        target.append(report)
        print(n, rank, len(report), int(report[:, 0].sum()), flush=True)
    assert out[:, :, :5].min() >= 0
    with (folder / (n + f".{full}.probe.npz")).open("xb") as f:
        np.savez_compressed(f, probe=out, report=np.concatenate(target))


if __name__ == "__main__":
    torch.set_num_threads(1)
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=4)
    )
    for name in sys.argv[3:]:
        sizes = {"bn76": (6614784, 411648), "br76": (7658240, 477184)}
        full, window = sizes.get(name.split("-")[1][2:], (8849664, 137216))
        run(Path(sys.argv[1]), Path(sys.argv[2]), name, full, window)
