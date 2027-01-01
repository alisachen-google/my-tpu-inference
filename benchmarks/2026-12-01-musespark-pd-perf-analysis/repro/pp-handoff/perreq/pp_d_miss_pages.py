"""Reconstruct admission-level causes for a replay with the physical FULL allocator.

One output per worker indexed by private row number, without original IDs.
The six additive page counts partition the reconstructed arrivals. The
optional elapsed-time buckets are cumulative and use the last eviction.
"""

import argparse
import json
from pathlib import Path
import torch

from dual98 import fixture, replay
from idle101 import Idle

REASONS = ("first", "pending", "forced", "miss_full", "miss_swa", "miss_replace")
AGES = tuple(f"lost_within_{i}" for i in (1, 5, 10, 30, 60, 120))


class PerAdmission(Idle):
    def __init__(self, sizes, n):
        super().__init__(sizes, n)
        self.moves = []

    def extend(self, x, size):
        if self.event == 0:
            prior = {k: self.tot[k] for k in REASONS + AGES}
        super().extend(x, size)
        if self.event == 0:
            self.moves.append({k: self.tot[k] - prior[k] for k in prior})


def report(pair, full, window, ps):
    _, rows = pair
    place = PerAdmission(pair[0], len(rows))
    stats, costs = replay(pair, full, window, True, ps, 0, True, placement=place)
    if stats.get("f_blocked") or stats.get("w_blocked"):
        raise ValueError("Pool too small for the recorded simultaneous reservations")
    if len(rows) != stats["requests"] or len(rows) != len(costs):
        raise ValueError("Missing admissions")
    items = [None] * len(rows)
    for (idx, pages), move in zip(costs, place.moves, strict=True):
        if items[idx] is not None or sum(move[k] for k in REASONS) != pages:
            raise ValueError("Invalid reconstructed partition")
        times = [move[k] for k in AGES]
        if (
            min(move.values()) < 0
            or times != sorted(times)
            or times[-1] > move["miss_full"] + move["miss_swa"]
        ):
            raise ValueError("Invalid eviction ages")
        items[idx] = [pages, *[move[k] for k in REASONS + AGES]]
    if sum(x[0] for x in items) != stats["incoming"]:
        raise ValueError("Page count disagrees")
    return dict(stats=stats, labels=["total", *REASONS, *AGES], rows=items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("full", type=int)
    parser.add_argument("window", type=int)
    parser.add_argument("--ps", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=args.ps)
    )
    for i, pair in enumerate(json.loads(args.path.read_bytes())):
        result = report(pair, args.full, args.window, args.ps)
        print("REPLAY", i, json.dumps(result, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
