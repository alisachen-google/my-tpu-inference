"""Replay lagged read admission at fixed write footprints on the CPU.
Run inside the source checkout under test. Offer lengths and total writer
footprints come from PP0 logs. Write lifetimes, individual splits, simultaneous
offers and read latency are synthetic. No token payloads are used.
"""

import runpy
import unittest

Ring = runpy.run_path(
    "test/registered/unit/hardware_backend/tpu/test_decode_dram_offload_stage_prefill.py"
)["_Ring"]


def simulate(count, pages, reads, finish, hold):
    ring = Ring(stages=8, lag=8, max_inflight_pages=21362, context_pages=4096)
    ring.rooms = []
    for ops in ring.ops:
        ops.pick_result = [(str(i), str(i)) for i in range(count)]
        ops.push_sizes = {
            str(i): pages // count + int(i < pages % count) for i in range(count)
        }
    ring.step(12)
    ring.rooms = list(range(1000, 1000 + len(reads)))
    for ops in ring.ops:
        ops.pick_result = None
        ops.lacking.update(ring.rooms)
        ops.offers.update(zip(ring.rooms, reads, strict=True))
    active = {}
    starts = []
    done = []
    max_busy = 0
    for slot in range(300):
        for ops in ring.ops:
            if slot == finish:
                ops.outcomes.update({seq: True for seq in range(1, count + 1)})
            for room, t in active.items():
                if slot == t + hold:
                    ops.read_outcomes[room] = True
        busy = ring.stages[0].push.has_pushes_in_flight()
        ring.step()
        for k, task, room, *_ in ring.ops[0].log:
            if k != slot + 12:
                continue
            if task == "start":
                active[room] = slot
                starts.append(slot)
            if task == "commit":
                del active[room]
                done.append(slot)
        r = ring.stages[0].recall
        assert all(
            s.recall.stats == r.stats
            and s.recall._inflight_pages() == r._inflight_pages()
            for s in ring.stages
        )
        if busy:
            max_busy = max(max_busy, r._inflight_pages())
        if len(done) == len(reads) and not any(s.busy() for s in ring.stages):
            break
    ring.same_on_every_stage(unittest.TestCase(), "finish", "begin", "start", "commit")
    assert (
        not active and r.stats["pulled_pages"] == sum(reads) and len(done) == len(reads)
    )
    assert not any(s.busy() for s in ring.stages)
    return max_busy, starts, done


if __name__ == "__main__":
    for label, count, pages, reads in [
        ("idle", 0, 0, (604, 2694, 2621, 1735)),
        ("four", 4, 2352, (604, 2694, 2621, 1735)),
        ("two", 2, 1799, (2694, 2621)),
        ("three", 3, 1761, (1065, 2500)),
        ("full", 4, 3320, (2109, 2694, 2621)),
    ]:
        for finish in (6, 24, 65):
            print(label, finish, *simulate(count, pages, reads, finish, 12))
