"""Replay concurrent PP prefix reads with writers changing during vote delay.

Run this from the root of either offload checkout, ec8cb44f2f or 7b9337a7cb.
The four sizes and capacity are recorded in pages. Latencies are synthetic
scheduler slots. No server, prompts or accelerators are required.
"""

from collections import Counter
import runpy
import unittest
from pathlib import Path

Ring = runpy.run_path(
    str(
        Path(
            "test/registered/unit/hardware_backend/tpu/test_decode_dram_offload_stage_prefill.py"
        )
    )
)["_Ring"]


def replay(lag, offset, change, serial, finish):
    sizes = {1000: 604, 1001: 2694, 1002: 2621, 1003: 1735}
    ring = Ring(stages=8, lag=lag, max_inflight_pages=21362, context_pages=4096)
    ring.rooms = []
    writes = 1 if serial else 4

    def fill():
        for ops in ring.ops:
            ops.pick_result = [(f"k{i}", f"leaf{i}") for i in range(writes)]

    def clear():
        for ops in ring.ops:
            ops.pick_result = []

    def free():
        for ops in ring.ops:
            ops.outcomes.update({s: True for s in range(1, writes + 1)})

    for ops in ring.ops:
        ops.serializes_pushes = serial
    if change == "fall":
        fill()
    ring.step(lag + 5)
    clear()
    active = {}
    peak_busy = 0
    starts = []
    done = []
    over = 0
    t0 = ring.slot
    for t in range(130):
        if t == 0:
            ring.rooms = list(sizes)
            for ops in ring.ops:
                ops.offers.update(sizes)
                ops.lacking.update(sizes)
        if t == offset:
            if change == "rise":
                fill()
            elif change == "fall":
                free()
        if t == offset + lag + 2:
            clear()
        if t >= finish:
            free()
        for k, t1 in active.items():
            if t - t1 >= 12:
                for ops in ring.ops:
                    ops.read_outcomes[k] = True
        ring.step()
        r = ring.stages[0].recall
        w = ring.stages[0].push
        for slot, kind, k, *_ in ring.ops[0].log:
            if slot != t0 + t:
                continue
            if kind == "start":
                starts.append(t)
                active[k] = t
            if kind == "commit":
                done.append(t)
                del active[k]

        if w.writes_saturated():
            peak_busy = max(peak_busy, r._inflight_pages())
            over += int(r._inflight_pages() > 4096)
        assert all(
            s.recall.stats == r.stats
            and s.recall._inflight_pages() == r._inflight_pages()
            for s in ring.stages
        )
        if (
            len(done) == len(sizes)
            and not any(s.busy() for s in ring.stages)
            and t > offset + lag + 1
        ):
            break
    ring.same_on_every_stage(unittest.TestCase(), "finish", "begin", "start", "commit")
    assert (
        len(done) == len(sizes)
        and r.stats["pulled_pages"] == sum(sizes.values())
        and not active
        and not any(s.busy() for s in ring.stages)
    )
    return starts, done, peak_busy, over, r.stats["write_waits"]


if __name__ == "__main__":
    print(
        "sample starts, commits, peak busy pages, oversubscribed slots, waits",
        replay(8, 4, "rise", False, 24),
    )
    st = Counter()
    for lag in (1, 2, 3, 5, 7, 8, 11, 13):
        for phase in ("rise", "fall"):
            for serial in (False, True):
                for x in range(2 * lag + 3):
                    starts, done, peak, over, wait = replay(
                        lag, x, phase, serial, 2 * lag + 12
                    )
                    st["trials"] += 1
                    if phase == "rise" and 1 <= x <= lag:
                        st["rising"] += 1
                        st["guarded"] += int(wait > 0)
                        st["peak"] += peak
    print(
        "trials, rising, guarded, mean rising peak",
        st["trials"],
        st["rising"],
        st["guarded"],
        st["peak"] / st["rising"],
    )
