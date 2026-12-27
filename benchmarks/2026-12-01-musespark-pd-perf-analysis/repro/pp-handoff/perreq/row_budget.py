"""Decode observations in a common profile interval, with explicit capacities.

Pass a duration followed by running:total_rows:transfer_slots:job for each
arm. Count observed decoder-seconds (equal weight per reading per second).
All backlog conditions can overlap. The slot counters omit some scheduler
states, so these are pressure indicators, not time lost to a particular cap.
"""
import sys
from collections import Counter
from pathlib import Path

from metadata_cap import role_data, sec


def read(spec, duration):
    streams, rows, slots, name = spec.split(":")
    a, b = map(sec, Path("stall", name + ".collect.txt").read_text().split()[2:5:2])
    assert duration - 1 <= b - a < duration + 300
    return a, min(b, a + duration), name, int(streams), int(rows), int(slots)


def stats(name, cap, rows, slots, left, right):
    total = Counter()
    peak = 0
    for role in ("decode", "decode2"):
        data = role_data(Path("stall", name + "." + role + ".gz"))
        assert data
        for t, samples in data.items():
            if not left <= t < right:
                continue
            w = 1 / len(samples)
            for running, full, waiting, sending, ready in samples:
                used = running + sending + ready
                peak = max(peak, int(used))
                total["seen"] += w
                total["above_old"] += (used > 3 * cap) * w
                total["at_cap"] += (running >= cap) * w
                total["under_ready"] += (running < cap and ready > 0) * w
                if waiting:
                    total["queued"] += w
                    total["row_full"] += (used >= rows) * w
                    total["slot_full"] += (sending >= slots) * w
                    total["kv90"] += (full >= .90) * w
                    total["row_only"] += (used >= rows and sending < slots and full < .90) * w
                    total["under_empty"] += (running < cap and ready == 0) * w
    assert 0 < total["seen"] <= 2 * (right - left) + .01
    fields = "seen above_old at_cap under_ready queued row_full slot_full kv90 row_only under_empty"
    print(name, "peak", peak, *(f"{k}={total[k]:.1f}" for k in fields.split()))


if __name__ == "__main__":
    runs = [read(arg, int(sys.argv[1])) for arg in sys.argv[2:]]
    a, b = max(x[0] for x in runs), min(x[1] for x in runs)
    assert a < b
    print("Common seconds", b - a)
    for _, _, *args in runs:
        stats(*args, a, b)
