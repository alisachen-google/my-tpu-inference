"""Account for rank-zero pipeline staging reservations in one decode log.

Print held-slot and head-of-line wait time. Each row describes the state
AFTER that change. Reservations include time waiting for the remote producer.
They do not measure transfer-engine occupancy or the number of waiting rooms.
Use one log per engine and per attempt. Supply Unix times for a custom window.
"""

import argparse
import collections
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re
import statistics


@dataclass(frozen=True)
class Timeline:
    slots: int
    states: list[tuple[int, int, int]]

    @classmethod
    def read(cls, lines):
        batches = {}
        capacity = set()
        budget = set()
        for line in lines:
            if " TP0 " not in line:
                continue
            if "rank0 slot budget" in line:
                match = re.search(r"\bslots=(\d+)", line)
                if match:
                    budget.add(int(match[1]))
            if "[raiden-staging]" not in line:
                continue
            match = re.search(
                r"\[raiden-staging\] slots=(\d+) first=(\d+) states=([0-9,:]+)\s*$",
                line,
            )
            if not match:
                raise ValueError("incomplete staging line")
            cap, first, payload = match.groups()
            capacity.add(int(cap))
            if int(first) in batches:
                raise ValueError("duplicate batch or mixed servers")
            batches[int(first)] = [
                tuple(int(v) for v in event.split(":")) for event in payload.split(",")
            ]
        if len(capacity) != 1:
            raise ValueError("missing trace or mixed staging limits")
        if budget and budget != capacity:
            raise ValueError("slot count differs from startup")
        slots = capacity.pop()
        triples = []
        stamp, used, wait = 0, 0, 0
        for first, events in sorted(batches.items()):
            if first != len(triples) + 1:
                raise ValueError("lost records or partial capture")
            for t, n, w in events:
                if t < stamp or not 0 <= n <= slots or w not in (0, 1):
                    raise ValueError("invalid occupancy or clock reversal")
                if abs(n - used) > 1 or (n, w) == (used, wait):
                    raise ValueError("invalid transition")
                if n > used and w or n < used and w != wait:
                    raise ValueError("invalid wait transition")
                triples.append((t, n, w))
                stamp, used, wait = t, n, w
        return cls(slots, triples)

    def summary(self, start, end):
        """Window in Unix microseconds, half open. Match waiting intervals to the window."""
        if end <= start:
            raise ValueError("empty time range")
        if self.states[-1][0] < end and self.states[-1][1:] != (0, 0):
            raise ValueError("capture ends with an open reservation or blocked head")
        active = waiting = acquires = peak = 0
        clock = start
        histogram = collections.Counter()
        blocked = blocked_full = 0
        runs = []
        wait_start = None
        for t, held, queue in [*self.states, (end, 0, 0)]:
            dt = max(0, min(end, t) - clock)
            if dt:
                histogram[active] += dt
                peak = max(peak, active)
                if waiting:
                    blocked += dt
                    if active == self.slots:
                        blocked_full += dt
            if t >= end:
                if wait_start is not None:
                    runs.append(end - wait_start)
                break
            if start <= t and held > active:
                acquires += 1
            if queue and not waiting:
                wait_start = max(start, t)
            if waiting and not queue:
                if t > start:
                    runs.append(t - wait_start)
                wait_start = None
            clock = max(start, t)
            active, waiting = held, queue
        assert sum(histogram.values()) == end - start
        assert sum(runs) == blocked
        integral = sum(k * v for k, v in histogram.items())
        return dict(
            slots=self.slots,
            span_s=(end - start) / 1e6,
            admitted=acquires,
            peak=peak,
            slot_seconds=integral / 1e6,
            mean_held=integral / (end - start),
            by_held_s={k: v / 1e6 for k, v in sorted(histogram.items())},
            full_s=histogram[self.slots] / 1e6,
            waiting_s=blocked / 1e6,
            waiting_full_s=blocked_full / 1e6,
            waiting_below_limit_s=(blocked - blocked_full) / 1e6,
            waiting_pct=100 * blocked / (end - start),
            wait_spans=len(runs),
            median_wait_ms=statistics.median(runs) / 1000 if runs else None,
            longest_wait_ms=max(runs) / 1000 if runs else None,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--window", type=float, nargs=2, metavar=("START", "END"))
    parser.add_argument(
        "--static", help="One 1P1D job from stall/ for the six client visits"
    )
    args = parser.parse_args()
    if args.static and args.window:
        parser.error("choose one window source")
    read = gzip.open if args.log.suffix == ".gz" else open
    with read(args.log, "rt", errors="replace") as f:
        timeline = Timeline.read(f)
    if args.static:
        import metrics

        ds = metrics.load(args.static)
        visits = metrics.groups["cold"] + metrics.groups["repeat"]
        metrics.validate(ds, visits)
        windows = {
            v: [round(ds[v][k]["epoch"] * 1e6) for k in ("begin", "end")]
            for v in visits
        }
    elif args.window:
        windows = {"custom": [round(t * 1e6) for t in args.window]}
    else:
        if timeline.states[-1][1:] != (0, 0):
            raise ValueError("unsettled capture")
        windows = {"first_to_last": [timeline.states[0][0], timeline.states[-1][0]]}
    print(
        json.dumps(
            {name: timeline.summary(*window) for name, window in windows.items()}
        )
    )
