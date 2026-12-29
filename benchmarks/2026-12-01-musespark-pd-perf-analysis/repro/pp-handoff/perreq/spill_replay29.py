"""Re-score a recorded MiniLB soft spill without simulating future traffic.

Set PYTHONPATH to the modified router's bindings/python/src. Pass the same
directory and job names as spill_impact29.py. Session age uses client
dispatch timestamps. Prompt lengths from profiles are proxies for the LB's
input length estimates. A changed decision does not guarantee a cache hit.
Each row remains independent, keeping all other sampled loads fixed.
"""

from collections import defaultdict
from pathlib import Path
import sys

from sglang_router.mini_lb_policy import (
    DECODE_POOL,
    EngineLoads,
    EngineSample,
    METRIC_DECODE_RESIDENT_KV,
    SessionAffinityPolicy,
    SpilloverGate,
)
from turn_eviction import routes, prior_rows
from paired_recency import history


def recheck(current, previous, dt, pinned, peer):
    pool = DECODE_POOL._replace(
        load_metric=METRIC_DECODE_RESIDENT_KV,
        spillover_gate=SpilloverGate(1.25, 1_000_000, 500_000),
        rehome_cooldown_secs=60.0,
    )
    now = 0.0
    loads = EngineLoads(clock=lambda: now)
    loads.record_session_footprint("s", "home", previous)
    now = dt
    policy = SessionAffinityPolicy(decode_pool=pool, loads=loads)
    # Use the original effective load. The decision still sees the prior
    # footprint, but it must not add it again to the measured total.
    loads.get_effective = lambda url, metric: pinned if url == "home" else peer
    samples = (EngineSample("home", pinned), EngineSample("other", peer))

    def reason(length):
        return policy._gate_rejection(
            pool=pool,
            pinned="home",
            references=samples,
            routing_key="s",
            est_tokens=length,
        )

    original = reason(0)
    updated = reason(current)
    if original != "primary:load":
        raise ValueError("Run uses a different overload threshold")
    return updated is None


def measure(base, names):
    samples = defaultdict(list)
    for n in names:
        f = base / (n + ".r28")
        routes_by_time = routes(f, base / "ex29-final-events" / n / "router.log")
        turns, pred = history(f)
        reqs = prior_rows(f)
        for k, (prev, age) in pred.items():
            if prev not in reqs:
                continue
            r = turns[k]
            prior = reqs[prev]
            old = routes_by_time.get(prior.start)
            new = routes_by_time.get(r.start)
            if not old or not new:
                continue
            loads = dict(new["sampled_references"])
            pin = old["decision"]
            if pin not in loads or len(loads) != 2:
                continue
            moved = pin != new["decision"]
            if moved and new.get("rejection") != "primary:load":
                continue
            other = min(v for worker, v in loads.items() if worker != pin)
            held = moved and recheck(
                r.prompt, prior.prompt, r.start - prior.start, loads[pin], other
            )
            samples[(k, prev, r.output, age >= 120)].append((moved, held, r, age))
    for label, keep in [("all", None), ("changed", True), ("unchanged", False)]:
        n = recent = 0
        out = []
        for history_group in samples.values():
            for moved, held, r, age in history_group:
                if not moved or (keep is not None and held != keep):
                    continue
                n += 1
                recent += int(age < 120)
                stays = [
                    x
                    for x in history_group
                    if not x[0] and abs(r.prompt - x[2].prompt) <= 256
                ]
                if not stays:
                    continue
                closest = min(stays, key=lambda x: abs(x[3] - age))
                other = closest[2]
                out.append(
                    (r.new - other.new, r.ttft - other.ttft, abs(closest[3] - age))
                )
        print(
            label,
            "moves recent matched extra_fresh extra_ttft_s large_losses large_savings",
            n,
            recent,
            len(out),
            sum(x[0] for x in out),
            round(sum(x[1] for x in out), 2),
            sum(x[0] > 65536 for x in out),
            sum(x[0] < -65536 for x in out),
        )


if __name__ == "__main__":
    measure(Path(sys.argv[1]), sys.argv[2:])
