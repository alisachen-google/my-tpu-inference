"""Replay the actual MiniLB selection and dynamic scoring on a fixed poll trace.

Only the score components determined by routing history are recomputed.
Decisions see the logged score plus the change in these components.
The active option adds historical interval sensitivity with altered placements.
This is a sensitivity diagnostic, not a closed-loop simulator or a TTFT model.
"""

import argparse
from heapq import heappop, heappush
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def module(path):
    spec = importlib.util.spec_from_file_location("router_" + path.stem, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = obj
    spec.loader.exec_module(obj)
    return obj


@dataclass(frozen=True)
class Config:
    name: str = "ref"
    multiplier: float = 1.25
    cooldown: float = 60.0
    weight: float = 0.5
    half: float = 180.0
    credit: float = 15.0
    delta: float = 500000.0


class RestoreOrder:
    """Supply the same sampled reference order, including the initial tie."""

    def sample(self, population, size):
        assert size == len(population)
        return list(population)


class Charge:
    """Redistribute the recorded active footprint for decisions changed so far.

    Intervals are in ms, aligned to observed D store offer through completion.
    Only effects with timestamps before the current sample enter the score.
    The sum of the polled active charges is fixed, with no device below zero.
    No change is made to arrivals, times, or prefill and network service.
    """

    def __init__(self, holds, weight, lag):
        self.holds = holds
        self.weight = weight
        self.lag = lag
        self.effects = []
        self.balance = 0.0
        self.clips = 0
        self.residual = 0
        self.low = 0.0
        self.corrections = []

    def effective(self, stamp, raw, estimated):
        while self.effects and self.effects[0][0] < stamp - self.lag:
            _, impact = heappop(self.effects)
            self.balance += impact
        a, b = raw[0] - estimated[0], raw[1] - estimated[1]
        delta = self.balance * self.weight
        bounded = min(max(delta, -max(0.0, a)), max(0.0, b))
        self.clips += int(abs(delta - bounded) > 1)
        self.low = min(self.low, a, b)
        self.residual += int(min(a, b) < -1.0)
        self.corrections.append(abs(bounded))
        return bounded

    def reroute(self, i, old, new, stamp):
        if old == new or i < 0:
            return
        offer, first, done, prompt = self.holds[int(i)]
        if done < stamp:
            return
        sign = old - new
        for start, amount in ((offer, prompt), (first, 16384.0)):
            start = max(start, stamp)
            if start < done:
                heappush(self.effects, (start, sign * amount))
                heappush(self.effects, (done, -sign * amount))


def replay(
    lib, events, cfg, control=None, poll=0, phase=0, freeze=False, charge=None, flip=-1
):
    if poll < 0 or (phase and not 0 <= phase < poll):
        raise ValueError("Invalid inter-poll scenario")
    now = 0.0
    addresses = ("a", "b")
    offsets = [0.0, 0.0]
    metric = lib.METRIC_DECODE_RESIDENT_KV

    class ReplayLoads(lib.EngineLoads):
        def get_effective(self, url, key):
            raw = super().get_effective(url, key)
            if url in addresses:
                assert key == metric
                return raw + offsets[addresses.index(url)]
            return raw

        def dynamic(self):
            return [
                super(ReplayLoads, self).get_effective(url, metric) for url in addresses
            ]

    loads = ReplayLoads(
        clock=lambda: now,
        ws_weight=cfg.weight,
        ws_half_life_secs=cfg.half,
        rehome_credit_half_life_secs=cfg.credit,
    )
    pool = lib.PoolConfig(
        name="decode",
        load_metric=metric,
        num_reference_engines=2,
        guardrails=(),
        spillover_gate=lib.SpilloverGate(cfg.multiplier, 1e6, cfg.delta),
        keep_pin_on_spill=False,
        rehome_cooldown_secs=cfg.cooldown,
    )
    policy = lib.SessionAffinityPolicy(
        decode_pool=pool, loads=loads, rng=RestoreOrder()
    )
    assert policy.decode_uses_resident_kv
    updated = np.zeros((len(events), 2))
    scores = np.zeros_like(updated)
    picks = np.full((len(events), 2), -2, dtype=int)
    prev_bin = None
    for j, (stamp, sid, origin, rule, p, a, b, first, idx) in enumerate(events):
        now = (int(stamp) - int(events[0, 0])) * 0.001
        current = (int(stamp) - int(events[0, 0]) + phase) // poll if poll else j
        if current != prev_bin:
            for address in (*addresses, "pre"):
                loads.update(address, {})
            prev_bin = current
        updated[j] = loads.dynamic()
        # The original scores already include the observed working set, credit
        # and any pending dispatches. Subtract their reference value exactly once.
        prev = updated[j] if control is None or freeze else control[j]
        offsets[:] = [a - prev[0], b - prev[1]]
        if charge is not None and control is not None and not freeze:
            wall = stamp - (
                (int(stamp) - int(events[0, 0]) + phase) % poll if poll else 0
            )
            shift = charge.effective(wall, (a, b), prev)
            offsets[0] += shift
            offsets[1] -= shift
        scores[j] = updated[j] + offsets
        if j == flip:
            if control is None or rule != -1 or idx < 0:
                raise ValueError("Perturb only new assignments in the scoring interval")
            picked = int(origin)
            # Reverse one actual new-session decision by changing only that
            # choice's scores. All later moves see the original policy.
            offsets[picked] += max(0.0, scores[j, 1 - picked] - scores[j, picked]) + 1
        _, decision = policy.select(
            prefill_urls=["pre"],
            decode_urls=list(addresses[:: -1 if first else 1]),
            routing_key="k%d" % sid,
            est_tokens=float(p),
            req_count=1.0,
        )
        chosen = addresses.index(decision.engine)
        rule2 = {
            lib.POLICY_STICKY: 0,
            lib.POLICY_NO_AFFINITY: -1,
            lib.POLICY_OVERLOADED: 1,
        }[decision.policy]
        picks[j] = [chosen, rule2]
        if j == flip:
            assert chosen != origin
        if charge is not None:
            charge.reroute(idx, origin, chosen, stamp)
        if control is None:
            assert chosen == origin and rule == rule2, (
                j,
                origin,
                chosen,
                rule,
                rule2,
                round(a - b),
            )
    return updated, picks, scores


def report(out, n, events, mode, picks, scores):
    prof = events[:, -1] >= 0
    ids = events[prof, -1].astype(int)
    assert sorted(ids.tolist()) == list(range(len(ids)))
    mapped = np.empty((len(ids), 2), dtype=int)
    mapped[ids] = picks[prof]
    flip = (events[:, 2] != picks[:, 0]) & prof
    delta = scores[prof] - events[prof, 5:7]
    key = n + "." + mode
    np.save(out / (key + ".picks.npy"), mapped)
    return [
        n,
        mode,
        len(ids),
        int(flip.sum()),
        int((flip & (events[:, 3] < 0)).sum()),
        int((mapped[:, 1] == 1).sum()),
        int((scores[prof] < -0.1).sum()),
        round(float(np.quantile(abs(delta), 0.95)), 1),
        round(float(np.max(abs(delta))), 1),
    ]


def calibrate(events, ref):
    residual = events[:, 5:7] - ref
    small = events[:, -1] >= 0
    values = residual[small].reshape(-1)
    print(
        "residual",
        len(values),
        int((values < -1).sum()),
        *[round(x, 1) for x in np.quantile(values, [0, 0.01, 0.5, 0.99, 1])],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    lib = module(args.base)
    for n in args.names:
        e = np.load(args.folder / (n + ".route.npy"))
        a, b, c = replay(lib, e, Config())
        print(*report(args.folder, n, e, "ref", b, c), flush=True)
        calibrate(e, a)


if __name__ == "__main__":
    main()
