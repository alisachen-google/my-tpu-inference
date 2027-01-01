"""Verify every observed soft gate and the replay after carrying pins forward.
Set the serving MiniLB binding on PYTHONPATH. Given a precomputed score, do
not count it a second time by updating EngineLoads with synthetic KV data.
"""

import sys
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sglang_router.mini_lb_policy import (
    METRIC_DECODE_RESIDENT_KV,
    EngineLoads,
    EngineSample,
    PoolConfig,
    SessionAffinityPolicy,
    SpilloverGate,
)

import pp_peer_carry as replay
from pp_peer_screen import candidates


def measure(folder, base, mode, names):
    loads = EngineLoads(clock=lambda: 0.0)
    pool = PoolConfig(
        name="decode",
        load_metric=METRIC_DECODE_RESIDENT_KV,
        num_reference_engines=2,
        guardrails=(),
        spillover_gate=SpilloverGate(1.25, 1e6, 5e5),
        keep_pin_on_spill=False,
        rehome_cooldown_secs=60.0,
    )
    policy = SessionAffinityPolicy(decode_pool=pool, loads=loads)
    totals = np.zeros(4, dtype=int)

    def run(a, b, reuse, elapsed, mode, p=None, prior=None):
        def effective(url, metric):
            assert url == "home" and metric == METRIC_DECODE_RESIDENT_KV
            return a

        loads.get_effective = effective
        loads.get_session_footprint = lambda key: (
            "home",
            prior if prior is not None else reuse,
        )
        choice = policy._gate_rejection(
            pool=policy._decode_pool,
            pinned="home",
            references=(EngineSample("home", a), EngineSample("other", b)),
            routing_key="probe",
            rehome_times=OrderedDict(probe=-elapsed),
            est_tokens=p if p is not None else reuse,
        )
        assert choice in (None, "primary:load")
        return choice is not None

    for n in names:
        pair, y, cap, _ = replay.load(folder, base, n)
        known = y["policy"] >= 0
        mask = dict(candidates(y))[mode]
        selected = (y["policy"] == 1) & ~mask
        for i in np.flatnonzero(known):
            local = run(
                y["old"][i],
                y["new"][i],
                0.0,
                y["age"][i],
                mode,
                y["p"][i],
                y["recent"][i],
            )
            assert selected[i] == local
        expected = replay.reroute(pair, y, mode)
        with patch.object(replay, "choose", run):
            actual = replay.reroute(pair, y, mode)
        np.testing.assert_equal(expected, actual)
        totals += [len(known), known.sum(), mask.sum(), expected[1].sum()]
    print(mode, *totals)


if __name__ == "__main__":
    measure(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
