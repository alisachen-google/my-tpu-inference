"""What if a long-context Q8 loop became faster in observed generation windows?

This is a one-step sensitivity calculation on a fixed trace. Count only
matched, stable cycles and use the input prompt alone. Do not move future
arrivals, predict output lengths, invent cache residency or count the same
cycle twice within a stream. Changes to queuing and occupancy are outside
this estimate. Multiple clients share a cycle, so never add their time savings.
"""

import argparse
import json
from contextlib import redirect_stdout
import sys
from pathlib import Path
import numpy as np
from pp_fifth_exposure import analyze, onsets
from stable30 import routed
from target_mix import p90


def work(lengths, joint=False):
    """Complete unmasked chunks in the wide loop, ignoring the tail."""
    x = np.asarray(lengths, dtype=np.int64)
    if (x < 0).any():
        raise ValueError("Negative prompt")
    if joint:
        # The joint-head program rounds up to eight chunks, with a
        # prologue and masked tail outside the repeating clean loop.
        return 8 * np.maximum(0, (x + 8191) // 8192 - 2)
    return ((np.maximum(0, (x + 1023) // 1024 - 3)) // 12) * 12


def amount_at(event, weight, times):
    """Sum event weights through time t (right-continuous)."""
    order = np.argsort(event, kind="stable")
    index = np.searchsorted(event[order], times, side="right")
    return np.r_[0, np.cumsum(weight[order])][index]


def inside(left, right, starts, ends, value):
    """Sum weights of whole cycles contained in each [start,end)."""
    if (
        not (len(left) == len(right) == len(value))
        or (left >= right).any()
        or (left[1:] < right[:-1]).any()
    ):
        raise ValueError("Expected disjoint intervals")
    i = np.searchsorted(left, starts)
    j = np.searchsorted(right, ends, side="right")
    s = np.r_[0, np.cumsum(value)]
    return s[np.maximum(j, i)] - s[i]


def calibration(data, count):
    """Estimate target duration on the other worker at the same batch size."""
    from pp_length_signals import slopes

    out = []
    for rank in np.unique(data[:, 0]):
        other = data[(data[:, 2] == count) & (data[:, 0] != rank)].copy()
        if not len(other):
            continue
        other[:, 4] = other[:, 5]
        intercept, slope, low, high = slopes(other, count)
        mask = (
            (data[:, 0] == rank)
            & (data[:, 2] == count)
            & (data[:, 3] >= low * 1e6)
            & (data[:, 3] <= high * 1e6)
        )
        z = data[mask]
        if not len(z):
            raise ValueError("Missing supported observations on held-out decoder")
        err = z[:, 5] - intercept - slope * z[:, 3] / 1e6
        out.append(
            dict(
                test=int(rank),
                n=len(z),
                base_ms=float(intercept),
                ms_per_million=float(slope),
                mae50_ms=float(np.median(np.abs(err))),
            )
        )
    return out


def summarize(name, routes, stable, clocks, layer_us=0.17427, layers=16, joint=False):
    with redirect_stdout(sys.stderr):
        groups, zero = routed(name, routes, timed_routes=True)
    g = np.load(stable / (name + ".stable.npy"), allow_pickle=False)
    cap = int(max(g[:, 2]))
    if cap not in (3, 4, 5) or layers <= 0 or not (0 < layer_us < 1):
        raise ValueError("Expected the measured Q8 settings")
    if joint:
        # Estimate the slope on a separate D at the same active count.
        params = calibration(g, 3)
        cost = {z["test"]: z["ms_per_million"] * 1024 / 1000 for z in params}
        if set(cost) != set(groups):
            raise ValueError("No other-worker calibration")
    rates = p90([t for v in groups.values() for t in v])
    cycles = {
        i: np.load(
            clocks
            / (name + (".decode" if i == 0 else f".decode{i + 1}") + ".cycle86.npy"),
            allow_pickle=False,
        )
        for i in groups
    }
    data, _ = analyze(groups, zero, g, cycles, cap, 4.05)
    cut = data["ok"]
    totals = []
    observed = []
    device = []
    device_all = []
    seconds = 0
    max_ratio = 0.0
    dropped = 0
    total_cycles = 0
    for rank, turns in sorted(groups.items()):
        z = g[g[:, 0] == rank]
        live, a, b, s, e, *_ = onsets(turns, zero, z)
        weights = work([t.prompt for t in live], joint)
        turns = amount_at(a, weights, s) - amount_at(b, weights, s)
        assert np.all(turns >= 0) and np.all(turns * 1024 <= z[:, 3])
        eligible = z[:, 2] == 3 if joint else z[:, 2] >= 4
        scale = cost[rank] if joint else layer_us * layers
        device_us = turns * eligible * scale
        target_us = z[:, 5] * 1000
        # A small number of cycle annotations place almost everything in
        # transitions. Do not assign savings to an impossible decomposition.
        total_cycles += int(eligible.sum())
        impossible = device_us >= target_us
        dropped += int(impossible.sum())
        device_us[impossible] = 0
        eligible = eligible & ~impossible
        max_ratio = max(max_ratio, float(np.max(device_us / target_us)))
        t = inside(s, e, a, b, device_us)
        gen = np.maximum(1, b - a)
        totals.extend(t / gen)
        observed.extend(inside(s, e, a, b, (e - s) * eligible) / gen)
        span = cycles[rank]
        device.append(device_us.sum())
        device_all.append(span[span[:, 1] <= 100, 1].sum() * 1000)
        seconds += float(np.sum((e - s) * eligible) / 1e6)
    frac = np.array(totals)
    coverage = np.array(observed)
    assert np.all((frac >= -1e-9) & (frac <= coverage + 1e-8) & (coverage <= 1 + 1e-8))
    all_rate = data["rate"]
    assert len(frac) == len(all_rate) and np.allclose(
        np.percentile(all_rate[all_rate > 0], 10), rates, atol=1e-6
    )
    slow = cut & (all_rate <= rates)
    near = cut & (np.abs(all_rate / rates - 1) <= 0.03)
    result = dict(
        run=name,
        cap=cap,
        p90=rates,
        layer_us=None if joint else layer_us,
        joint_calibration=params if joint else None,
        layers=layers,
        measured=int(cut.sum()),
        slow=int(slow.sum()),
        near=int(near.sum()),
        max_target_ratio=max_ratio,
        excluded=dropped,
        eligible_cycles=total_cycles,
        eligible_seconds=seconds,
        active_cycle_share=sum(device) / sum(device_all),
    )
    for mask, key in [(cut, "all"), (slow, "slow"), (near, "near")]:
        result[key + "_match"] = float(coverage[mask].mean())
        result[key + "_variable"] = float(frac[mask].mean())
    # Keep all unverified and uncovered time at its actual latency.
    valid = all_rate > 0
    contribution = np.where(cut, frac, 0.0)
    for pct in (0, 5, 10, 20, 30, 100):
        changed = all_rate / (1 - contribution * pct / 100)
        diff = float(np.percentile(changed[valid], 10) - rates)
        sub = float(np.percentile(changed[cut], 10) - np.percentile(all_rate[cut], 10))
        result[f"d{pct}"] = diff
        result[f"checked_d{pct}"] = sub
    result["fit"] = calibration(g, cap)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["routes", "stable", "clocks"]:
        p.add_argument(name, type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument(
        "--layer-us",
        type=float,
        default=0.17427,
        help="Measured incremental microseconds per 1024 tokens and global layer",
    )
    p.add_argument(
        "--joint-three",
        action="store_true",
        help="Use only three-request Q8 batches. Estimate the length slope on the opposite decoder.",
    )
    args = p.parse_args()
    for name in args.names:
        out = summarize(
            name,
            args.routes,
            args.stable,
            args.clocks,
            args.layer_us,
            joint=args.joint_three,
        )
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
