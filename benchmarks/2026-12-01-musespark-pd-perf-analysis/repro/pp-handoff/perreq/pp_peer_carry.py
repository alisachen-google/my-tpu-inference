"""Carry changed decode pins into future decisions under a frozen load trajectory.
Use historical pressure but update decoder, cooldown and the cache contents.
Not a throughput or TTFT model. Inputs and indices stay private.
"""

import json
import sys
from pathlib import Path

import numpy as np


def choose(a, b, lived, age, mode):
    ratio = 1.25
    if mode in ("ratio130", "ratio150", "ratio128"):
        ratio = int(mode[5:]) / 100
    elif mode == "increment":
        return (
            age >= 60.0
            and a >= 1.0e6
            and a > ratio * b + lived
            and a - b >= 5.0e5 + lived
        )
    elif mode == "price145":
        b += lived
    elif mode == "self":
        a -= 0.5 * lived
    elif mode == "default":
        pass
    else:
        raise ValueError("Unknown mode")
    return age >= 60.0 and a >= 1e6 and a > ratio * b and a - b >= 5e5


def reroute(d, y, mode):
    routes = np.asarray(d["routes"])
    pins = {}
    last = {}
    assignment = routes[:, 0].astype(int)
    turns = np.zeros(len(routes), dtype=np.int8)
    for i in np.argsort(y["start"], kind="stable"):
        old, when, policy, L, R, age = routes[i]
        sid = y["sid"][i]
        if policy < 0:
            assert sid not in pins
            pins[sid] = int(old)
            continue
        previous = int(old) ^ int(policy)
        current = pins.get(sid, previous)
        if current != previous:
            L, R = R, L
        if sid not in last:
            last[sid] = when - age * 1e6
        elapsed = (when - last[sid]) / 1e6
        reuse = min(y["p"][i], y["recent"][i])
        criterion = mode
        if mode in (
            "queue",
            "queueinc",
            "noready",
            "empty",
            "opposed",
            "balanced",
            "quiet",
        ):
            sign = 1 if current == previous else -1
            diff = y["count"][i] * sign
            active = y["active"][i] * sign
            pre = y["waiting"][i] * sign
            mask = {
                "queue": diff <= 0,
                "queueinc": diff <= 0,
                "noready": active <= 0,
                "empty": pre <= 0,
                "opposed": diff < 0,
                "balanced": diff <= 0 and active <= 0,
                "quiet": diff <= 0 and pre <= 0,
            }[mode]
            criterion = (
                ("increment" if mode == "queueinc" else "price145")
                if y["snapshot"][i] and mask
                else "default"
            )
        flip = choose(L, R, reuse, elapsed, criterion)
        if flip:
            last[sid] = when
        turns[i] = int(flip)
        pins[sid] = current ^ int(flip)
        assignment[i] = pins[sid]
        if mode == "default":
            assert int(old) == assignment[i] and flip == policy
            assert abs(min(elapsed, 86400.0) - age) < 2e-6
    return assignment, turns


def exposure(a, b, cap):
    # Sum excess row seconds over the specified limit. No queuing model.
    assert min(b - a) >= 0.0
    t = np.unique(np.r_[a, b])
    active = np.searchsorted(np.sort(a), t, side="right") - np.searchsorted(
        np.sort(b), t, side="right"
    )
    return float(np.diff(t) @ np.maximum(0.0, active[:-1] - cap) / 1.0e6)


def build(d, y, mode, cap):
    side, turns = reroute(d, y, mode)
    original = np.asarray(d["routes"])[:, 0].astype(int)
    rows = np.array([x[:6] for x in d["rows"]])
    changed = side != original
    orders = []
    totals = []
    results = dict(
        mode=mode,
        n=len(rows),
        changed=int(changed.sum()),
        flips=int(turns.sum()),
        direct=int((changed & (y["policy"] == 1)).sum()),
        home_events=int(((y["policy"] == 1) & (turns == 0)).sum()),
    )
    for k in (0, 1):
        idx = np.flatnonzero(side == k)
        idx = idx[np.argsort(y["start"][idx], kind="stable")]
        if mode == "default":
            assert np.array_equal(idx, np.flatnonzero(original == k))
        orders.append(idx)
        a, b, e = rows[idx, :3].T
        totals.append(
            [(e - b).sum() / 1.0e6, exposure(a, e, cap + 16), exposure(b, e, cap)]
        )
    total = np.array(totals)
    results.update(
        heavier=max(total[:, 0]), slots=total[:, 1].sum(), running=total[:, 2].sum()
    )
    return results, orders, changed


def load(folder, base, n):
    pair = json.loads((folder / (n + ".both")).read_bytes())
    y = dict(np.load(base / (n + ".gate.npz")))
    cap = 5 if n == "ex31-ppmu84-1" else 4
    sizes = {"bn76": (6614784, 411648), "br76": (7658240, 477184)}
    return pair, y, cap, sizes.get(n.split("-")[1][2:], (8849664, 137216))


if __name__ == "__main__":
    for n in sys.argv[3:]:
        d, y, cap, _ = load(Path(sys.argv[1]), Path(sys.argv[2]), n)
        for test in (
            "default",
            "queue",
            "queueinc",
            "noready",
            "empty",
            "opposed",
            "balanced",
            "quiet",
        ):
            line = build(d, y, test, cap)[0]
            print(n, test, *(round(x, 2) for x in list(line.values())[1:]))
