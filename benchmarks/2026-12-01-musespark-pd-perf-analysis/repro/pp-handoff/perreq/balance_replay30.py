"""Replay a bounded ready-queue rule on the prompts of two routed decoders.

Use the serving checkout's admission helper. Model the time to finish the
observed work by fitting cycle durations separately for each live count.
Decisions have access to prompt lengths and order only, never future output.
No measured readiness times are available. Compare two proxies and keep
the exact same arrivals, prompt list and worker assignment for each policy.
Neither simulated throughput nor simulated P90 is a dashboard measurement.
"""

import argparse
import ast
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from satmodel30 import cost, fit, routed, saturated


def load_helper(root):
    path = root / "python/sglang/srt/disaggregation/decode.py"
    module = ast.parse(path.read_text())
    (func,) = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "_balanced_decode_joins"
    ]
    # All entries here are ordinary user requests. Unit tests on the full
    # scheduler separately check probes, priorities and pending host copies.
    ns = {"is_health_check_req": lambda req: False}
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(path), "exec"), ns)
    return ns[func.name]


def worker(rows, cfg, timing, select, target, window, lpf, *, observed=None, progress=None, clamp=False):
    # Intake order on one D is approximated by the client request start.
    # From that order LPF subtracts a penalty per intervening arrival.
    if observed is not None:
        assert not window
        rank = {id(t): observed[id(t)][0] for t in rows}
    else:
        rank = {id(t): i for i, t in enumerate(sorted(rows, key=lambda r: r.start))}
    queue = [
        SimpleNamespace(
            rid=str(i),
            index=i,
            arrival_seq=rank[id(t)],
            origin_input_ids=range(t.prompt),
            decode_join_bypasses=0,
        )
        for i, t in enumerate(rows)
    ]
    # Use the caller's actual queue clock when available. Older traces
    # have only the observed first token at the client.
    releases = [
        observed[id(t)][1] if observed is not None else t.start + t.ttft for t in rows
    ]
    assert releases == sorted(releases)
    releases = [r - releases[0] for r in releases]
    live, pending, rates, waits = [], [], [], []
    next_idx = 0
    overflow = elapsed = busy = 0.0
    altered = opportunity = joins = 0
    while live or pending or next_idx < len(rows):
        if not live and not pending and not window:
            elapsed = max(elapsed, releases[next_idx])
        slots = cfg.cap - len(live)
        while next_idx < len(rows):
            if window:
                if len(pending) >= slots + cfg.bypasses:
                    break
            elif releases[next_idx] > elapsed:
                break
            pending.append(queue[next_idx])
            next_idx += 1
        if lpf and pending:
            pending.sort(
                key=lambda r: r.arrival_seq * cfg.penalty - len(r.origin_input_ids)
            )
        chosen = pending[:slots]
        if 0 < slots < len(pending):
            opportunity += 1
            if target:
                result = select(
                    pending, [r[0] for r in live], slots, target, cfg.bypasses
                )
                assert len(result) == slots
                altered += int(result != chosen)
                chosen = result
        if chosen:
            joins += 1
            for row in chosen:
                pending.remove(row)
                entry = rows[row.index]
                if not window:
                    waits.append(elapsed - releases[row.index])
                live.append([row, elapsed, max(1, entry.output - 1)])
        n = len(live)
        assert 0 < n <= cfg.cap
        step = min(row[2] for row in live)
        tokens = sum(len(row[0].origin_input_ids) for row in live)
        fitted = tokens
        if clamp:
            lo, hi = timing[n][2:]
            fitted = min(max(fitted, lo * 1e6), hi * 1e6)
        seconds = step / cfg.al * cost(timing, n, fitted) * 0.001
        if not timing[n][2] <= tokens / 1e6 <= timing[n][3]:
            overflow += seconds
        busy += seconds * n
        elapsed += seconds
        carry = []
        for row, start, left in live:
            if left > step:
                carry.append([row, start, left - step])
            else:
                done = rows[row.index]
                if done.rate > 0:
                    rates.append(max(1, done.output - 1) / (elapsed - start))
        live = carry
        # Optional sensitivity test. Only pass completed work, after it ran.
        if progress is not None:
            progress(n, tokens, step)
    assert max(r.decode_join_bypasses for r in queue) <= cfg.bypasses
    if window and not lpf and not target:
        reference = saturated(rows, timing, cfg.cap, cfg.cap, 0, 0, cfg.al)
        np.testing.assert_allclose(rates, reference[0], rtol=1e-5)
        assert abs(elapsed - reference[1]) < 1e-5
    return rates, elapsed, busy, overflow, joins, opportunity, altered, waits


def run(cfg):
    helper = load_helper(cfg.checkout)
    array = np.load(cfg.data / (cfg.name + ".stable.npy"))
    timing = fit(array, cfg.cap, cfg.width)
    missed = []
    groups, _ = routed(cfg.name, cfg.events, missed)
    assert set(groups) == {0, 1}
    total = sum(row.total for chunk in groups.values() for row in chunk)
    for window in (True, False):
        for lpf in (False, True):
            for target in (0, *cfg.targets):
                runs = [
                    worker(chunk, cfg, timing, helper, target, window, lpf)
                    for chunk in groups.values()
                ]
                times = [w[1] for w in runs]
                waits = [v for w in runs for v in w[7]]
                rate = [v for w in runs for v in w[0]]
                result = {
                    "name": cfg.name,
                    "missing_routes": len(missed),
                    "cap": cfg.cap,
                    "readiness": "window" if window else "first_token",
                    "policy": "lpf" if lpf else "fifo",
                    "target": target,
                    "bypasses": cfg.bypasses,
                    "penalty": cfg.penalty if lpf else 0,
                    "p90": statistics.quantiles(rate, n=10, method="inclusive")[0],
                    "active_chip_total": total / 12 / max(times),
                    "live": sum(w[2] for w in runs) / sum(times),
                    "outside": sum(w[3] for w in runs) / sum(times),
                    "events": sum(w[4] for w in runs),
                    "choices": sum(w[5] for w in runs),
                    "changed": sum(w[6] for w in runs),
                    "added_queue_time_p90": float(np.quantile(waits, 0.9))
                    if waits
                    else None,
                }
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("events", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("name")
    parser.add_argument("cap", type=int)
    parser.add_argument("al", type=float)
    parser.add_argument("--width", type=int, default=131072)
    parser.add_argument("--targets", type=int, nargs="+", default=[196608])
    parser.add_argument("--penalty", type=int, default=4096)
    parser.add_argument("--bypasses", type=int, default=5)
    run(parser.parse_args())
