"""Integrate TPU program intervals over physical serving chips.

Use untouched Exos trace files, matching client exports and the same clock.
Two tensor cores share each chip. Split identifiers apply to these profiles
only. Time outside recorded programs is residual, including waits, drain,
potential measurement omissions and workload-dependent idle capacity.
"""

import gzip
import os
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import orjson

from target_mix import extract

AGG = "peer-long48ex"
PP = ("ex29-ppk80-1", "ex29-ppo80-1", "ex29-ppf80-1")


@lru_cache(None)
def client(name):
    data, _ = extract(name + ".r28")
    return list(data.values())


def window(name):
    rows = client(name)
    return min(q.start for q in rows), max(q.end for q in rows)


@lru_cache(None)
def label(role, name):
    if role == "U":
        if name.startswith("ops_L1933_split"):
            i = int(name.split("split")[1].split("_")[0])
            if i in (23, 24):
                return "P"
            assert 0 < i < 17, i
            return "target"
        if name.startswith("ops_L483_split"):
            return "draft"
    else:
        if name.startswith(("unquant_", "muse_spark_")) and name.endswith("_fwd"):
            return "P" if role == "P" else "target"
        if name.startswith("dflash_draft_worker_"):
            return "draft"
    if name.startswith(("block_spec_worker_", "spec_ops_")):
        return "spec"
    return "other"


def capture(name, observer=None, *, single_host_trace=None):
    """Read either an explicit unified trace or a conventional client pair."""
    single_host = name == AGG or single_host_trace is not None
    path = (
        Path("peer-cmp-real-trace.json.gz")
        if name == AGG
        else Path(os.environ["BASE"], "stall", name + ".trace.json.gz")
    )
    if single_host_trace is not None:
        path = Path(single_host_trace)
    with gzip.open(path, "rb") as f:
        data = orjson.loads(f.read())
    if isinstance(data, dict):
        data = data["traceEvents"]
    tracks = {}
    for e in data:
        if e.get("name") != "thread_name" or not re.fullmatch(
            r"tpu-execution:.*_TC[01]", e["args"]["name"]
        ):
            continue
        proc = e["pid"]
        # West8 embeds the pod name in a path. Exos emits the worker name alone.
        prefill = re.search(r"(?:^|[-/])sglang-server-0-0-", str(proc))
        role = "U" if single_host else ("P" if prefill else "D")
        tracks[proc, e["tid"]] = role, e["args"]["name"]
    assert Counter(r for r, t in tracks.values()) == (
        {"U": 8} if single_host else {"P": 8, "D": 16}
    )
    windows = {name: window(name)}
    if name == AGG:
        for pilot in PP[:2]:
            lo, hi = window(pilot)
            assert windows[name][0] < lo < hi < windows[name][1]
            windows[pilot] = lo, hi
    intervals = defaultdict(list)
    left, right = window(name)
    lo = int(left * 1e6)
    hi = int(right * 1e6)
    for e in data:
        if e.get("ph") != "X":
            continue
        key = e["pid"], e["tid"]
        if key not in tracks:
            continue
        start = e["ts"]
        finish = start + e["dur"]
        if finish <= lo or start >= hi:
            continue
        role = tracks[key][0]
        intervals[key].append((start, finish, label(role, e["name"])))
    del data
    assert set(tracks) == set(intervals)
    for seq in intervals.values():
        seq.sort()
    if observer is not None:
        observer(name, intervals, tracks)
    out = {}
    for spec, (t0, t1) in windows.items():
        lo, hi = t0 * 1e6, t1 * 1e6
        counts = Counter()
        times = Counter()
        outside = Counter()
        workers = {}
        overlap = Counter()
        for key, seq in intervals.items():
            role = tracks[key][0]
            prev = lo
            stats = Counter()
            for start, finish, kind in seq:
                if finish <= lo or start >= hi:
                    continue
                u, v = max(lo, start), min(hi, finish)
                overlap[role] += max(0, min(v, prev) - u)
                dt = max(0, v - max(u, prev))
                counts[kind] += 1
                stats[kind] += dt
                prev = max(prev, v)
            total = sum(stats.values())
            assert total > 0 and total <= hi - lo + 1
            times.update(stats)
            outside[role] += hi - lo - total
            workers.setdefault(key[0], []).append(round(total / 1e6, 4))
        print(
            spec,
            "roles, interval overlap us and worker program s",
            dict(overlap),
            [sorted(w)[::7] for w in workers.values()],
            flush=True,
        )
        assert not sum(overlap.values()), overlap
        if spec == name and name == AGG:
            assert counts["P"] == 3349 * 8
        out[spec] = {
            "ops": times,
            "outside": outside,
            "overlap": overlap,
            "counts": counts,
            "worker": workers,
        }
    return out


def volume(name, t0, t1, by):
    outputs = 0
    total = 0
    matched = 0
    for q in client(name):
        if by == "end":
            weight = float(t0 <= q.end <= t1)
        elif by == "start":
            weight = float(t0 <= q.start < t1)
        elif by == "stream":
            start = min(q.end, q.start + q.ttft)
            if q.end > start:
                weight = max(0, min(t1, q.end) - max(t0, start)) / (q.end - start)
            else:
                weight = float(t0 <= q.end <= t1)
        else:
            raise ValueError(by)
        outputs += q.output * weight
        total += q.total * weight
        matched += weight
    return outputs, total, matched


def account(name, spec, raw, by="end", count="output"):
    t0, t1 = window(spec)
    outputs, total, matches = volume(name, t0, t1, by)
    tokens = outputs if count == "output" else total
    chips = 4 if "U" in raw["outside"] else 12
    rate = tokens / ((t1 - t0) * chips)
    result = {
        key: raw["ops"].get(key, 0) / (2 * tokens)
        for key in ["P", "target", "draft", "spec", "other"]
    }
    for k in ("P", "D", "U"):
        result[k + "_residual"] = raw["outside"].get(k, 0) / (2 * tokens)
    if chips == 12:
        result["P_other"] = (
            4e6 * (t1 - t0) / tokens - result["P_residual"] - result["P"]
        )
        result["other"] -= result["P_other"]
        assert min(result.values()) >= -1e-4
    assert abs(sum(result.values()) - 1e6 / rate) < 0.001
    print(
        name,
        spec,
        by,
        count,
        "n, tokens, tok/s/chip, chip us/token",
        *(round(v, 4) for v in (matches, tokens, rate, sum(result.values()))),
        flush=True,
    )
    print(" ".join(f"{k}={v:.4f}" for k, v in result.items()), flush=True)
    return result


def decompose(reference, candidate):
    rates = []
    for name, raw in [(AGG, reference), (PP[-1], candidate)]:
        rows = client(name)
        outputs = sum(q.output for q in rows)
        total = sum(q.total for q in rows)
        fresh = sum(q.new for q in rows)
        assert raw["counts"]["draft"] == raw["counts"]["target"]
        count = raw["counts"]["target"]
        assert count % 8 == 0
        print(
            name,
            "batches, output per worker batch, client fresh/output, total/output",
            count // 8,
            round(outputs * 8 / count, 4),
            round(fresh / outputs, 4),
            round(total / outputs, 4),
        )
        a = raw["ops"]
        chips = 4 if name == AGG else 12
        t0, t1 = window(name)
        rates.append(
            {
                "target": (a["target"] / count, count / (2 * outputs)),
                "draft": (a["draft"] / count, count / (2 * outputs)),
                "prefill": (a["P"] / (2 * fresh), fresh / outputs),
                "throughput": (outputs / (chips * (t1 - t0)), total / outputs),
            }
        )
    for label, u in rates[0].items():
        x, y = u
        v, w = rates[1][label]
        pieces = [(v - x) * (w + y) / 2, (w - y) * (v + x) / 2]
        assert abs(sum(pieces) - (v * w - x * y)) < 1e-5
        print(
            label,
            "reference, PP and midpoint contributions",
            *[round(t, 5) for t in (x, y, v, w, *pieces)],
        )


def run():
    single = capture(AGG)
    for name in [AGG, *PP]:
        raw = single[AGG] if name == AGG else capture(name)[name]
        account(name, name, raw)
        account(name, name, raw, count="total")
        if name in PP[:2]:
            for method in ("stream", "end", "start"):
                account(AGG, name, single[name], method)
        if name == PP[-1]:
            decompose(single[AGG], raw)


if __name__ == "__main__":
    run()
