"""Replay one logged choice at a time without carrying forward alternative load."""

import argparse
import csv
import hashlib
import importlib.util
import math
import random
import re
import tempfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import orjson

sources = {
    "original": (
        "parent.py",
        "57f1213424c53b5a4bc178b2ca1542408d44276a",
        "1bd84b52b48a80ef4b7b716aaac45a52507d8aca4fb4e23be78655f5ca2429fe",
    ),
    "cold": (
        "cold.py",
        "40881369a555a2339210eff20741aef9d81bde3e",
        "a5e4516f2277fbdd06cffbd21a0ae8a877dd5426cc5421100044584bae2f8a67",
    ),
    "ramp": (
        "ramp.py",
        "60be8d8850e62960a22dd933721573cbe54cc33a",
        "a7c0756c2c48c00fd115f40efe5599e347e543a1fc0d57be467feb707ea3f011",
    ),
    "recent": (
        "recent.py",
        "827cfefb656a5a3a5cb40bef1bb2acb7d7a86e70",
        "867a7401624f95336155548c7577c9904d6d18071af6aeb3d3341c1d730a8669",
    ),
    "reuse": (
        "reuse.py",
        "188252c433db7a3c5d6c7c7dd58675f4c25ca01a",
        "3087544ade926bf33275d1401fa8a15017465ea69870dad142f6051682430de0",
    ),
    "margin": (
        "margin_src.py",
        "7698dc5f4efe76e1a801f969e448d86d17a392ec",
        "d5d722661e97c3ba117162747f4a6e86984a9fab1d3b6350dffd0859d6c1ec81",
    ),
}


def load(path, tag, expected):
    # Execute the checked bytes, never an unverified adjacent bytecode cache.
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"unexpected policy source for {tag}")
    with tempfile.TemporaryDirectory() as clean:
        source = Path(clean) / path.name
        source.write_bytes(raw)
        spec = importlib.util.spec_from_file_location(tag, source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


clock_pattern = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+)\]")


def read_run(n):
    dec = defaultdict(list)
    with open(f"stall/{n}.router.log", encoding="utf8", errors="replace") as f:
        for line in f:
            if "routing decision {" not in line:
                continue
            v = orjson.loads(line.split("routing decision ")[1])
            if v["pool"] != "decode":
                continue
            t = (
                datetime.strptime(clock_pattern.search(line)[1], "%Y-%m-%d %H:%M:%S,%f")
                .replace(tzinfo=UTC)
                .timestamp()
            )
            dec[v["key"]].append((t, v))
    count = Counter()
    seen = set()
    observed = []
    with open(f"perreq/{n}.jsonl", "rb") as f:
        for raw in f:
            row = orjson.loads(raw)
            m = row["metadata"]
            a = row["metrics"]
            if m["benchmark_phase"] != "profiling" or m["was_cancelled"]:
                continue
            count["client"] += 1
            start = m["request_start_ns"] * 1e-9
            end = m["request_end_ns"] * 1e-9
            first = start + a["time_to_first_token"]["value"] / 1000
            opts = [
                w
                for w in dec[m["x_correlation_id"]]
                if start - 0.005 <= w[0] <= first + 0.005
            ]
            if len(opts) != 1 or opts[0][1]["room"] in seen:
                count["unmatched"] += 1
                continue
            t, v = opts[0]
            seen.add(v["room"])
            if v["load_name"] != "decode_resident_kv":
                raise ValueError("load metric")
            if v["policy"] == "fallback_overloaded":
                count["spills"] += 1
                if v["rejection"] != "primary:load":
                    raise ValueError("hard guardrail observed")
            inp, output, hit, kb = [
                a[k]["value"]
                for k in (
                    "input_sequence_length",
                    "output_sequence_length",
                    "usage_prompt_cache_read_tokens",
                    "http_req_data_sent",
                )
            ]
            if not (0 <= hit < inp and hit % 256 == 0 and math.isfinite(kb) and kb > 0):
                raise ValueError("client fields")
            v.update(
                inp=inp,
                hit=hit,
                out=output,
                size=kb * 1024,
                start=start,
                end=end,
                dispatch=t,
                turn=tuple(
                    m[k]
                    for k in (
                        "conversation_id",
                        "turn_index",
                        "source_trace_id",
                        "source_outer_idx",
                        "agent_depth",
                    )
                ),
                new=inp - hit,
                work=(inp - hit) * (inp + hit + 1) // 2,
            )
            observed.append(v)
    prior = {}
    last = {}
    ready = []
    for v in sorted(observed, key=lambda w: w["dispatch"]):
        key = v["key"]
        v["last"] = last.get(key)
        if v["policy"] == "fallback_overloaded":
            last[key] = v["dispatch"]
        old = prior.get(key)
        prior[key] = v
        if not old or v["policy"] not in ("sticky", "fallback_overloaded"):
            continue
        if old["dispatch"] >= v["dispatch"]:
            raise ValueError("ambiguous chronology")
        if (
            old["decision"] not in dict(v["sampled_references"])
            or len(v["sampled_references"]) != 2
        ):
            continue
        if (old["decision"] == v["decision"]) != (v["policy"] == "sticky"):
            raise ValueError("unexpected pin change")
        v["prior"] = old
        ready.append(v)
    return count, ready, observed


def replay(mod, v, estimate):
    old = v["prior"]
    owner = old["decision"]
    scores = dict(v["sampled_references"])
    (peer,) = set(scores) - {owner}
    a = estimate(old)
    b = estimate(v)
    clock = old["dispatch"]
    loads = mod.EngineLoads(clock=lambda: clock)
    conf = mod.DECODE_POOL._replace(
        load_metric=mod.METRIC_DECODE_RESIDENT_KV,
        guardrails=(("num_waiting_reqs", 128),),
        spillover_gate=mod.SpilloverGate(1.25, 1000000, 500000),
        rehome_cooldown_secs=60.0,
    )
    pol = mod.SessionAffinityPolicy(loads=loads, decode_pool=conf, rng=random.Random(4))
    pol._decode_sessions.pin("s", owner)
    loads.record_session_footprint("s", owner, a)
    if v["last"] is not None:
        pol._decode_rehome_times["s"] = v["last"]
    clock = v["dispatch"]
    for url, current in scores.items():
        rem = current - loads.get_effective(url, conf.load_metric)
        if rem < 0:
            raise ValueError((current, rem))
        loads.update(url, {"num_used_tokens": rem})
        if abs(loads.get_effective(url, conf.load_metric) - current) > 0.01:
            raise ValueError("load mismatch")
    _, decision = pol.select(
        prefill_urls=["P"], decode_urls=[owner, peer], routing_key="s", est_tokens=b
    )
    return decision.policy


names = [
    "f29-pp66-8",
    "f29-pp66-4",
    "f29-pp66-3",
    "f29-spep66-8",
    "exos-mt62",
    "exos-nc70",
    "exos-ms76",
    "exos-mu84",
]


def exp_run(n, mods):
    count, ready, _ = read_run(n)

    def same(z):
        return z["inp"]

    invalid = [v for v in ready if replay(mods["original"], v, same) != v["policy"]]
    spills = [v for v in ready if v["policy"] == "fallback_overloaded"]
    print(n, dict(count), len(ready), len(invalid), len(spills), flush=True)
    if invalid:
        raise ValueError("historical rule not recovered")
    rows = []
    for scale in [1.0, 0.9, 0.8, 0.7, 0.5]:

        def estimate(z, frac=scale):
            return int(frac * z["size"] / 4)

        selected = {}
        for tag, mod in mods.items():
            take = [v for v in spills if replay(mod, v, estimate) == "sticky"]
            if tag == "original" and take:
                raise ValueError("unexpected control spill")
            selected[tag] = {v["room"] for v in take}
            if tag == "ramp" and not selected["cold"] <= selected["ramp"]:
                raise ValueError("not monotone")
            misses = [v for v in take if v["hit"] == 0]
            row = {
                "run": n,
                "arm": tag,
                "size_scale": scale,
                "requests": count["client"],
                "resolved": count["client"] - count["unmatched"],
                "validated": len(ready),
                "all_spills": count["spills"],
                "eligible_spills": len(spills),
                "changed": len(take),
                "zero_hit": len(misses),
                "zero_hit_tokens": sum(v["inp"] for v in misses),
                "zero_hit_pairs": sum(v["work"] for v in misses),
                "had_hits": sum(v["inp"] for v in take if v["hit"]),
                "new_tokens": sum(v["new"] for v in take),
                "new_pairs": sum(v["work"] for v in take),
            }
            rows.append(row)
    return rows, age_rows(n, ready)


def output(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def age_rows(n, ready):
    """Use client idle seconds for the cohort, not the dispatch gap in MiniLB."""
    rows = []
    for a, b in [(0, 45), (45, 150), (150, math.inf)]:
        for policy in ("sticky", "fallback_overloaded"):
            group = [
                r
                for r in ready
                if r["policy"] == policy
                and min(r["inp"], r["prior"]["inp"]) >= 131072
                and a <= r["start"] - r["prior"]["end"] < b
            ]
            rows.append(
                {
                    "run": n,
                    "policy": policy,
                    "idle_s_min": a,
                    "idle_s_max": b,
                    "count": len(group),
                    "zero_hits": sum(e["hit"] == 0 for e in group),
                    "input_tokens": sum(e["inp"] for e in group),
                    "new_tokens": sum(e["new"] for e in group),
                    "zero_hit_tokens": sum(e["inp"] for e in group if not e["hit"]),
                }
            )
    return rows


def read_client(n):
    """Include all successful profiling responses even without a router match or ITL."""
    out = {}
    with open(f"perreq/{n}.jsonl", "rb") as f:
        for raw in f:
            row = orjson.loads(raw)
            m = row["metadata"]
            if m["benchmark_phase"] != "profiling" or m["was_cancelled"]:
                continue
            k = tuple(
                m[x]
                for x in (
                    "conversation_id",
                    "turn_index",
                    "source_trace_id",
                    "source_outer_idx",
                    "agent_depth",
                )
            )
            i, o, h, t = [
                row["metrics"][x]["value"]
                for x in (
                    "input_sequence_length",
                    "output_sequence_length",
                    "usage_prompt_cache_read_tokens",
                    "time_to_first_token",
                )
            ]
            if not (0 <= h < i and h % 256 == 0) or k in out:
                raise ValueError("invalid or duplicate client record")
            out[k] = (i, o, h, i - h, (i - h) * (i + h + 1) // 2, t)
    return out


def comparisons():
    runs = {n: read_client(n) for n in names[:4]}
    result = []
    for left, right in (
        (names[0], names[3]),
        (names[1], names[3]),
        (names[2], names[3]),
        (names[0], names[1]),
        (names[0], names[2]),
    ):
        a, b = runs[left], runs[right]
        both = sorted(a.keys() & b.keys(), key=repr)
        for same in (False, True):
            eligible = [k for k in both if not same or a[k][0] == b[k][0]]
            for threshold in (1, 8192, 65536):
                for label in ("all", "left_lower", "left_higher", "within"):

                    def group(k, limit=threshold, a=a, b=b):
                        d = a[k][2] - b[k][2]
                        return (
                            "left_higher"
                            if d >= limit
                            else "left_lower"
                            if d <= -limit
                            else "within"
                        )

                    keys = [k for k in eligible if label == "all" or label == group(k)]
                    row = {
                        "left": left,
                        "right": right,
                        "same_input_length": int(same),
                        "threshold": threshold,
                        "hit_group": label,
                        "count": len(keys),
                        "input_different": sum(a[k][0] != b[k][0] for k in keys),
                        "input_max_delta": max(
                            (abs(a[k][0] - b[k][0]) for k in keys), default=0
                        ),
                        "output_different": sum(a[k][1] != b[k][1] for k in keys),
                    }
                    for side, items in [("left", a), ("right", b)]:
                        row[side + "_zero_hits"] = sum(items[k][2] == 0 for k in keys)
                        row[side + "_new_tokens"] = sum(items[k][3] for k in keys)
                        row[side + "_causal_pairs"] = sum(items[k][4] for k in keys)
                        row[side + "_ttft_sum_ms"] = round(
                            math.fsum(items[k][5] for k in keys), 3
                        )
                    result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "policies",
        type=Path,
        help="Directory of six unmodified mini_lb_policy modules. Verify against the pinned Git revisions before use.",
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    modules = {
        tag: load(args.policies / name, tag, digest)
        for tag, (name, _, digest) in sources.items()
    }
    rows = []
    ages = []
    for n in names:
        price, age = exp_run(n, modules)
        rows.extend(price)
        ages.extend(age)
    args.output.mkdir(parents=True, exist_ok=True)
    output(rows, args.output / "PP8_REHOME_JAN02.csv")
    output(ages, args.output / "PP8_REHOME_AGE_JAN02.csv")
    output(comparisons(), args.output / "PP8_REHOME_PAIRS_JAN02.csv")


if __name__ == "__main__":
    main()
