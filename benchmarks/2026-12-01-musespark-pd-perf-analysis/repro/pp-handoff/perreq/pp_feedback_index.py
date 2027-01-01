"""Private per-event inputs for controlled MiniLB replay. Never publish the index."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from pp_route_bracket import bounded_routes


def build(profile, router, index):
    mapped = bounded_routes(profile, router, include_time=True)
    pair = json.loads(index.with_suffix(".both").read_bytes())
    with np.load(index.with_suffix(".gate.npz")) as data:
        starts = {float(stamp): i for i, stamp in enumerate(data["start"])}
        assert len(starts) == len(pair["routes"])
    meta = {}
    devices = {}
    missing = Counter()
    with profile.open() as f:
        for line in f:
            obj = json.loads(line)
            d = obj["metadata"]
            t = d["request_start_ns"] / 1e9
            prompt = (
                (obj.get("metrics") or {}).get("input_sequence_length") or {}
            ).get("value", 0)
            if t not in mapped or not prompt:
                missing[d["benchmark_phase"]] += 1
                continue
            info = mapped[t]
            idx = starts.pop(t * 1e6, -1)
            if idx >= 0:
                side, stamp, policy, old, new, age = pair["routes"][idx]
                assert pair["rows"][idx][3] == prompt
                assert abs(info["decision_ns"] / 1e3 - stamp) < 0.5
                assert devices.setdefault(info["decision"], int(side)) == int(side)
            assert info["room"] not in meta
            meta[info["room"]] = (prompt, idx, info["decision_ns"])
    assert not starts and len(devices) == 2
    clock = []
    sessions = {}
    cold = 0
    last = {}
    with router.open(errors="replace") as f:
        for line in f:
            if '"pool":"decode"' not in line or '{"room"' not in line:
                continue
            r = json.JSONDecoder().raw_decode(line[line.index('{"room"') :])[0]
            if r["room"] not in meta:
                missing["no_prompt"] += 1
                continue
            p, i, now = meta.pop(r["room"])
            sid = sessions.setdefault(r["key"], len(sessions))
            side = devices[r["decision"]]
            policy = {
                "fallback_no_affinity": -1,
                "sticky": 0,
                "fallback_overloaded": 1,
            }[r["policy"]]
            ref = r["sampled_references"]
            scores = {devices[k]: v for k, v in ref}
            assert (
                len(ref) == len(scores) == 2 and r["load_name"] == "decode_resident_kv"
            )
            if policy < 0:
                assert scores[side] == min(scores.values())
                assert sid not in last
            elif sid not in last:
                cold += 1
            else:
                assert (last[sid] ^ side) == policy
            last[sid] = side
            if i >= 0:
                assert int(pair["routes"][i][2]) == policy
            clock.append(
                [
                    now // 1_000_000,
                    sid,
                    side,
                    policy,
                    p,
                    scores[0],
                    scores[1],
                    devices[ref[0][0]],
                    i,
                ]
            )
    assert not meta
    events = np.array(clock)
    assert np.all(np.diff(events[:, 0]) >= 0)
    return events, missing, cold


if __name__ == "__main__":
    src, logs, out = map(Path, sys.argv[1:4])
    for n in sys.argv[4:]:
        e, m, cold = build(
            Path("perreq", n + ".jsonl"), logs / n / "router.log", src / n
        )
        print(
            n,
            len(e),
            int((e[:, -1] >= 0).sum()),
            dict(m),
            cold,
            "ties",
            int((e[:, 5] == e[:, 6]).sum()),
            "min",
            round(e[:, 5:7].min()),
            flush=True,
        )
        np.save(out / (n + ".route.npy"), e)
