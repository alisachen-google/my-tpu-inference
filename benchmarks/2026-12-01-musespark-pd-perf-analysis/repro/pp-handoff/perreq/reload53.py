"""Join completed requests with D's explicit nonempty prefix log and locked HBM.

Private cache under --scratch. Results contain only aggregates. Assumes
single-day UTC profiles and unchanged log grammar; missing hold lines are
an estimate of zero hits, not an observation. Compare reconstructed counts
against independent periodic hardware landing totals, whose boundaries differ.
"""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
import numpy as np

from decoder_gaps import sec
from turn_eviction import routes


def collect(n, suffix, folder):
    cache = folder / f"{n}.{suffix}.holds53.json"
    if cache.exists():
        return json.loads(cache.read_text())
    hold = re.compile(
        rb"Raiden pipeline room (\d+): this decode holds (\d+) tokens, receives (\d+) pages"
    )
    stats = re.compile(
        rb"#running-req: (\d+), #full token: (\d+), full token usage: ([\d.]+), #window_\d+ token: (\d+), window_\d+ token usage: ([\d.]+), .*?pre-allocated usage: ([\d.]+), #prealloc-req: (\d+), #transfer-req: (\d+)"
    )
    tp0 = re.compile(
        rb"^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) TP0 PID\d+\] (?:Raiden pipeline room |Decode batch, ).*",
        re.M,
    )
    counts = []
    holds = {}
    with gzip.open(f"stall/{n}.{suffix}.gz", "rb") as f:
        while data := f.read(2**21):
            data += f.readline()
            for m in tp0.finditer(data):
                stamp = sec(m[1].decode())
                if h := hold.search(m[0]):
                    key = h[1].decode()
                    assert key not in holds and int(h[2]) > 0 and int(h[2]) % 256 == 0
                    holds[key] = [stamp, int(h[2]), int(h[3])]
                elif s := stats.search(m[0]):
                    counts.append([stamp, *map(float, s.groups())])
    assert holds and counts
    cache.write_text(json.dumps([holds, counts]))
    return holds, counts


def summarize(v):
    return [
        round(float(z), 3)
        for z in np.percentile(v, [10, 50, 90, 99, 100], axis=0).ravel()
    ]


def analyze(n, folder, events):
    a, b = map(sec, Path("stall", n + ".collect.txt").read_text().split()[2:5:2])
    assert b > a + 600
    records, marks, samples = {}, [], []
    out = {}
    for i, k in enumerate(("decode", "decode2")):
        holds, stats = collect(n, k, folder)
        for room, (stamp, have, recv) in holds.items():
            assert room not in records
            records[room] = (i, stamp, have, recv)
        samples.extend(row for row in stats if a + 300 <= row[0] < b - 300)
        marks.append(
            json.loads(Path("stall", n + "." + k + ".kv.json").read_text())["land"][
                "sums"
            ]
        )
    v = np.array(samples)
    out["sample"] = dict(
        n=len(v),
        **{
            key: summarize(v[:, i])
            for i, key in enumerate(
                [
                    "sec",
                    "active",
                    "locked",
                    "locked_pct",
                    "window",
                    "window_pct",
                    "reserved_pct",
                    "prealloc",
                    "xfer",
                ]
            )
            if i
        },
    )
    out["landing"] = np.sum(marks, axis=0).tolist()
    client = Path("perreq", n + ".jsonl")
    mapping = routes(client, events / n / "router.log")
    return out, client, records, mapping


def attribution(client, records, mapping, page=256):
    """A same-session previous prompt gives an upper bound, never an exact LCP."""
    prior = {}
    destinations = {}
    missing = 0
    groups = defaultdict(Counter)
    seen = set()
    links = Counter()
    with client.open() as f:
        rows = [json.loads(line) for line in f]
    for obj in sorted(rows, key=lambda o: o["metadata"]["request_start_ns"]):
        d = obj["metadata"]
        if d["benchmark_phase"] != "profiling" or d.get("was_cancelled"):
            continue
        request = d["request_start_ns"]
        route = mapping.get(request / 1e9)
        if not route:
            missing += 1
            continue
        room = str(route["room"])
        assert room not in seen
        seen.add(room)
        dest = route["decision"]
        m = obj["metrics"]

        def metric(k, m=m):
            return int((m.get(k) or {}).get("value") or 0)

        size = metric("usage_prompt_tokens") or metric("input_sequence_length")
        cached = metric("usage_prompt_cache_read_tokens")
        if room in records:
            i, stamp, have, pages = records[room]
            assert destinations.setdefault(dest, i) == i
            links[
                page * pages + have >= size and page * pages + have < size + page
            ] += 1
        else:
            have = 0
            pages = (size + page - 1) // page
        assert size >= have and size >= cached
        key = d["x_correlation_id"]
        prev = prior.get(key)
        prior[key] = (d["request_end_ns"], dest, size, metric("output_sequence_length"))
        age = 0
        ceiling = 0
        if prev and prev[0] <= request:
            age = (request - prev[0]) / 1e9
            ceiling = min(cached, prev[2]) // page * page
            history = "same" if prev[1] == dest else "switch"
        else:
            history = "new"
        labels = ["total", history, route["policy"]]
        if history != "new":
            labels.append(history + ("_missing" if not have else "_held"))
            labels.append(
                history
                + "_"
                + next(
                    (str(s) for s in [1, 5, 15, 30, 60, 120, 300] if age <= s), "long"
                )
            )
        if size - have >= 65536:
            labels.extend(["large", history + "_large", route["policy"] + "_large"])
        for group in labels:
            groups[group].update(
                n=1,
                prompt=size,
                holds=bool(have),
                retained=have,
                recv=pages * page,
                raw=size - have,
                p_hit=cached,
                p_cached_extra=max(0, cached - have),
                recent_bound=max(0, ceiling - have),
                beyond_prev=int(history == "same" and have > prev[2]),
                beyond_prev_out=int(history == "same" and have > prev[2] + prev[3]),
                output_span=min(prev[3], max(0, have - prev[2]))
                if history == "same"
                else 0,
            )
    assert len(destinations) == len(set(destinations.values()))
    return dict(
        omitted=missing, aligned=links[True], different=links[False], group=groups
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--scratch", required=True, type=Path)
    p.add_argument("--events", required=True, type=Path)
    a = p.parse_args()
    out, client, holds, route = analyze(a.name, a.scratch, a.events)
    out.update(attribution(client, holds, route))
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
