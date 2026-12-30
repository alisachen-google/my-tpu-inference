"""Compare token counters and sampled gaps for PP8 and the two VR200 anchors.

Run with Python 3.11+ and NumPy from the private experiment root. Pass the
private directory with feed30's NAME.feed.npy as --feed, and the directory
with the two public InferenceX art<ID>.zip files and --api JSON. The default
outputs contain aggregate numeric fields only. The selected TPU jobs also
need NAME.digest.json, NAME.{prefill,decode,decode2,...}.kv.json, NAME.audit,
NAME.perfetto.json and NAME.perfqueue.json in stall/, plus the timed server
logs and perreq/NAME.jsonl. Supply --west-logs with full, unfiltered
West8 server logs for the direct prefix counters. No cache, time or occupancy interpolation.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from decoder_gaps import sec
from dstat29 import lines, roles

JOBS = {
    "ex30-pp3c38-1": "j-7aa5c929-a7c2-41c8-a293",
    "f29-pp66-3": "j-e4580164-fa3c-4703-a0d6",
    "f29-pp58-3": "j-a62adcee-3682-47d9-bf07",
    "ex30-pp4a62-1": "j-a93afa22-d45a-49bf-8b79",
    "ex30-j4ctl62-1": "j-7193c9e7-d65d-472f-9d53",
    "ex30-pp3b80-1": "j-0111413c-03e3-4bd5-bb6a",
    "f29-pp72-3": "j-4e38ba21-ea7e-4aa9-a4f2",
    "ex30-pp4b60-1": "j-6220cd54-8d69-468b-b8de",
    "ex30-j4on62-1": "j-70a68afd-1219-49f5-886a",
    "f28-pp56-1": "j-c3f05618-31d4-4d5b-a63c",
}

# InferenceX workflow 50357316944, attempt 2
ANCHORS = {
    "449971": (
        17263302777,
        "f8a8c965bdd5757f7fe08c9e89bf5b6dbd1f7c795506236a51a1b4f4ec1697cd",
    ),
    "449968": (
        17272597055,
        "412b33206f71f7778b7315c297536334bbb93678d949663f69d318374b88ead1",
    ),
}


def profile(data):
    totals = Counter()
    for line in data:
        obj = json.loads(line)
        d = obj["metadata"]
        if d["benchmark_phase"] != "profiling":
            continue
        assert not d.get("was_cancelled")
        m = obj["metrics"]

        def value(k, m=m):
            return (m.get(k) or {}).get("value") or 0

        size = value("input_sequence_length")
        prompt = value("usage_prompt_tokens") or size
        hit = value("usage_prompt_cache_read_tokens")
        assert size > 0 and 0 <= hit <= prompt
        totals.update(
            n=1,
            prompt=prompt,
            size=size,
            cached=hit,
            output=value("output_sequence_length"),
            decode_ms=value("decode_duration"),
        )
    return totals


def write(path, rows):
    with Path(path).open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for d in rows:
            w.writerow(
                {
                    k: round(v, 5) if isinstance(v, (np.floating, float)) else v
                    for k, v in d.items()
                }
            )


def vr200(folder, record):
    mid = str(record["id"])
    aid, sha = ANCHORS[mid]
    path = folder / f"art{aid}.zip"
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == sha
    with zipfile.ZipFile(path) as z:

        def find(name):
            (member,) = [n for n in z.namelist() if n.split("/")[-1] == name]
            return z.open(member)

        with io.TextIOWrapper(find("server_metrics_export.csv")) as f:
            rows = [
                a for a in csv.reader(f) if len(a) >= 5 and a[2].startswith("trtllm_")
            ]
        with find("profile_export.jsonl") as f:
            client = profile(f)
    decode = {a[0] for a in rows if a[2] == "trtllm_kv_transfer_bytes"}
    prefill = {a[0] for a in rows if a[2] == "trtllm_prompt_cache_hit_tokens"}
    assert decode.isdisjoint(prefill) and len(decode) == 2

    def series(side, name, tier=None):
        return [
            a
            for a in rows
            if a[0] in side
            and a[2] == "trtllm_" + name
            and (tier is None or a[13] == tier)
        ]

    def total(side, name, tier=None):
        data = series(side, name, tier)
        assert len(data) == len(side) and all(a[1] == "counter" for a in data)
        return sum(int(float(a[4])) for a in data)

    def gauge(side, name):
        data = series(side, name)
        assert len(data) == len(side) and all(a[1] == "gauge" for a in data)
        return np.mean([float(a[4]) for a in data])

    def histogram(side, name):
        data = series(side, name)
        assert len(data) == len(side) and all(a[1] == "histogram" for a in data)
        assert sum(int(a[4]) for a in data) == client["n"]
        return sum(float(a[6]) for a in data) / client["n"]

    gpu, host, remote = [
        total(prefill, "prompt_cache_hit_tokens", k)
        for k in ("gpu", "host", "host_remote")
    ]
    hits = total(prefill, "prompt_cached_tokens")
    prompt = total(prefill, "prompt_tokens")
    assert prompt == total(decode, "prompt_tokens") == client["prompt"]
    # Independent tier counters have a small non-closing residual.
    # Keep it explicit, taking the verified client counter as the overall hit.
    residual = gpu + host + remote - hits
    assert abs(residual) / prompt < 0.0002
    assert hits == client["cached"]
    m = record["metrics"]
    return {
        "id": mid,
        "artifact": aid,
        "cc": record["conc"],
        "n": client["n"],
        "p90": m["p90_intvty"],
        "p_gpus": record["num_prefill_gpu"],
        "d_gpus": record["num_decode_gpu"],
        "input_mean": prompt / client["n"],
        "output_mean": client["output"] / client["n"],
        "prompt": prompt,
        "cached": hits,
        "gpu": gpu,
        "host": host,
        "remote": remote,
        "tier_excess": residual,
        "hit_pct": 100 * hits / prompt,
        "gpu_pct": 100 * gpu / prompt,
        "host_pct": 100 * host / prompt,
        "host_remote_pct": 100 * remote / prompt,
        "fresh_mean": (prompt - hits) / client["n"],
        "d_local_pct": 100 * total(decode, "prompt_cached_tokens") / prompt,
        "d_transfer_bytes": histogram(decode, "kv_transfer_bytes"),
        "d_transfer_ms": 1000 * histogram(decode, "kv_transfer_latency_seconds"),
        "p_queue_ms": 1000 * histogram(prefill, "request_queue_time_seconds"),
        "d_queue_ms": 1000 * histogram(decode, "request_queue_time_seconds"),
        "d_gen_per_worker": gauge(decode, "num_generation_requests"),
        "d_active_client_per_worker": client["decode_ms"]
        / 1000
        / m["duration_seconds"]
        / len(decode),
        "d_step_ms": 1000 * gauge(decode, "iteration_latency_seconds"),
        "accept_length": gauge(decode, "spec_decode_acceptance_length"),
        "mean_ttft_s": m["mean_ttft"],
        "p90_ttft_s": m["p90_ttft"],
        "total_per_gpu": m["tput_per_gpu"],
        "output_per_d_gpu": m["output_tput_per_gpu"],
        "output_per_all_gpu": m["output_tput_per_total_gpu"],
    }


def held_logs(path):
    pattern = rb"Raiden pipeline room (\d+): this decode holds (\d+) tokens, receives (\d+) pages"
    with gzip.open(path, "rb") as f:
        while data := f.read(2097152):
            data += f.readline()
            for m in re.finditer(pattern, data):
                prefix = data[data.rfind(b"\n", 0, m.start()) + 1 : m.start()]
                if b"TP0 " in prefix:
                    yield prefix[12:20].decode(), *[s.decode() for s in m.groups()]


def pp8(n, feed, cached, west_logs=None):
    def output(suffix):
        return Path(f"stall/{n}.{suffix}")

    def load(suffix):
        return json.loads(output(suffix + ".json").read_text())

    d = load("digest")
    a, b = map(sec, output("collect.txt").read_text().split()[2:5:2])
    with Path(f"perreq/{n}.jsonl").open("rb") as f:
        u = profile(f)
    assert u["n"] == d["good"] and b > a + 600
    x = load("prefill.kv")
    new, hbm, host = x["prefix"]
    denominator = new + hbm + host
    offers = [
        tuple(map(int, m))
        for m in re.findall(
            r"offers matched (\d+), not stored (\d+), no window (\d+)",
            output("audit").read_text(),
        )
    ]
    engines = list(roles(n))
    assert len(engines) == len(offers)
    server = np.sum([load(k + ".kv")["land"]["sums"] for k in engines], axis=0)
    rooms, _, pages = server[:3]
    held = {}
    accept = []
    west = n.startswith(("f28-", "f29-")) and west_logs is not None
    extracts = feed / "full34" if west else feed
    for k in engines:
        if cached:
            rows = [
                s.split()
                for s in (extracts / f"{n}.{k}.reuse34").read_text().splitlines()
            ]
        else:
            path = output(k + ".gz")
            rows = held_logs(west_logs / path.name if west else path)
        for stamp, room, known, got in rows:
            if not a <= sec(stamp) < b:
                continue
            assert room not in held and int(known) % 256 == 0
            held[room] = int(known)
        for line in lines(n, k):
            if a <= sec(line[12:20]) < b and (
                m := re.search(r"accept len: ([0-9.]+)", line)
            ):
                accept.append(float(m[1]))
    trace = load("perfetto")
    depth = load("perfqueue")
    deep, busy = depth["5+"][:2]
    seconds, pbusy = depth["full"][:2]
    dtracks = [f[2] for k, v in trace.items() if k != "0-0" for f in v["track"]]
    assert len(dtracks) == len(engines) * 8
    p = np.load(feed / (n + ".feed.npy"))
    p = p[(p[:, 0] >= a + 300) & (p[:, 0] < b - 300)]
    z = p[:, 7:].reshape(len(p), len(engines), 9)
    running, _pre, xf, ready = z.transpose(2, 0, 1)[:4]
    cap = running.max()
    assert cap == int(cap)
    vacancy = cap - running
    available = ready > 0
    waiting = (~available) & (xf > 0)

    def portion(mask):
        return 100 * (vacancy * mask).sum() / vacancy.sum()

    return {
        "job": JOBS[n],
        "name": n,
        "p90": d["p90"],
        "n": u["n"],
        "decoders": len(engines),
        "input_mean": u["prompt"] / u["n"],
        "output_mean": u["output"] / u["n"],
        "prompt": u["prompt"],
        "input_size": u["size"],
        "cached": u["cached"],
        "client_hit_pct": 100 * u["cached"] / u["prompt"],
        "ceiling_pct": d["ceiling"],
        "new_mean": (u["prompt"] - u["cached"]) / u["n"],
        "p_total_cnt": denominator,
        "p_hbm_pct": 100 * hbm / denominator,
        "p_host_pct": 100 * host / denominator,
        "p_new_pct": 100 * new / denominator,
        "p_host_mean": host / u["n"],
        "d_rooms": int(rooms),
        "d_pages": int(pages),
        "d_transfer_tokens": 256 * pages / rooms,
        "d_landing_est_pct": 100 * (1 - 256 * pages * u["n"] / rooms / u["prompt"]),
        "d_held_logged": len(held) or None,
        "d_held_pct": 100 * sum(held.values()) / u["prompt"] if held else None,
        "d_offer_pct": 100 * sum(t[0] for t in offers) / sum(map(sum, offers)),
        "p_fwd_pct": 100 * pbusy,
        "p_deep_s": deep,
        "p_deep_fwd_pct": 100 * busy,
        "p_deep_uncovered_s": deep * (1 - busy),
        "p_deep_uncovered_pct": 100 * deep * (1 - busy) / seconds,
        "d_non_fwd_pct": 100 - np.mean(dtracks),
        "cap": int(cap),
        "matched_s": len(p),
        "matched_pct": 100 * len(p) / (b - a - 600),
        "sampled_live": running.mean(),
        "d_vacant_pct": 100 * vacancy.mean() / cap,
        "d_vacant_row_s": vacancy.sum(),
        "vacant_ready_pct": portion(available),
        "vacant_xfer_no_ready_pct": portion(waiting),
        "vacant_xfer_no_ready_pbusy80_pct": portion(waiting & (p[:, 1, None] > 0.80)),
        "accept_log_sample": np.mean(accept) if accept else None,
        "d_active_client_per_worker": u["decode_ms"] / 1000 / d["secs"] / len(engines),
        "mean_ttft_s": d["ttft"],
        "p90_ttft_s": d["ttft90"],
        "total_per_active": d["tpc"],
        "output_per_active": u["output"] / d["secs"] / (4 * (len(engines) + 1)),
        "output_per_d_chip": u["output"] / d["secs"] / (4 * len(engines)),
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--api", type=Path)
    a.add_argument("--vr-dir", type=Path)
    a.add_argument("--feed", type=Path)
    a.add_argument("--west-logs", type=Path)
    a.add_argument(
        "--cached", action="store_true", help="reuse private extracts of held_logs"
    )
    a.add_argument("--output", type=Path, required=True)
    args = a.parse_args()
    if args.api:
        api = {str(v["id"]): v for v in json.loads(args.api.read_text())}
        write(
            args.output / "VR200_CACHE_DEC30.csv",
            [vr200(args.vr_dir, api[k]) for k in ANCHORS],
        )
    if args.feed:
        write(
            args.output / "PP8_CACHE_BUBBLE_DEC30.csv",
            [pp8(n, args.feed, args.cached, args.west_logs) for n in JOBS],
        )


if __name__ == "__main__":
    main()
