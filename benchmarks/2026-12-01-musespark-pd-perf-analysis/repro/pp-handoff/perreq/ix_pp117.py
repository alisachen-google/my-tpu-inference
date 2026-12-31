"""Rebuild a TPU7x PP survey from the public InferenceX REST API.

The scoreboard is live. Use an empty private cache for a fresh survey.
The figure can also be regenerated offline from the exported CSV. Treat
the model-specific axes independently. Do not infer scheduler settings
from frame rate or use this survey as a hardware speed comparison.
"""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = "https://inferencex.semianalysis.com/api/"


def public(cache, filename, endpoint, allow_missing=False, **params):
    f = cache / filename
    if not f.is_file():
        url = ROOT + endpoint + ("?" + urlencode(params) if params else "")
        req = Request(
            url,
            headers={"Accept": "application/json", "User-Agent": "TPU-PP-audit/1.0"},
        )
        try:
            with urlopen(req, timeout=95) as r:
                raw = r.read(85000000)
        except HTTPError as err:
            if allow_missing and err.code == 404:
                return None
            raise
        obj = json.loads(raw)
        if "error" in obj:
            raise ValueError(url)
        f.write_bytes(raw)
    return json.loads(f.read_bytes())


def summarize_point(v, d):
    m = v["metrics"]
    s = (d or {}).get("summary") or {}
    scope = (d or {}).get("scope") or {}
    rates = s.get("cacheHitRates") or {}
    if s.get("hardware") and (
        s["hardware"] != v["hardware"]
        or s["model"] != v["model"]
        or int(s["concurrency"]) != v["conc"]
        or s["date"] != v["date"]
    ):
        raise ValueError(f"Metadata mismatch for {v['id']}")
    verified = bool(
        s.get("tokenCoverageVerified")
        and scope.get("kind") == "service"
        and not scope.get("partial")
        and not scope.get("ratesUnavailable")
        and rates.get("basis") == "profiling-counters"
    )
    if not verified:
        rates = {}
    n = v["physical_chips"]
    if n != v["num_prefill_gpu"] + v["num_decode_gpu"] or not math.isclose(
        m["tput_per_gpu"] * n, m["total_tput_tps"], rel_tol=1e-5
    ):
        raise ValueError(f"Physical denominator mismatch for {v['id']}")

    def number(x):
        return round(x, 7) if isinstance(x, (float, int)) else None

    return dict(
        model=v["api_model"],
        raw_model=v["model"],
        point=v["id"],
        date=v["date"],
        framework=v["framework"],
        precision=v["precision"],
        pp=v["prefill_pp"],
        P=v["prefill_num_workers"],
        D=v["decode_num_workers"],
        prefill_chips=v["num_prefill_gpu"],
        decode_chips=v["num_decode_gpu"],
        chips=n,
        reported_layout=v["parallelism"],
        cc=v["conc"],
        p90=number(m["p90_intvty"]),
        total_per_chip=number(m["tput_per_gpu"]),
        output_per_chip=number(m["output_tput_tps"] / n),
        mean_ttft_s=number(m["mean_ttft"]),
        p90_ttft_s=number(m["p90_ttft"]),
        p90_e2e=number(m.get("p90_e2e_norm_intvty")),
        seconds=number(m["duration_seconds"]),
        mean_input=number(m["mean_input_tokens"]),
        mean_output=number(m["mean_output_tokens_actual"]),
        transfer=m.get("kv_p2p_transfer"),
        offload=m.get("kv_offload_backend"),
        cache_basis="service-counters"
        if verified
        else (scope.get("kind") or "unavailable"),
        chip=number(rates.get("chip")),
        external=number(rates.get("external")),
        cpu=number(rates.get("cpu")),
        recipe=v["recipe_fingerprint"],
    )


def qualifies(row):
    return (
        row["hardware"] == "tpuv7"
        and row["benchmark_type"] == "agentic_traces"
        and row["disagg"]
        and (row.get("prefill_pp") or row["metrics"].get("prefill_pp") or 1) > 1
    )


def survey(cache, historical):
    cache.mkdir(parents=True, exist_ok=True)
    schema = public(cache, "schema117.json", "openapi.json")
    spec = schema["paths"]["/api/v1/benchmarks"]["get"]["parameters"]
    models = next(v["schema"]["enum"] for v in spec if v["name"] == "model")
    rows = []
    counts = Counter()
    history = set()
    for model in models:
        if not re.fullmatch("[a-zA-Z0-9.-]+", model):
            raise ValueError(model)
        counts["models"] += 1
        file = "benchmarks_model_" + model + ".data"
        for a in public(cache, file, "v1/benchmarks", model=model):
            counts["all"] += 1
            if a["hardware"] != "tpuv7":
                continue
            counts["tpu7x"] += 1
            if a["benchmark_type"] == "agentic_traces":
                counts["agentx"] += 1
            if not qualifies(a):
                continue
            if not str(a["id"]).isdigit():
                raise ValueError("Expected a point ID")
            detail = public(
                cache,
                f"point{a['id']}.json",
                "v1/views/agentx-point",
                True,
                id=a["id"],
                maxSamples=200,
            )
            rows.append(summarize_point(dict(a, api_model=model), detail))
        if historical:
            for v in public(
                cache,
                "history" + model + ".json",
                "v1/benchmarks/history",
                model=model,
                benchmarkType="agentic_traces",
            ):
                if qualifies(v):
                    history.add(str(v["id"]))
    if not rows:
        raise RuntimeError("No PP point found")
    ids = {str(x["point"]) for x in rows}
    assert len(ids) == len(rows)
    for r in rows:
        # Envelope across PP prefill layouts of this model. Keep all tied records.
        r["pp_frontier"] = not any(
            r["model"] == s["model"]
            and r["p90"] <= s["p90"]
            and r["total_per_chip"] <= s["total_per_chip"]
            and (r["p90"] < s["p90"] or r["total_per_chip"] < s["total_per_chip"])
            for s in rows
        )
        counts["pp" + str(r["pp"])] += 1
        counts["window"] += 200 <= r["p90"] <= 400
        counts["reliable_cache"] += r["cache_basis"] == "service-counters"
    if historical:
        print(
            "Additional historical PP IDs",
            sorted(history - ids),
            "not in history",
            sorted(ids - history),
        )
    print(dict(counts))
    return sorted(rows, key=lambda r: (r["model"], r["p90"], r["point"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("--history", action="store_true")
    a = p.parse_args()
    rows = survey(a.cache, a.history)
    with a.csv.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print(len(rows), hashlib.sha256(a.csv.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
