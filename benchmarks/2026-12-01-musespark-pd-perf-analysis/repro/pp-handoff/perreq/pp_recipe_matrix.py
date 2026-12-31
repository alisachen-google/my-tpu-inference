"""Extract only allow-listed tuning metadata for qualified PP jobs.

Use a private directory of CDK descriptions named by job ID. When available,
pass the original extracted Exos archive root and the local ledger. Compare
arguments with each worker's startup log. An empty cell means the parameter
could not be established. Never export the raw command, paths or environment.
"""

import argparse
import csv
import gzip
import json
from pathlib import Path
import re
import sys
import yaml

KEYS = {
    "cap": "max_running_requests",
    "q": "speculative_num_draft_tokens",
    "extra": "disaggregation_decode_extra_slots",
    "swa": "swa_full_tokens_ratio",
    "hbm": "mem_fraction_static",
    "chunk": "chunked_prefill_size",
    "schedule": "schedule_policy",
    "evict": "radix_eviction_policy",
    "write": "hicache_write_policy",
    "host": "hicache_size",
    "draft_kv": "speculative_draft_kv_cache_dtype",
    "depth": "pp_async_batch_depth",
    "max_tokens": "max_total_tokens",
}
ENV = {
    "copy": "SGLANG_RAIDEN_DECODE_COPY_MIB",
    "stage": "SGLANG_PD_OFFLOAD_STAGE_STORE_GB",
    "draft_fp8": "SGLANG_TPU_DFLASH_FP8_DRAFT",
    "accept": "SGLANG_SIMULATE_ACC_LEN",
}
ROUTE = {
    "metric": "DECODE_LOAD_METRIC",
    "affinity": "DECODE_SESSION_AFFINITY",
    "cooldown": "DECODE_REHOME_COOLDOWN_SECS",
    "poll": "LOAD_POLL_INTERVAL_SECS",
}


def scalar(s):
    if s is None or s == "None":
        return ""
    if not re.fullmatch(r"[a-zA-Z0-9_.]{1,42}", str(s)):
        raise ValueError("unexpected value")
    return str(s)


def param(cmd, k, structured=False):
    match = re.search(r"(?:^|\s)" + re.escape(k) + "=", cmd)
    if not match:
        return {} if structured else ""
    tail = cmd[match.end() :].lstrip("'")
    if structured:
        return json.JSONDecoder().raw_decode(tail)[0]
    return scalar(tail.split()[0].rstrip("'"))


def get_leg(cmd, leg):
    spec = param(cmd, leg + "_CONFIG_SPEC", True)
    if spec:
        return spec["server_args"], spec["runtime_env"]
    env = param(cmd, leg + "_ENV", True)
    a = json.loads(env["MUSE_PD_ARGS_JSON"])
    e = {**env, **json.loads(env["MUSE_PD_ENV_JSON"])}
    profile = e["MUSE_PD_PROFILE"].split(":")
    if leg == "DECODE":
        a.setdefault("max_running_requests", int(profile[0]))
    a.setdefault("speculative_num_draft_tokens", int(profile[1]))
    return a, e


def runtime(folder, role, index, final):
    if folder is None:
        return {}
    pods = sorted(
        (folder / "logs").glob(
            "*-" + role + "-" + str(index) + "/*/sglang-server.0.*.gz"
        )
    )
    if final is not None:
        pods = [p for p in pods if p.parent.name in final]
    if not pods:
        return {}
    # Multiple attempts have to be disambiguated upstream.
    if len({p.parent for p in pods}) != 1:
        return {}
    with gzip.open(pods[0]) as f:
        for line in f:
            if f.tell() > 12 * 1024**2:
                break
            if (
                b"'radix_eviction_policy': " in line
                and b"'swa_full_tokens_ratio': " in line
            ):
                text = line.decode("utf-8", "replace")
                x = {}
                for key in KEYS.values():
                    v = re.search("'" + key + "': '?([a-zA-Z0-9_.]+)'?(?:,|})", text)
                    if v:
                        x[key] = scalar(v[1])
                return x
    return {}


def recipe(job, row, folder=None, final=None):
    if job["id"] != row["job"] or int(row["errors"]) or float(row["seconds"]) < 3599:
        raise ValueError("unqualified entry")
    cmd = job["cmd"]
    p, d = (int(param(cmd, x)) for x in ("NUM_PREFILL", "NUM_DECODE"))
    if p != 1 or 4 * (p + d) != int(row["active"]):
        raise ValueError("unexpected chip count")
    result = dict(
        job=row["job"],
        cluster=row["cluster"],
        cc=row["cc"],
        P=p,
        D=d,
        router=param(cmd, "ROUTER_TYPE") or param(cmd, "ROUTER_KIND"),
        policy=param(cmd, "ROUTER_POLICY"),
    )
    routing = param(cmd, "ROUTER_EXTRA_ENV_JSON", True)
    result.update(
        {k: scalar(routing.get("SGLANG_MINI_LB_" + v)) for k, v in ROUTE.items()}
    )
    for name, count in [("prefill", p), ("decode", d)]:
        a, e = get_leg(cmd, name.upper())
        if name == "prefill" and a.get("pp_size", 8) != 8:
            raise ValueError("wrong prefill")
        key = name[0] + "_"
        seen = [runtime(folder, name, i, final) for i in range(count)]
        result[key + "logs"] = sum(bool(values) for values in seen)
        for k, v in KEYS.items():
            explicit = scalar(a.get(v))
            resolved = {x[v] for x in seen if x.get(v)}
            if len(resolved) > 1:
                raise ValueError("worker disagreement " + v)
            value = next(iter(resolved), "")
            if explicit and value and explicit != value:
                raise ValueError(
                    "runtime disagreement " + v + " " + explicit + " " + value
                )
            result[key + k] = value or explicit
        for k, v in ENV.items():
            result[key + k] = scalar(e.get(v))
    for k in (
        "p90",
        "tokens_per_active_chip",
        "output_per_active_chip",
        "mean_ttft_ms",
    ):
        result[k] = row[k]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cost", type=Path)
    p.add_argument("descriptions", type=Path)
    p.add_argument("--ledger", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument(
        "--receipts", type=Path, help="Optional collection tree with final pod lists"
    )
    args = p.parse_args()
    if bool(args.ledger) != bool(args.archive):
        p.error("ledger and archive go together")
    labels = {}
    revisions = {}
    if args.ledger:
        for line in args.ledger.read_text().splitlines():
            if line.strip():
                label, job, *rest = line.split()
                if rest and re.fullmatch("[a-f0-9]{10,40}", rest[-1]):
                    revisions[job] = rest[-1]
                labels[job] = label
    results = []
    for row in csv.DictReader(args.cost.read_text().splitlines()):
        job = row["job"]
        if not re.fullmatch(r"j-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}", job):
            raise ValueError("job ID")
        desc = yaml.safe_load((args.descriptions / (job + ".yaml")).read_text())
        folder = args.archive / labels[job] if args.archive else None
        final = None
        if args.receipts and folder:
            paths = list(args.receipts.glob("*/" + folder.name + ".finalpods29.json"))
            if paths:
                (receipt,) = paths
                final = set(json.loads(receipt.read_text()))
                if not final or not all(k.startswith(job + "-") for k in final):
                    raise ValueError("unmatched final pod list")
        results.append(
            dict(rev=revisions.get(job, ""), **recipe(desc, row, folder, final))
        )
    if len({r["job"] for r in results}) != len(results):
        raise ValueError("duplicate")
    out = csv.DictWriter(sys.stdout, list(results[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(results)


if __name__ == "__main__":
    main()
