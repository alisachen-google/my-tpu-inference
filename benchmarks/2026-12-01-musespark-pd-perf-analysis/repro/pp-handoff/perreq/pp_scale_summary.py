"""Reconcile CDK receipts, AgentX profiles, TPU tracks and PP8 counters.

Use a private workspace with perreq, stall and logs499/<run>/router.log.
check.json in each log folder contains the original score and the receipt
[run, job, group, source revision]. Only the summary and aggregate CSVs
are suitable for publication. Use a fresh ratios directory for new data.
This recipe uses four active chips and eight tracks per P or D worker.
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path
from statistics import mean

import pp_busy_ranks as busy
import pp_cc76_work as work
import pp_decode_gap as split
import pp_pilot_windows as pilot

out = Path("ratios")
os.umask(0o077)


def save(p, rows):
    with (out / p).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(p):
    with (out / p).open() as f:
        return list(csv.DictReader(f))


def calc(n, cap):
    record = json.loads(Path("logs499", n, "check.json").read_text())
    m = record["score"]
    assert record["receipt"][0] == n and m["records_error_dropped"] == 0
    np, nd = int(m["num_prefill"]), int(m["num_decode"])
    chips = 4 * (np + nd)
    assert m["num_chips"] == chips and np > 0 and nd > 0
    prof = Path("perreq", n + ".jsonl")
    rows = pilot.events(prof)
    sec = m["benchmark_duration_s"]
    stats = pilot.stats(rows, sec, chips)
    assert len(rows) == m["num_requests_successful"] and all(
        abs(stats[x] - m[k]) < 0.02
        for x, k in zip(
            ("total", "output", "p90", "ttft_ms"),
            (
                "token_throughput_per_chip",
                "output_throughput_per_chip",
                "p90_interactivity_tok_s",
                "mean_ttft_ms",
            ),
        )
    )
    base = dict(
        name=n,
        job=record["receipt"][1],
        sha=record["receipt"][-1],
        chips=chips,
        P=np,
        D=nd,
        cc=m["conc"],
        duration_s=sec,
        err=m["records_error_dropped"],
        **stats,
    )
    print(time.strftime("%T"), base, flush=True)
    if not (out / (n + ".queue.csv")).exists():
        busy.show(n, out, np)
    raw = read(n + ".ranks.csv")
    assert len(raw) == 8 * (np + nd) and all(x["name"] == n for x in raw)
    for role in "PD":
        for k in ["busy", "forward", "target", "draft", "helper"]:
            base[role + "_" + k] = round(
                100
                * mean(
                    float(r[k]) / float(r["seconds"])
                    for r in raw
                    if r["role"][0] == role
                ),
                5,
            )
    if not (out / (n + ".work.csv")).exists():
        w = [
            dict(role="P" + str(i), **work.measure(Path("."), n, i, nd))
            for i in range(np)
        ]
        save(n + ".work.csv", w)
    w = read(n + ".work.csv")
    assert len(w) == np and all(x["name"] == n for x in w)
    for k in ["P_calls", "P_new", "P_hbm", "P_host", "P_queue5_calls"]:
        base[k] = sum(int(x[k]) for x in w)
    for k in ["client_streams_per_D", "post_first_rate", "covered_input_per_output"]:
        base[k] = float(w[0][k])
    mass = sum(base[k] for k in ["P_new", "P_hbm", "P_host"])
    for k in ["P_new", "P_hbm", "P_host"]:
        base[k + "_pct"] = round(100 * base[k] / mass, 5)
    if not (out / (n + ".split.csv")).exists():
        (r,) = Path("logs499", n).rglob("router.log")
        v = split.derive(n, r, cap, np, nd)
        save(n + ".split.csv", list(split.summarize(n, cap, *v)))
    s = read(n + ".split.csv")
    parts = [x for x in s if x["queue"] == "all"]
    assert all(int(x["cap"]) == cap and x["name"] == n for x in s)
    assert len(parts) == nd and sum(int(x["routed"]) for x in parts) == int(
        parts[0]["matched"]
    )
    for key in ("fresh", "above_minimum", "spills"):
        base[key] = sum(int(x[key]) for x in parts)
    top = [x for x in s if x["queue"] == "5+"]
    base["queued_s"] = int(top[0]["bins"]) if top else 0
    base["queued_vacant"] = sum(float(x["vacancy_s"]) for x in top)
    base["queued_full_peer"] = sum(float(x["peer_full_queued_s"]) for x in top)
    for k in ["streams", "running", "ready", "transfer", "prealloc"]:
        if all(x[k] for x in parts):
            vals = [float(x[k]) for x in parts]
            base[k + "_min"] = min(vals)
            base[k + "_max"] = max(vals)
    save(n + ".pilot.csv", [base])
    print(
        "measured",
        n,
        "D streams",
        base["client_streams_per_D"],
        "P/D busy",
        base["P_busy"],
        base["D_busy"],
        "new",
        base["P_new_pct"],
        "overlaps",
        base["queued_full_peer"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--cap", type=int, default=4)
    opt = parser.parse_args()
    out.mkdir(exist_ok=True)
    for n in opt.names:
        calc(n, opt.cap)
