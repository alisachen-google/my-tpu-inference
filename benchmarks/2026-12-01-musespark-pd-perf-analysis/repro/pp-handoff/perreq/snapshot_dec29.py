"""Export the measured Dec 29 09:46–21:46 UTC snapshot from the AgentX archive.

Run in the ubench-muse root. Takes one output path for the CSV. Use the
observed list and publication receipts as of the snapshot, even if other
jobs are archived later. Do not infer admission or tagging from a score.
"""
import csv
import json
from pathlib import Path
import sys

# Prefix, concurrency, number of decode hosts, active rows per D, verify width.
ARMS = """
ex29-spepu52 52 2 2 8
ex29-ppu52 52 2 2 8
ex29-ppj80 80 2 14 4
ex29-ppw52 52 2 2 4
ex29-ppi80 80 2 14 4
ex29-spepo80 80 2 14 4
f29-pp88 88 2 12 4
ex29-ppb80 80 2 14 4
ex29-ppd80 80 2 14 4
ex29-ppm40 40 1 3 8
ex29-ppc40 40 1 3 8
ex29-ppt80 80 2 14 4
ex29-ppg80 80 2 14 4
f29-spep88 88 2 12 4
ex29-ppf80 80 2 14 4
ex29-spepf80 80 2 14 4
ex29-pp8v80 80 2 8 4
ex29-ppcv96 96 2 8 4
ex29-ppmv96 96 2 8 4
ex29-ppv52 52 2 2 8
ex29-ppx48 48 3 1 8
f29-pp40 40 1 14 4
f29-pp80 80 2 8 4
ex29-ppm96 96 2 14 4
f29-spep80 80 2 8 4
"""
PUBLISHED = {"j-a5022a69-466a-45a4-aadc", "j-61c78c23-a7fd-4eae-941c",
             "j-7f678a9c-8a87-4c28-8426", "j-baf83b2d-2e00-472c-a611"}
FAILED = {"j-b695e1d8-ccea-43f3-8246", "j-555ea80b-5a29-4abc-87bd", "j-7f726fcb-df16-492d-93a0"}


# Final client phase counters from the archived benchmark logs, verified
# separately. The summary drops errors, while requests cancelled in drain
# may have no JSONL row at all. Keep these separate from row-level flags.
DRAIN = {
    "ex29-spepo80-1": 10, "f29-spep88-1": 22, "ex29-ppf80-1": 10,
    "ex29-spepf80-1": 21, "ex29-ppmv96-1": 1,
    "f29-pp80-1": 2, "f29-spep80-1": 73,
}


def one(arm, jobs):
    stem, cc, nd, cap, width = arm.split()
    name = stem + "-1"
    [(jid, cluster, _, sha)] = [row[1:] for row in jobs if row and row[0] == name]
    chips = 4 * (int(nd) + 1)
    digest = json.loads(Path("stall", name + ".digest.json").read_text())
    summary = json.loads(Path("stall", name + ".summary.json").read_text())
    m = summary["request_metrics"]
    t = m["throughput"]
    ac = summary["request_accounting"]
    start = digest["time"]
    assert "2026-12-29 09:46:00" <= start < "2026-12-29 21:46:00"
    assert int(cc) == summary["conc"] and cluster in ("exos", "w8")
    assert ac["records_profiled"] == digest["good"] == summary["num_requests_successful"]
    assert ac["records_error_dropped"] == digest["output_error"]
    profiled = cancelled = 0
    with Path("perreq", name + ".jsonl").open() as f:
        for line in f:
            meta = json.loads(line)["metadata"]
            if meta["benchmark_phase"] == "profiling":
                profiled += 1
                cancelled += bool(meta.get("was_cancelled"))
    assert profiled >= ac["records_profiled"]
    assert profiled <= ac["records_profiled"] + ac["records_error_dropped"] + cancelled
    rates = {
        "seconds_incl_drain": (t["duration_seconds"], "secs"),
        "total_tok_s_chip": (t["total"]["tokens_per_second"] / chips, "tpc"),
        "output_tok_s_chip": (t["output"]["tokens_per_second"] / chips, "otps"),
        "p90_interactivity_tok_s": (m["latency"]["intvty"]["p90"], "p90"),
        "mean_ttft_s": (m["latency"]["ttft"]["mean"], "ttft"),
    }
    for v, field in rates.values():
        assert abs(v - digest[field]) < (0.051 if field == "otps" else 0.0051), (name, v, field)
    if jid in PUBLISHED:
        status = "verified_both_dashboards"
        assert t["duration_seconds"] >= 3599 and ac["records_error_dropped"] == 0
    elif jid in FAILED:
        status = "excluded_errors"
        assert t["duration_seconds"] >= 3599 and ac["records_error_dropped"] > 0
    else:
        status = "pilot_only"
        assert 899 <= t["duration_seconds"] < 1000
    return dict(
        name=name, job_id=jid, start_utc=start, cluster=cluster, commit=sha,
        prefill="SP+EP" if "-spep" in stem else "PP8", cc=cc, shape=f"1P{nd}D",
        effective_chips=chips, d_cap=cap, bf16_verify_width=width,
        simulated_acceptance=3.06 if width == "4" else 4.05,
        requested_seconds=900 if status == "pilot_only" else 3600,
        good=ac["records_profiled"], errors=ac["records_error_dropped"],
        raw_profile_rows=profiled, flagged_cancelled=cancelled, drain_cancelled=DRAIN.get(name, 0),
        **{k: f"{v:.2f}" for k, (v, field) in rates.items()},
        publication=status,
    )


def main(path):
    jobs = [s.split() for s in Path("jobs22.txt").read_text().splitlines()]
    rows = [one(arm, jobs) for arm in ARMS.splitlines() if arm.strip()]
    assert len({r["job_id"] for r in rows}) == len(rows) == 25
    assert rows == sorted(rows, key=lambda r: r["start_utc"])
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1])
