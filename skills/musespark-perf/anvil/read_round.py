#!/usr/bin/env python3
"""Reads Anvil sweeps from the results bucket and prints one summary per sweep.

  python3 read_round.py <round log | label=sweeps/ID> ...
  python3 read_round.py --schedule <kernel name part> <round log | label=sweeps/ID> ...
  python3 read_round.py --cached <round log | label=sweeps/ID> ...

A round log is the output of run_on_vm.sh vm_submit.sh: the "<label> sweeps/<id>" lines after
"=== submitted ===" name the sweeps. Per compile bucket the summary has the plan, the largest
summary occupancies of its biggest units, and per run case the device time, wall time, top ops
and the error against the reference.

--schedule NAME also fetches each bucket's schedule dumps and counts the lines (one per cycle) of
the final schedule of the unit whose file name contains NAME. That count is the schedule length;
the "bundles" figure in the result row comes from an earlier compiler stage.

--cached reads only what an earlier call saved. Without it the script needs a gcloud ADC token
(gcloud auth application-default login). Read-only either way.

Environment:
  MUSE_ANVIL_OUT          cache directory (default ~/.cache/muse-anvil)
  ANVIL_RESULTS_BUCKET    results bucket (default cloud-tpu-inference-test-anvil-results)
  ANVIL_BILLING_PROJECT   project for the X-Goog-User-Project header (default cloud-tpu-inference-test)
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile

OUT = os.path.expanduser(os.environ.get("MUSE_ANVIL_OUT", "~/.cache/muse-anvil"))
BUCKET = os.environ.get("ANVIL_RESULTS_BUCKET", "cloud-tpu-inference-test-anvil-results")
PROJECT = os.environ.get("ANVIL_BILLING_PROJECT", "cloud-tpu-inference-test")
SWEEP_LINE = re.compile(r"^(\S+)\s+(sweeps/\d{8}-\d{6}-[0-9a-f]+)\s*$")
CYCLE_LINE = re.compile(r"^\s*0x[0-9a-f]+\s*:\s*[> ]*\{.*\}")
ROW_SKIP = ("id", "bucket_params", "run_cases", "stage", "active_worker", "compiled", "run", "update_time", "attempts")


def token() -> str:
    return subprocess.run(
        ["gcloud", "auth", "application-default", "print-access-token"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def fetch(name: str, tok: str) -> bytes | None:
    url = "https://storage.googleapis.com/storage/v1/b/%s/o/%s?alt=media" % (BUCKET, urllib.parse.quote(name, safe=""))
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + tok, "X-Goog-User-Project": PROJECT})
    try:
        return urllib.request.urlopen(req, timeout=180).read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def load(name: str, tok: str | None) -> bytes | None:
    """One bucket object: from the bucket (and saved under OUT), or from OUT when tok is None."""
    path = os.path.join(OUT, name)
    if tok is None:
        return open(path, "rb").read() if os.path.exists(path) else None
    if name.endswith(".zip") and os.path.exists(path):
        return open(path, "rb").read()  # dumps of a finished bucket do not change
    data = fetch(name, tok)
    if data is not None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
    return data


def sweeps_from_args(args: list[str]) -> list[tuple[str, str]]:
    out = []
    for a in args:
        if os.path.isfile(a):
            lines = open(a, errors="replace").read().splitlines()
            marks = [i for i, line in enumerate(lines) if "submitted ===" in line]
            if marks:
                lines = lines[marks[-1]:]
            for line in lines:
                m = SWEEP_LINE.match(line.strip())
                if m:
                    out.append((m.group(1), m.group(2)))
        elif "=" in a:
            k, v = a.split("=", 1)
            out.append((k, v))
        else:
            sys.exit(f"not a file and not label=sweeps/ID: {a}")
    seen, uniq = set(), []
    for k, v in out:
        if v not in seen:
            seen.add(v)
            uniq.append((k, v))
    return uniq


def schedule_length(zip_bytes: bytes, name_part: str) -> tuple[int, str] | None:
    """(lines of the final schedule, file name) for the unit whose dump name contains name_part."""
    z = zipfile.ZipFile(io.BytesIO(zip_bytes))
    names = [
        n for n in z.namelist()
        if name_part in n and n.endswith("final_bundles.txt") and "schedule-analysis" not in n and "static_gap" not in n
    ]
    if not names:
        return None
    name = sorted(names)[-1]
    text = z.read(name).decode("utf-8", "replace")
    return sum(1 for line in text.splitlines() if CYCLE_LINE.match(line)), os.path.basename(name)


def top_occupancy(unit: dict, n: int = 6) -> str:
    occ = sorted(unit.get("occupancy_pct", {}).items(), key=lambda kv: -kv[1])[:n]
    return " ".join("%s=%.1f" % (k, v) for k, v in occ if v > 0)


def print_sweep(label: str, sid: str, tok: str | None, schedule: str | None) -> None:
    meta_b = load(sid + ".json", tok)
    rows_b = load(sid + ".jsonl", tok)
    if meta_b is None and rows_b is None:
        print(f"== {label} {sid}: no result object {'in the cache' if tok is None else 'yet'}")
        return
    meta = json.loads(meta_b) if meta_b else {"state": "state not saved"}
    counts = {k: v for k, v in meta.get("progress", {}).get("counts", {}).items() if v}
    print(f"== {label} {sid}: {meta.get('state')} counts={counts} env={meta.get('spec', {}).get('env')}")
    if meta.get("error_message"):
        print("   error:", meta["error_message"][:600])
    if rows_b is None:
        for b in meta.get("buckets", []):
            why = {k: v for k, v in b.items() if k in ("failure", "error", "unsupported_reason")}
            print(f"   bucket {b.get('id')}: {b.get('stage')} {json.dumps(why)[:400]}")
        return
    for line in rows_b.decode("utf-8", "replace").splitlines():
        if not line.strip():
            continue
        b = json.loads(line)
        comp = b.get("compiled", {})
        print(f"   bucket {b.get('id')}: {b.get('stage')} plan={str(comp.get('plan'))[:110]}")
        extra = {k: v for k, v in b.items() if k not in ROW_SKIP}
        if extra:
            print("      extra:", json.dumps(extra)[:900])
        for u in comp.get("llo_units", [])[:3]:
            print(f"      unit {u.get('name', '')[:70]} bundles={u.get('bundles')} crit={u.get('critical_path')} | {top_occupancy(u)}")
        if schedule and b.get("stage") == "BUCKET_DONE":
            zip_b = load(f"{sid}/llo/{b['id']}/llo.zip", tok)
            got = schedule_length(zip_b, schedule) if zip_b else None
            if got:
                print(f"      schedule length {got[0]} cycles ({got[1]})")
            else:
                print(f"      schedule length: no final schedule matching '{schedule}'" + ("" if zip_b else " (no dumps for this bucket)"))
        for res in b.get("run", {}).get("results", []):
            dev = res.get("device", {})
            tops = ", ".join("%s %.2f" % (t["name"][:34], t["us_per_step"] / 1000) for t in dev.get("top_ops", [])[:4])
            cor = res.get("correctness", {})
            cor_s = ""
            if cor.get("worst_error") is not None or cor.get("diffs"):
                diffs = ", ".join("%s=%.4g" % (d.get("name"), d.get("vs_reference", float("nan"))) for d in cor.get("diffs", []))
                cor_s = " | ref_err worst=%.4g %s" % (cor.get("worst_error", float("nan")), diffs)
            unsup = res.get("unsupported_reason") or ""
            print("      %-16s device %9.3f ms wall %9.3f ms %s| %s%s" % (
                res["run_case"]["id"], dev.get("device_us", 0) / 1000, res.get("wall", {}).get("median_us", 0) / 1000,
                ("UNSUPPORTED " + unsup[:80] + " ") if unsup else "", tops[:200], cor_s))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cached", action="store_true", help="read only from the local cache, no network")
    ap.add_argument("--schedule", metavar="NAME", help="also print the schedule length of the unit whose dump name contains NAME")
    ap.add_argument("sweeps", nargs="+", help="round logs or label=sweeps/ID")
    args = ap.parse_args()
    pairs = sweeps_from_args(args.sweeps)
    if not pairs:
        sys.exit("no sweeps found in the arguments")
    tok = None if args.cached else token()
    for label, sid in pairs:
        print_sweep(label, sid, tok, args.schedule)


if __name__ == "__main__":
    main()
