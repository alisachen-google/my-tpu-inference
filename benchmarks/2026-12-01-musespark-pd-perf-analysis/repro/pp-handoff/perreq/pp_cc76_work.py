"""Reconcile CC76 logical hit counts, observed PP0 work, and client completions."""
import argparse
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import re

from pp_pilot_windows import events


def measure(root, name, prefill_index=0, num_decode=2):
    """Measure one P replica. Client totals refer to the whole run."""
    assert num_decode > 0 and prefill_index >= 0
    suffix = str(prefill_index) if prefill_index else ""
    z = events(root / "perreq" / (name + ".jsonl"))
    start = min(row[0] for row in z)
    end = max(row[1] for row in z)
    sec = (end - start)/1e9
    left, right = (t//10**9 for t in (start, end))
    # Exclude partial wall seconds. Keep clock coverage explicit.
    wall = right - left - 1
    calls = new = hits = hbm = host = hot = small = 0
    large_calls = large_tokens = 0
    capacity = None
    with gzip.open(root / "stall" / (name + ".prefill" + suffix + ".gz"), "rb") as f:
        for line in f:
            if b" PP0 " not in line[:48] and b" TP0 " not in line[:48]:
                continue
            if b"max_total_num_tokens=" in line:
                tok = re.search(rb"\] max_total_num_tokens=(\d+),", line)
                if tok:
                    capacity = int(tok[1])
            if b"] Prefill batch, " not in line:
                continue
            t = datetime.fromisoformat(line[1:20].decode()).replace(tzinfo=timezone.utc)
            if not left < int(t.timestamp()) < right:
                continue
            values = dict(re.findall(rb"#([\w-]+): (\d+)", line))
            tokens = int(values[b"new-token"])
            calls += 1
            new += tokens
            if tokens >= 4096:
                large_calls += 1
                large_tokens += tokens
            small += int(tokens < 1024)
            hot += int(int(values[b"queue-req"]) >= 5)
            hits += int(values[b"cached-token"])
            hbm += int(values[b"hbm-hit-token"])
            host += int(values[b"host-hit-token"])
    assert hits == hbm + host and new > 0
    prompt = sum(v[2] for v in z)
    out = sum(v[3] for v in z)
    after_first = sum(max(0, (v[1]-v[0])/1e9-v[4]/1000) for v in z)
    assert after_first > 0
    nt = len(z)
    generated = sum(max(0, v[3]-1) for v in z)
    data = dict(name=name, requests=nt, elapsed_s=sec, samples_wall_s=wall,
                req_per_s=nt/sec, input_tokens=prompt, output_tokens=out, cap=capacity,
                P_calls=calls, P_new=new, P_hbm=hbm, P_host=host,
                P_new_per_s=new/wall, P_host_per_s=host/wall,
                P_new_per_call=new/calls, P_queue5_calls=hot, P_below1024_calls=small,
                P_uncached_fraction=new/(new+hits), after_first_s=after_first,
                client_streams_per_D=after_first/(sec*num_decode),
                post_first_rate=generated/after_first, first_tokens=out-generated,
                covered_input_per_output=prompt/out)
    data.update(P_large_calls=large_calls, P_large_tokens=large_tokens)
    return {k: round(v, 8) if isinstance(v, float) else v for k, v in data.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profiles", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("runs", nargs="+")
    opt = p.parse_args()
    records = [measure(opt.profiles, n) for n in opt.runs]
    with opt.out.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
