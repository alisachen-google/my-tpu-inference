"""Align PP0 queue, both TP0 samples and effective post-first-token streams."""
import argparse
import csv
from datetime import datetime, timezone
from collections import defaultdict
import gzip
import math
from pathlib import Path
import re
from statistics import mean, median

from pp_pilot_windows import events


def stamp(line):
    return int(datetime.fromisoformat(line[1:20].decode()).replace(tzinfo=timezone.utc).timestamp())


def values(line):
    return {k.decode(): int(v) for k, v in re.findall(rb"#([\w-]+): (\d+)", line)}


def audit(root, name):
    rows = events(root / "perreq" / (name + ".jsonl"))
    begin = min(r[0] for r in rows) / 1e9
    end = max(r[1] for r in rows) / 1e9
    left, right = math.floor(begin), math.floor(end)
    wall = {t: min(end, t+1)-max(begin, t) for t in range(left, right+1)}
    samples = defaultdict(list)
    new = defaultdict(int)
    host = defaultdict(int)
    # Same 1 s queue definition as pp_busy_ranks.py.
    with gzip.open(root / "stall" / (name + ".prefill.gz")) as f:
        for line in f:
            if b"] Prefill batch," not in line or b" PP0 " not in line[:48]:
                continue
            t = stamp(line)
            if not left <= t < right:
                continue
            v = values(line)
            samples[t].append(v["queue-req"])
            new[t] += v["new-token"]
            host[t] += v["host-hit-token"]
    groups = defaultdict(list)
    seen = left - 8
    for t in wall:
        if samples[t]:
            seen = t
            q = mean(samples[t])
        groups["unknown" if t-seen > 2 else ("5+" if q >= 5 else "0-4")].append(t)

    # Only observed admission seconds are used for token counters.
    # For the clock segmentation, test how often a carried sample is used.
    # Integrate per-request elapsed time after the first token. No assumptions
    # about the arrival time of intervening tokens or hardware occupancy.
    active = defaultdict(float)
    first = defaultdict(int)
    for s, e, _, _, ttft, _ in rows:
        x, y = s/1e9 + ttft/1000, e/1e9
        if y <= x:
            continue
        first[math.floor(x)] += 1
        for t in range(math.floor(x), math.floor(y)+1):
            active[t] += max(0, min(t+1., y)-max(t, x))
    assert abs(sum(active.values())-sum(max(0, (e-s)/1e9-tt/1000) for s,e,_,_,tt,_ in rows)) < .001
    decoded = defaultdict(list)
    for i in range(2):
        with gzip.open(root / "stall" / f"{name}.decode{i}.gz") as f:
            for line in f:
                if b"] Decode batch," not in line or b" TP0 " not in line[:48]:
                    continue
                t = stamp(line)
                if left < t < right:
                    v = values(line)
                    decoded[t, i].append([v[k] for k in ("running-req", "prealloc-req", "transfer-req", "queue-req")])
    for key, buckets in list(groups.items()) + [("all", list(wall))]:
        d = [decoded[t, i] for t in buckets for i in range(2) if decoded[t, i]]
        wt = sum(wall[t] for t in buckets)
        total = sum(active[t] for t in buckets)
        assert wt > 0
        def sampled(fn):
            return mean(mean(fn(*r) for r in obs) for obs in d) if d else None
        breaks = [i for i in range(1,len(buckets)) if buckets[i] > buckets[i-1]+1]
        lengths = [j-i for i,j in zip([0]+breaks, breaks+[len(buckets)])]
        v = dict(name=name, queue=key, bins=len(buckets), elapsed_s=wt,
                 intervals=len(lengths), longest_s=max(lengths), median_s=median(lengths),
                 bins_with_sample=sum(bool(samples[t]) for t in buckets),
                 bin_1_900=sum(t-left < 900 for t in buckets),
                 bin_901_1800=sum(900 <= t-left < 1800 for t in buckets),
                 bin_1801_2700=sum(1800 <= t-left < 2700 for t in buckets),
                 bin_2701_3600=sum(2700 <= t-left < 3600 for t in buckets),
                 uncovered_slot_s=8*wt-total,
                 stream_s=total, streams_per_D=total/(2*wt),
                 positive_duration_starts=sum(first[t] for t in buckets),
                 P_new=sum(new[t] for t in buckets if left<t<right),
                 P_host=sum(host[t] for t in buckets if left<t<right),
                 D_sampled_replica_s=len(d), D_samples=sum(map(len, d)),
                 D_running=sampled(lambda r,p,t,q:r), D_under4=sampled(lambda r,p,t,q:int(r<4)),
                 D_under4_no_ready=sampled(lambda r,p,t,q:int(r<4 and not q)),
                 D_under4_no_ready_inflight=sampled(lambda r,p,t,q:int(r<4 and not q and t>0)),
                 D_prealloc=sampled(lambda r,p,t,q:p), D_transfer=sampled(lambda r,p,t,q:t),
                 D_queue=sampled(lambda r,p,t,q:q))
        yield {k: round(vv, 7) if isinstance(vv, float) else vv for k,vv in v.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("runs", nargs="+")
    opt = p.parse_args()
    with opt.out.open("w") as f:
        w = None
        for run in opt.runs:
            for rec in audit(opt.root, run):
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(rec), lineterminator="\n")
                    w.writeheader()
                w.writerow(rec)
                f.flush()
