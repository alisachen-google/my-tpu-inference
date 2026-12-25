#!/usr/bin/env python3
"""pushphase.py <run> [start end]: where a pushed session spends its time, from the per-minute counters.

The prefill prints `push started= stored= declined=` and the decode `landing received= granted= landed=` (first rank
of each, same wall minute). At each sample: started - received = offered, the decode has not seen it on every count
yet; received - granted - refused = seen, not yet admitted; granted - landed = being read; landed - stored = read
on the decode, not yet settled on the prefill. The mean of each difference is the mean number of pushes in that
phase; divided by the push rate it is the mean time a push spends there.
"""
import gzip, re, sys, os
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stall")
run = sys.argv[1]; lo = sys.argv[2] if len(sys.argv) > 2 else "00:00:00"; hi = sys.argv[3] if len(sys.argv) > 3 else "23:59:59"
def series(path, word):
    out = {}
    with gzip.open(path, "rt", errors="replace") as f:
        for l in f:
            if "[dram-offload] " + word + " " not in l or " TP0 " not in l: continue
            m = re.match(r"\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)", l)
            if not m or not (lo <= m.group(1) <= hi): continue
            out[m.group(1)[:5]] = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)\b", l.split("[dram-offload]")[1])}
    return out
P = series(os.path.join(S, run + ".prefill.gz"), "push"); D = series(os.path.join(S, run + ".decode.gz"), "landing")
mins = sorted(set(P) & set(D))
if len(mins) < 3: sys.exit(f"{run}: only {len(mins)} common minutes")
ph = {"offered, not seen by the decode": [], "seen, not admitted": [], "being read": [], "read, not settled on the prefill": [], "all in flight (prefill's count)": []}
for m in mins:
    p, d = P[m], D[m]
    refused = sum(d.get(k, 0) for k in ("no_room", "prefix_missing", "declined", "dropped", "no_host_room"))
    ph["offered, not seen by the decode"].append(p["started"] - d.get("received", 0))
    ph["seen, not admitted"].append(d.get("received", 0) - d.get("granted", 0) - refused)
    ph["being read"].append(d.get("granted", 0) - d.get("landed", 0))
    ph["read, not settled on the prefill"].append(d.get("landed", 0) + refused - p.get("stored", 0) - p.get("declined", 0))
    ph["all in flight (prefill's count)"].append(p["started"] - p.get("stored", 0) - p.get("declined", 0))
secs = (len(mins) - 1) * 60.0; rate = (P[mins[-1]]["started"] - P[mins[0]]["started"]) / secs
print(f"{run}: {len(mins)} samples {mins[0]} to {mins[-1]}; pushes started {P[mins[-1]]['started'] - P[mins[0]]['started']} ({rate*60:.1f} a minute); decode keys {sorted(D[mins[-1]])}")
print("| Phase of a push | Mean in it at a sample | Mean time in it (s) | Samples above zero |"); print("|---|---|---|---|")
for k, v in ph.items():
    mean = sum(v) / len(v)
    print(f"| {k} | {mean:.2f} | {mean / rate:.1f} | {sum(1 for x in v if x > 0)} of {len(v)} |")
