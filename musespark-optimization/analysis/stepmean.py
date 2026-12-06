#!/usr/bin/env python3
"""Decode time lost in slow intervals, from `Decode batch` lines read back from Cloud Logging.

The decode writes one `Decode batch` line every 40 forwards. With the log entry's own timestamp (nanoseconds),
the wall time between two lines over 40 is the true mean step of that interval, whatever the batch did inside
it. Mean running requests of the interval = throughput x wall time / (40 x accept length).

Reference step for a batch of k requests: median over the intervals whose batch stayed at k (pooled over the
given runs). Lost time of an interval = wall time - 40 x reference(mean batch), counted when the interval is
over `--slow` times its reference and its mean batch is at least 4 (a nearly empty decode may just have had
nothing to run). The reference is a median of interval means, so it already contains the usual cost of batch
changes; this table counts only what is far above it. Section C compares the mean with the fast quartile.

  python3 stepmean.py <dir with *.d.cl.txt.gz> --runs runs-2026-12-06.json [--slow 1.5] [--top 8]

The input files come from podlog.py (see podlog_decode_lines.sh).
"""
import argparse
import collections
import datetime
import glob
import gzip
import json
import os
import re
import statistics as st

RX = re.compile(
    r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?Z \[\S+ \S+ TP0\] Decode batch, #running-req: (\d+), #full token: (\d+), "
    r"full token usage: ([0-9.]+),.*?accept len: ([0-9.]+),.*?pre-allocated usage: ([0-9.]+), #prealloc-req: (\d+), "
    r"#transfer-req: (\d+),(?: #retracted-req: (\d+),)?.*?gen throughput \(token/s\): ([0-9.]+), #queue-req: (\d+)"
)
FWD = 40


def tsec(base, frac):
    t = datetime.datetime.strptime(base, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=datetime.timezone.utc).timestamp()
    return t + (int(frac.ljust(9, "0")[:9]) / 1e9 if frac else 0.0)


def load(path):
    rows = []
    try:
        with gzip.open(path, "rt", errors="replace") as f:
            for line in f:
                m = RX.match(line)
                if m:
                    rows.append(dict(t=tsec(m.group(1), m.group(2)), n=int(m.group(3)), usage=float(m.group(5)),
                                     acc=float(m.group(6)), pre=float(m.group(7)), prealloc=int(m.group(8)),
                                     transfer=int(m.group(9)), thr=float(m.group(11)), queue=int(m.group(12))))
    except EOFError:
        return []  # a file still being written
    rows.sort(key=lambda r: r["t"])
    out = []
    for a, b in zip(rows, rows[1:]):
        dt = b["t"] - a["t"]
        if dt <= 0 or b["acc"] <= 0 or dt > 30:  # a pause of the whole pod (no requests) is not a decode interval
            continue
        b = dict(b, dt=dt, step=1000 * dt / FWD, nmean=b["thr"] * dt / (FWD * b["acc"]), nprev=a["n"],
                 tprev=a["transfer"], uprev=a["usage"])
        out.append(b)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--slow", type=float, default=1.5)
    ap.add_argument("--top", type=int, default=0)
    a = ap.parse_args()
    meta = {r["job"]: r for r in json.load(open(a.runs))}
    data, gaps = {}, {}
    for p in sorted(glob.glob(os.path.join(a.dir, "*.d.cl.txt.gz"))):
        job = os.path.basename(p).split(".")[0]
        if job not in meta:
            continue
        rows = load(p)
        if rows:
            t1 = rows[-1]["t"]
            hour = [r for r in rows if r["t"] > t1 - 3600]
            # Cloud Logging drops stretches of this pod's lines (about 22 s each). A pair of lines around a drop
            # shows more tokens than the cap allows in 40 forwards; such pairs are left out.
            data[job] = [r for r in hour if r["nmean"] <= meta[job]["cap"] + 0.4]
            gaps[job] = (len(hour) - len(data[job]), sum(r["dt"] for r in hour if r["nmean"] > meta[job]["cap"] + 0.4))
    # reference: intervals whose batch stayed at k
    stable = collections.defaultdict(list)
    for rows in data.values():
        for r in rows:
            if r["n"] == r["nprev"] and abs(r["nmean"] - r["n"]) < 0.35:
                stable[r["n"]].append(r["step"])
    ref = {k: st.median(v) for k, v in stable.items() if len(v) >= 20}
    ks = sorted(ref)
    print("reference step by batch (median ms of intervals that stayed at the batch; intervals): "
          + ", ".join(f"{k}: {ref[k]:.2f} ({len(stable[k])})" for k in ks))

    def reference(n):
        if n <= ks[0]:
            return ref[ks[0]]
        if n >= ks[-1]:
            return ref[ks[-1]]
        for lo, hi in zip(ks, ks[1:]):
            if lo <= n <= hi:
                return ref[lo] + (ref[hi] - ref[lo]) * (n - lo) / (hi - lo)

    print(f"\nA. per run: decode time in intervals over {a.slow}x their reference (mean batch 4 and over), and the time lost in them")
    print(f"{'job':26s} {'lanes':>5s} {'cap':>3s} {'tag':>6s} {'intervals':>9s} {'mean n':>6s} {'slow':>5s} {'slow share of time':>18s} "
          f"{'lost s':>7s} {'lost %':>6s} {'worst ms':>8s} {'p90 step at 16':>14s}")
    allrows = []
    for job in sorted(data, key=lambda j: (meta[j]["cap"], meta[j]["lanes"], meta[j].get("tag", ""), j)):
        rows = data[job]
        tot = sum(r["dt"] for r in rows)
        for r in rows:
            r["ref"] = reference(r["nmean"])
            r["lost"] = r["dt"] - FWD * r["ref"] / 1000
            r["job"] = job
        slow = [r for r in rows if r["step"] > a.slow * r["ref"] and r["nmean"] >= 4]
        lost = sum(r["lost"] for r in slow)
        cap = sorted(r["step"] for r in rows if r["n"] >= meta[job]["cap"] and r["nprev"] >= meta[job]["cap"])
        m = meta[job]
        print(f"{job:26s} {m['lanes']:5d} {m['cap']:3d} {m.get('tag', ''):>6s} {len(rows):9d} {sum(r['nmean'] * r['dt'] for r in rows) / tot:6.2f} "
              f"{len(slow):5d} {100 * sum(r['dt'] for r in slow) / tot:17.1f}% {lost:7.1f} {100 * lost / tot:5.1f}% "
              f"{max(r['step'] for r in rows):8.1f} {cap[int(.9 * len(cap))] if cap else float('nan'):14.2f}   {tot:6.0f} s read, {gaps[job][0]} log gaps of {gaps[job][1]:.0f} s left out")
        allrows += rows

    def table(title, key, edges, labels):
        print(f"\n{title}")
        print(f"{'band':>14s} {'intervals':>9s} {'time s':>8s} {'slow':>6s} {'lost s':>8s} {'lost % of band':>14s}")
        for (lo, hi), lab in zip(edges, labels):
            v = [r for r in allrows if lo <= key(r) < hi]
            if not v:
                continue
            tot = sum(r["dt"] for r in v)
            slow = [r for r in v if r["step"] > a.slow * r["ref"] and r["nmean"] >= 4]
            lost = sum(r["lost"] for r in slow)
            print(f"{lab:>14s} {len(v):9d} {tot:8.0f} {len(slow):6d} {lost:8.1f} {100 * lost / tot:13.1f}%")

    table("B1. all runs pooled, by requests in transfer at the start of the interval", lambda r: r["tprev"],
          [(0, 4), (4, 8), (8, 12), (12, 16), (16, 24), (24, 99)], ["0 to 3", "4 to 7", "8 to 11", "12 to 15", "16 to 23", "24 and over"])
    table("B2. by decode KV pool usage at the start of the interval", lambda r: r["uprev"],
          [(0, .6), (.6, .75), (.75, .9), (.9, 2)], ["under 0.60", "0.60 to 0.75", "0.75 to 0.90", "0.90 and over"])
    table("B3. by change of the batch inside the interval (end minus start)", lambda r: r["n"] - r["nprev"],
          [(-99, -2), (-2, 0), (0, 1), (1, 3), (3, 99)], ["-3 and under", "-2 to -1", "0", "+1 to +2", "+3 and over"])
    table("B4. by mean batch of the interval", lambda r: r["nmean"],
          [(4, 8), (8, 12), (12, 15.5), (15.5, 99)], ["4 to 8", "8 to 12", "12 to 15.5", "15.5 to 16"])
    print("\nC. intervals with the batch at the cap (mean batch within 0.5 of it): step ms, and the token rate it gives one request")
    print(f"{'job':26s} {'lanes':>5s} {'cap':>3s} {'tag':>6s} {'intervals':>9s} {'share of time':>13s} {'p25':>6s} {'p50':>6s} {'mean':>6s} {'p90':>6s} "
          f"{'over 32 ms':>10s} {'mean / p25':>10s} {'accept len':>10s} {'accept len / mean step, tok/s':>29s}")
    for job in sorted(data, key=lambda j: (meta[j]["cap"], meta[j]["lanes"], meta[j].get("tag", ""), j)):
        m, rows = meta[job], data[job]
        cap = [r for r in rows if r["nmean"] >= m["cap"] - 0.5]
        if len(cap) < 30:
            continue
        v = sorted(r["step"] for r in cap)
        q = lambda x: v[min(len(v) - 1, int(x * len(v)))]
        mean = sum(r["dt"] for r in cap) / (FWD * len(cap)) * 1000
        acc = st.mean(r["acc"] for r in cap)
        print(f"{job:26s} {m['lanes']:5d} {m['cap']:3d} {m.get('tag', ''):>6s} {len(cap):9d} {100 * sum(r['dt'] for r in cap) / sum(r['dt'] for r in rows):12.0f}% "
              f"{q(.25):6.2f} {q(.5):6.2f} {mean:6.2f} {q(.9):6.2f} {100 * sum(1 for x in v if x > 32) / len(v):9.1f}% {mean / q(.25):10.3f} "
              f"{acc:10.2f} {1000 * acc / mean:29.1f}")
    if a.top:
        print(f"\nD. the {a.top} slowest intervals")
        for r in sorted((r for r in allrows if r["nmean"] >= 4), key=lambda r: -r["lost"])[:a.top]:
            when = datetime.datetime.fromtimestamp(r["t"], datetime.timezone.utc).strftime("%H:%M:%S")
            print(f"  {r['job']} ends {when} UTC: {r['dt']:.2f} s for 40 forwards (reference {FWD * r['ref'] / 1000:.2f}), batch {r['nprev']} -> {r['n']}, "
                  f"in transfer {r['tprev']} -> {r['transfer']}, pool {r['uprev']:.2f} -> {r['usage']:.2f}")


if __name__ == "__main__":
    main()
