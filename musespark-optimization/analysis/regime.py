#!/usr/bin/env python3
"""One table over the saved P/D runs: client cycle, prefill state, decode state, and TTFT rebuilt from queue lengths.

  python3 regime.py [logs directory] [--json out.json]
      (default logs directory: benchmarks/2026-12-01-musespark-pd-perf-analysis/logs of this repo)

Inputs: <job>.p.txt.gz / <job>.d.txt.gz (server-log samples kept by the collector) and the headline numbers of each
run from the journal (hard-coded below). Everything derived here is an estimate from sampled logs:
- prefill lines cover only part of the hour; `cov` is the sum of logged launch intervals over 3600 s, and hourly
  totals are divided by it;
- queue lengths are averaged over logged batches, weighted by the launch interval before the batch;
- decode lines are per logged step; time averages weight each line by the step time 8.5 + 1.18 n ms.

The decode knows a request from its arrival to its last token, so the requests present on the decode (in transfer,
waiting for pages, waiting for a slot, running) divided by requests per second is the response time as the lane
sees it, split into: landing (arrival until the KV is on the decode), decode queue, decode.
"""
import collections
import datetime
import gzip
import json
import os
import re
import statistics as st
import sys

PF = re.compile(
    r"\[(\d+-\d+-\d+ \d+:\d+:\d+) PP0\] Prefill batch(?: \[\d+\])?, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), "
    r"#hbm-hit-token: (\d+), #host-hit-token: (\d+),.*?#queue-req: (\d+), #pending-token: (\d+),(?: #replay-token: \d+,)?"
    r" #bootstrap-req: (\d+), #inflight-req: (\d+),.*?input throughput \(token/s\): ([0-9.]+)"
)
DG = re.compile(r"\[(\d+-\d+-\d+ \d+:\d+:\d+) PP0\] Recompute diag: rid=(\w+) isl=(\d+) waited=([0-9.]+)s .*?prefix=(\d+) uncached=(\d+) running=\d+ queue=(\d+)")
DC = re.compile(
    r"\[(\d+-\d+-\d+ \d+:\d+:\d+) \w+\] Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([0-9.]+),"
    r".*?pre-allocated usage: ([0-9.]+), #prealloc-req: (\d+), #transfer-req: (\d+),.*?gen throughput \(token/s\): ([0-9.]+), #queue-req: (\d+)"
)
TS = lambda s: datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()

# job, label, concurrency, cap, tok/s per chip, p90 interactivity, mean TTFT (s), requests in the hour (0 = not in the journal), tokens per request (K) used when requests is 0
RUNS = [
    ("j-54fbc7c0-2b0c-4c92-905d", "c32 60GB", 32, 16, 23635, 158.1, 6.04, 4097, 0),
    ("j-678ab24b-0c38-4654-a820", "c32 76GB", 32, 16, 23549, 160.8, 6.1, 0, 166.1),
    ("j-50a7f18f-c144-4bde-86be", "c40 60GB", 40, 16, 25435, 126.0, 7.15, 4731, 0),
    ("j-ac1ad226-ea02-41ad-808a", "c40 76GB", 40, 16, 25401, 127.4, 7.2, 0, 154.8),
    ("j-4c05d489-6ae1-4509-8618", "c48 60GB", 48, 16, 24864, 114.7, 14.9, 4838, 0),
    ("j-c649ee1a-8f33-4fcc-b91a", "c48 60GB", 48, 16, 24645, 113.0, 15.1, 4778, 0),
    ("j-69503ee3-6cb6-4268-b1c1", "c48 60GB", 48, 16, 23945, 119.0, 16.7, 4603, 0),
    ("j-39b8b5fc-9b80-4346-875c", "c48 76GB BEST", 48, 16, 27219, 115.2, 10.4, 0, 148.8),
    ("j-ab30f38f-a8e9-4724-a40e", "c48 76GB cap12", 48, 12, 26276, 131.0, float("nan"), 0, 148.8),
    ("j-285b8d6e-d404-47d8-8b7d", "c56 76GB", 56, 16, 24123, 103.7, 23.1, 0, 143.0),
    ("j-c0c11280-f7ff-46e6-97bc", "c64 80GB", 64, 16, 19839, 105.6, 43.2, 4196, 0),
    ("j-041e1c17-468c-4726-91db", "c64 60GB", 64, 16, 14366, 146.9, 70.6, 2997, 0),
    ("j-dfacb535-0e51-4248-bbc6", "c48 60GB 8192", 48, 16, 22406, 151.3, 21.0, 4311, 0),
]
STEP = lambda n: 8.5 + 1.18 * n  # ms, megakernel v2 decode, 4-token verify (journal entry 24)
HERE = os.path.dirname(os.path.abspath(__file__))
ARGS = [a for a in sys.argv[1:]]
JSON_OUT = None
if "--json" in ARGS:
    i = ARGS.index("--json")
    JSON_OUT = ARGS[i + 1]
    del ARGS[i:i + 2]
LOGS = ARGS[0] if ARGS else os.path.join(HERE, "..", "..", "benchmarks", "2026-12-01-musespark-pd-perf-analysis", "logs")


def prefill(job):
    rows, diag = [], {}
    with gzip.open(os.path.join(LOGS, f"{job}.p.txt.gz"), "rt", errors="replace") as f:
        for line in f:
            m = PF.search(line)
            if m:
                new, thr = int(m.group(3)), float(m.group(11))
                rows.append((TS(m.group(1)), int(m.group(2)), new, int(m.group(4)), int(m.group(7)), int(m.group(9)), int(m.group(10)),
                             new / thr if thr > 0 and new > 0 else None))
                continue
            m = DG.search(line)
            if m:
                diag.setdefault(m.group(2), (TS(m.group(1)), int(m.group(3)), float(m.group(4)), int(m.group(5)), int(m.group(6))))
    t1 = rows[-1][0]
    w = [r for r in rows if t1 - 3600 < r[0] <= t1 and r[7] is not None]
    gaps = [r[7] for r in w]
    cov = sum(gaps) / 3600
    busy = [g for g in gaps if g <= 1.5]
    wavg = lambda i: sum(r[i] * r[7] for r in w) / sum(gaps)
    d = [v for v in diag.values() if t1 - 3600 < v[0] <= t1]
    cold = [v for v in d if v[3] == 0 and v[1] > 8192]
    return dict(cov=cov, idle=1 - sum(busy) / sum(gaps), tick=1e3 * st.mean(busy), tick_med=1e3 * st.median(busy),
                new_h=sum(r[2] for r in w) / cov, batches_h=len(w) / cov, per_batch=st.mean(r[2] for r in w),
                share=sum(r[2] for r in w) / (sum(r[2] for r in w) + sum(r[3] for r in w)),
                queue=wavg(4), boot=wavg(5), inflight=wavg(6), busy_rate=sum(r[2] for r in w) / sum(busy),
                cold_h=len(cold) / cov, cold_tok_h=sum(v[4] for v in cold) / cov, cold_wait=st.mean([v[2] for v in cold]) if cold else float("nan"),
                diag_h=len(d) / cov, diag_tok_h=sum(v[4] for v in d) / cov)


def decode(job, cap):
    rows = []
    with gzip.open(os.path.join(LOGS, f"{job}.d.txt.gz"), "rt", errors="replace") as f:
        for line in f:
            m = DC.search(line)
            if m:
                rows.append((TS(m.group(1)), int(m.group(2)), float(m.group(4)), int(m.group(6)), int(m.group(7)), float(m.group(8)), int(m.group(9))))
    t1 = rows[-1][0]
    w = [r for r in rows if t1 - 3600 < r[0] <= t1]
    wt = [STEP(r[1]) for r in w]
    tavg = lambda i: sum(r[i] * x for r, x in zip(w, wt)) / sum(wt)
    return dict(n=len(w), run=tavg(1), at_cap=sum(x for r, x in zip(w, wt) if r[1] >= cap) / sum(wt), low=sum(x for r, x in zip(w, wt) if r[1] <= 4) / sum(wt),
                out=tavg(5), dq=tavg(6), dq_pos=sum(x for r, x in zip(w, wt) if r[6] > 0) / sum(wt), transfer=tavg(4), prealloc=tavg(3),
                usage=tavg(2), usage_p90=sorted(r[2] for r in w)[int(.9 * (len(w) - 1))],
                cap_out=st.median([r[5] for r in w if r[1] >= cap] or [float("nan")]))


def main():
    out = []
    for job, label, c, cap, tput, p90, ttft, reqs, tpr in RUNS:
        try:
            p, d = prefill(job), decode(job, cap)
        except FileNotFoundError as e:
            print("missing", e, file=sys.stderr)
            continue
        x = reqs / 3600 if reqs else tput * 8 / (tpr * 1e3)
        cycle = c / x
        dres = d["run"] / x                     # decode residence per request (Little)
        pipe = (max(p["batches_h"] / (x * 3600) - 1, 0) + 8) * p["tick"] / 1e3   # launch of the last chunk plus 8 stages
        ttft_est = (p["boot"] + p["queue"] + p["inflight"]) / x + pipe + (d["dq"] + d["prealloc"]) / x
        out.append((label, job, c, cap, tput, p90, ttft, x, cycle, p, d, dres, pipe, ttft_est))
    print("== client cycle (Little's law): cycle = concurrency / requests per s; think = cycle - TTFT - decode residence")
    print(f"{'run':16s} {'tok/s/chip':>10s} {'p90':>6s} {'req/s':>6s} {'cycle':>6s} {'TTFT':>6s} {'decode':>6s} {'think':>6s}")
    for label, job, c, cap, tput, p90, ttft, x, cycle, p, d, dres, pipe, est in out:
        print(f"{label:16s} {tput:10d} {p90:6.1f} {x:6.3f} {cycle:6.1f} {ttft:6.1f} {dres:6.1f} {cycle - ttft - dres:6.1f}")
    print("\n== prefill pod (rank 0 lines; cov = share of the hour the kept lines cover)")
    print(f"{'run':16s} {'cov':>5s} {'idle':>5s} {'tick':>5s} {'med':>5s} {'tok/batch':>9s} {'Mtok/h':>7s} {'tok/req':>7s} {'share':>6s} {'busyK/s':>7s} {'queue':>6s} {'boot':>5s} {'infl':>5s} {'cold/h':>6s} {'coldM/h':>7s} {'wait':>5s}")
    for label, job, c, cap, tput, p90, ttft, x, cycle, p, d, dres, pipe, est in out:
        print(f"{label:16s} {p['cov']:5.2f} {100*p['idle']:4.0f}% {p['tick']:5.0f} {p['tick_med']:5.0f} {p['per_batch']:9.0f} {p['new_h']/1e6:7.1f} {p['new_h']/(x*3600):7.0f} {100*p['share']:5.2f}% {p['busy_rate']/1e3:7.1f} {p['queue']:6.2f} {p['boot']:5.2f} {p['inflight']:5.2f} {p['cold_h']:6.0f} {p['cold_tok_h']/1e6:7.1f} {p['cold_wait']:5.1f}")
    print("\n== decode pod (time-weighted over logged steps)")
    print(f"{'run':16s} {'lines':>5s} {'running':>7s} {'at cap':>6s} {'<=4':>5s} {'out tok/s':>9s} {'at-cap out':>10s} {'queue':>6s} {'q>0':>5s} {'transfer':>8s} {'prealloc':>8s} {'pool':>5s} {'p90':>5s}")
    for label, job, c, cap, tput, p90, ttft, x, cycle, p, d, dres, pipe, est in out:
        print(f"{label:16s} {d['n']:5d} {d['run']:7.2f} {100*d['at_cap']:5.0f}% {100*d['low']:4.0f}% {d['out']:9.0f} {d['cap_out']:10.0f} {d['dq']:6.2f} {100*d['dq_pos']:4.0f}% {d['transfer']:8.1f} {d['prealloc']:8.1f} {d['usage']:5.2f} {d['usage_p90']:5.2f}")
    print("\n== TTFT rebuilt from queue lengths (seconds per request = mean queue length / requests per s)")
    print(f"{'run':16s} {'bootstrap':>9s} {'pf queue':>8s} {'pipeline':>8s} {'hand-over':>9s} {'dec queue':>9s} {'sum':>6s} {'measured':>8s} {'ratio':>6s}")
    for label, job, c, cap, tput, p90, ttft, x, cycle, p, d, dres, pipe, est in out:
        print(f"{label:16s} {p['boot']/x:9.2f} {p['queue']/x:8.2f} {pipe:8.2f} {p['inflight']/x:9.2f} {(d['dq']+d['prealloc'])/x:9.2f} {est:6.1f} {ttft:8.1f} {est/ttft:6.2f}")

    print("\n== response time as the lane sees it, from the decode log (requests present / requests per s)")
    print("   landing = arrival until the KV is on the decode (in transfer + waiting for pages); think = cycle - response")
    print("   release-landing = prefill-side time to the release (bootstrap + queue + pipeline + hand-over) minus landing")
    print(f"{'run':16s} {'landing':>7s} {'dec queue':>9s} {'decode':>6s} {'response':>8s} {'cycle':>6s} {'think':>6s} | {'TTFT-landing':>12s} {'release-landing':>15s} {'in ticks':>8s}")
    rows = []
    for label, job, c, cap, tput, p90, ttft, x, cycle, p, d, dres, pipe, est in out:
        land = (d["transfer"] + d["prealloc"]) / x
        dq = d["dq"] / x
        resp = land + dq + dres
        release = (p["boot"] + p["queue"] + p["inflight"]) / x + pipe
        print(f"{label:16s} {land:7.2f} {dq:9.2f} {dres:6.2f} {resp:8.2f} {cycle:6.1f} {cycle - resp:6.1f} | {ttft - land:12.2f} {release - land:15.2f} {1e3 * (release - land) / p['tick']:8.1f}")
        rows.append(dict(label=label, job=job, lanes=c, cap=cap, tok_s_chip=tput, p90=p90, ttft=ttft, x=round(x, 4),
                         cycle=round(cycle, 3), landing=round(land, 3), dec_queue=round(dq, 3), decode=round(dres, 3),
                         response=round(resp, 3), running=round(d["run"], 3), at_cap=round(d["at_cap"], 3),
                         out_at_cap=round(d["cap_out"], 1), out_mean=round(d["out"], 1), tick_ms=round(p["tick"], 1), pf_idle=round(p["idle"], 3),
                         pf_tok_per_req=round(p["new_h"] / (x * 3600)), pf_queue_s=round(p["queue"] / x, 3),
                         bootstrap_s=round(p["boot"] / x, 3), pipeline_s=round(pipe, 3), handover_s=round(p["inflight"] / x, 3)))
    if JSON_OUT:
        with open(JSON_OUT, "w") as f:
            json.dump(rows, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
