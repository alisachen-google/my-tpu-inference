"""PP8 depth 1: does stage 0 run out of work before the oldest batch returns?

Run with the same arguments as stagewait.py. Append --device-only for runs
without PPFORM. In that case in-flight counts are from device events alone.
Gaps measure absence of forward work on the stage-0 track. The overlap with
the tail of a previous batch is not a causal estimate of recoverable time.
"""
import bisect
import collections
import contextlib
import gzip
import io
from pathlib import Path
import re
import runpy
import statistics as st
import sys


def read_host(trace):
    launches = []
    with gzip.open(trace["f"], "rt", errors="ignore") as stream:
        for line in stream:
            if "PPFORM launch" not in line[:70] or " PP0 " not in line[:48]:
                continue
            second = trace["sec"](line[12:20])
            if trace["A"] - 1 <= second <= trace["B"] + 1:
                launches.append(dict(re.findall(r"(\w+)=(\S+)", line)))
    if {int(x["mb"]) for x in launches} != set(range(9)):
        raise ValueError("Expected PPFORM and 9 cyclic positions for PP8 depth 1")
    return launches


def device_gaps(trace):
    """Count launches preceding the next last-stage completion in positive gaps."""
    first, last = trace["ORDER"][0], trace["ORDER"][-1]
    start = sorted(trace["al"][first][k][0] for k in trace["R"])
    end = sorted(trace["al"][last][k][1] for k in trace["R"])
    groups = collections.defaultdict(list)
    for k in trace["R"]:
        previous = trace["prev"][first][k]
        launch = trace["al"][first][k][0]
        if launch <= previous:
            continue
        finished = bisect.bisect_right(end, previous)
        if finished == len(end):
            continue
        depth = bisect.bisect_right(start, previous) - finished
        gap = launch - previous
        overlap = min(launch, end[finished]) - previous if depth > 0 else 0
        lag = launch - end[finished]
        groups[depth].append((gap, overlap, lag))
    print("depth | gaps | gap s | overlap s | before | within 20ms | median lag ms")
    for depth, rows in sorted(groups.items()):
        gaps, overlaps, lags = zip(*rows)
        print(depth, len(rows), round(sum(gaps), 2), round(sum(overlaps), 2),
              sum(lag < 0 for lag in lags), sum(0 <= lag <= 0.02 for lag in lags),
              round(st.median(lags) * 1000, 1), sep=" | ")


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        trace = runpy.run_path(str(Path(__file__).with_name("stagewait.py")))
    if "--device-only" in sys.argv[4:]:
        expected = sum(trace["A"] <= event[0] for _, event in trace["src"])
        if not expected or len(trace["R"]) != expected:
            raise ValueError("Device-only depth counts require a complete eight-stage match")
        device_gaps(trace)
        return
    order, aligned, prev = (trace[k] for k in ("ORDER", "al", "prev"))
    first, last = order[0], order[-1]
    keys = trace["R"]
    host = read_host(trace)
    t0 = [aligned[first][k][0] for k in keys]

    def error(i, offset):
        return abs(1000 * (t0[i] - t0[i - 1]) - float(host[i + offset]["dt_ms"]))

    # Align on the intervals between launches. Exclude samples near the edges.
    def score(offset):
        return st.median(error(i, offset) for i in range(16, min(len(keys), len(host)) - 16))

    offset = min(range(-15, 16), key=score)
    if score(offset) > 1:
        raise ValueError("Host/device launch intervals do not align within 1 ms")
    print("Host offset", offset, "median abs interval error ms", round(score(offset), 3))

    def service(i):
        k = keys[i]
        return aligned[first][k][1] - max(prev[first][k], t0[i])

    groups = collections.defaultdict(list)
    for i in range(1, len(keys)):
        j = i + offset
        if j < 1 or j >= len(host) or error(i, offset) > 5:
            continue
        h = host[j]
        if min(int(h["q"]), int(host[j - 1]["q"])) < 5:
            continue
        finished = prev[first][keys[i]]
        gap = max(0, t0[i] - finished)
        refused = "mem_prefill_budget" in h["why"] or "chunk_no_memory" in h["why"]
        label = "memory refusal" if refused else "no refusal" if h["empty"] == "0" else "other"
        groups[label].append((gap, None))
        if i < 8 or j < 8 or h["infl"] != "9" or h["empty"] != "0":
            continue
        if keys[i] - keys[i - 8] != 8:
            continue
        if any((int(host[p - 1]["mb"]) + 1) % 9 != int(host[p]["mb"])
               for p in range(j - 7, j + 1)):
            continue
        # A..H were outstanding when the scheduler formed I. A is eight
        # iterations behind I. Stage 0 finished H at 'finished'.
        end_a = aligned[last][keys[i - 8]][1]
        overlap = max(0, min(end_a, t0[i]) - finished)
        item = (gap, overlap)
        groups["8 preceding batches"].append(item)
        groups["A after H" if end_a > finished else "A by H"].append(item)
        times = [service(p) for p in range(i - 8, i)]
        slow = times[0] >= 1.5 * st.mean(times[1:])
        groups["A >= 1.5x mean B-H" if slow else "A < 1.5x mean B-H"].append(item)
        if end_a > t0[i]:
            groups["I issued before A ended"].append(item)
    print("group | n | mean gap ms | total gap s | total overlap s")
    for label, rows in groups.items():
        gaps, tails = zip(*rows)
        print(label, len(rows), round(st.mean(gaps) * 1000, 1),
              round(sum(gaps), 2), "n/a" if tails[0] is None else round(sum(tails), 2), sep=" | ")


if __name__ == "__main__":
    main()
