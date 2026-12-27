"""PP8 depth 1: does stage 0 run out of work before the oldest batch returns?

Run with the same arguments as stagewait.py. Requires PPFORM diagnostics.
Gaps measure absence of forward work on the stage-0 track. The overlap with
the tail of a previous batch is not a causal estimate of recoverable time.
"""
import collections
import contextlib
import gzip
import io
from pathlib import Path
import re
import runpy
import statistics as st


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


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        trace = runpy.run_path(str(Path(__file__).with_name("stagewait.py")))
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
