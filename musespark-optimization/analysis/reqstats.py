#!/usr/bin/env python3
"""What the bench client saw, per run, from its per-request records (profile_export.jsonl).

  python3 reqstats.py <label> <lanes> <profile_export.jsonl>

The file is under gs://cloud-devkit/jobs/<job>/outputs/<job>-bench-0/<pod>/bench/conc_<N>/aiperf_artifacts/.
Only records of the timed phase with a first token are used.

A "tree" is one root conversation with its subagents; one lane replays one tree at a time.
"Busy tree time" is the time a tree has at least one request in flight; requests of one tree overlap.
The start of a stream: chunks that arrive within 2 ms of the previous one are counted as one burst.
"""
import collections, json, statistics as st, sys


def main():
    label, lanes, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    recs = [json.loads(l) for l in open(path) if l.strip()]

    def M(r, k):
        return r["metrics"].get(k, {}).get("value")

    prof = [r for r in recs if r["metadata"]["benchmark_phase"] == "profiling" and M(r, "time_to_first_token") is not None]
    n = len(prof)
    t0 = min(r["metadata"]["request_start_ns"] for r in prof) / 1e9
    t1 = max(r["metadata"]["request_end_ns"] for r in prof) / 1e9
    span = t1 - t0
    lat = [M(r, "request_latency") / 1e3 for r in prof]
    ttft = [M(r, "time_to_first_token") / 1e3 for r in prof]
    inp = [M(r, "input_sequence_length") or 0 for r in prof]
    out = [M(r, "output_sequence_length") or 0 for r in prof]
    read = [M(r, "usage_prompt_cache_read_tokens") or 0 for r in prof]
    print(f"== {label}: {n} requests over {span:.0f} s ({n/span:.3f}/s); latency {st.mean(lat):.2f} s, time to first token {st.mean(ttft):.2f} s, first token -> end {st.mean(a - b for a, b in zip(lat, ttft)):.2f} s")
    print(f"tokens per request: input {st.mean(inp):.0f}, output {st.mean(out):.0f}, input minus the usage's cache read {st.mean(a - b for a, b in zip(inp, read)):.0f}")
    by_kind = collections.defaultdict(list)
    for r, i in zip(prof, inp):
        by_kind[r["metadata"]["source_kind"]].append(i)
    print("by kind: " + "; ".join(f"{k} {100*len(v)/n:.0f}% of requests, input {st.mean(v)/1e3:.0f}K" for k, v in sorted(by_kind.items())))

    tree = collections.defaultdict(list)
    for r in prof:
        m = r["metadata"]
        tree[m.get("root_correlation_id") or m["x_correlation_id"]].append((m["request_start_ns"] / 1e9, m["request_end_ns"] / 1e9))
    busy = 0.0
    for spans in tree.values():
        events = sorted([(a, 1) for a, b in spans] + [(b, -1) for a, b in spans])
        depth, since = 0, None
        for t, d in events:
            if depth > 0:
                busy += t - since
            depth += d
            since = t
    total = sum(lat)
    print(f"trees {len(tree)} ({n/len(tree):.0f} requests each); busy tree time / sum of latencies {busy/total:.3f}")
    print(f"per request: latency {total/n:.2f} s, busy tree time {busy/n:.2f} s, lane time {lanes*span/n:.2f} s, idle lane time {(lanes*span - busy)/n:.2f} s")

    second = [M(r, "time_to_second_token") for r in prof]
    second = [x for x in second if x is not None]
    lead, body_gap = [], []
    for r in prof:
        gaps = M(r, "inter_chunk_latency")
        if not gaps or len(gaps) < 12:
            continue
        k = 0
        while k < len(gaps) and gaps[k] < 2.0:
            k += 1
        lead.append(k)
        body = sorted(gaps[len(gaps) // 4:])
        body_gap.append(body[len(body) // 2])
    gap = st.median(body_gap)
    print(f"start of the stream: second token within 2 ms of the first in {100*sum(1 for x in second if x < 2.0)/len(second):.1f}% of responses")
    print(f"   responses with 12 or more chunks ({len(lead)}): chunks in the leading burst mean {st.mean(lead):.1f}, median {st.median(lead):.0f}, none in {100*sum(1 for x in lead if x == 0)/len(lead):.0f}%")
    print(f"   median gap between chunks in the body of a response {gap:.1f} ms -> the burst holds {st.mean(lead)*gap/1e3:.2f} s of decode output on average")


if __name__ == "__main__":
    main()
