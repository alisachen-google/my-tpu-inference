#!/usr/bin/env python3
"""Where a request spends its time before the first token, from two files a P/D job already writes.

  the bench client's per-request records    .../bench/conc_<N>/aiperf_artifacts/profile_export.jsonl
  the prefill's per-batch trace, one file   .../sglang-server/pftrace/prefill-batches-<pid>.tsv
  per pipeline stage (written when MUSE_PREFILL_BATCH_TRACE is set)

  python3 stagejoin.py <label> <profile_export.jsonl> <trace file> [<trace file> ...]

Both sit under gs://cloud-devkit/jobs/<job>/outputs/ (see ../README.md). They are too large for this repo.

How to read a trace line (checked in the code that writes it, prefill branch at c4bc2118e1):

  wall ms <tab> iteration <tab> end:-1:prefix for every request of the batch

- The line is written when a stage has PROCESSED THE RESULT of a batch (process_batch_result_disagg_prefill
  calls report_prefill_stats, which writes it), not when the batch is launched. The iteration number is the
  batch's launch counter. The server log's "Prefill batch" line is written at the same moment.
- end and prefix are the request's state at that moment, not the chunk this batch computed. A request with
  chunks still in flight shows its newest launched chunk, up to 8 chunks ahead (the pipeline holds 8 batches).
  The line of a request's last batch shows end == prefix == prompt length.
- So a request is listed on one line per batch it took, and the line with end == prefix is the moment its
  prefill is complete on that stage. The trace has no launch times and no per-batch token counts: take tokens
  from the client's usage (prompt minus cache read) or from "#new-token" in the server log.

Version 2.2 of the plan read the repeated entries as empty "filler" iterations and the end == prefix line as
a pass that computes nothing. Both readings were wrong; this script replaces the one behind them.

The stage whose file logs an iteration first is stage 0. On stage 0 a busy pipeline processes the result of
batch i - 8 just before it launches batch i, so "8 intervals" below is the time a batch takes from its launch
to its line, and the launch of a request's first batch is estimated as the line of the batch 8 before it.
That estimate is a lower bound of the wait when the pipeline is not full.

A request is matched by its prompt length inside the window from its send to its first token.
The clocks of the bench pod and the server pod are compared directly; the smallest waits are near zero.
"""
import bisect, collections, json, statistics as st, sys


def load_trace(path):
    out = {}
    for line in open(path):
        r = line.rstrip("\n").split("\t")
        if len(r) >= 3 and r[2]:
            out[int(r[1])] = (float(r[0]) / 1e3, [(int(e.split(":")[0]), int(e.split(":")[2])) for e in r[2].split()])
    return out


def main():
    label, profile, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
    traces = [load_trace(p) for p in paths]
    its = sorted(set.intersection(*[set(t) for t in traces]))
    mid = its[len(its) // 3: 2 * len(its) // 3]
    traces.sort(key=lambda t: st.median(t[i][0] for i in mid))
    first, last = traces[0], traces[-1]
    T = [first[i][0] for i in its]

    by_end = collections.defaultdict(list)       # end -> [(line index, prefix)], every line that lists it
    for k, i in enumerate(its):
        for end, prefix in first[i][1]:
            by_end[end].append((k, prefix))

    def launch_estimate(k):
        """Time stage 0 processed the batch 8 lines earlier, if those 8 lines have no gap over 1.5 s."""
        if k < 8 or any(T[j + 1] - T[j] > 1.5 for j in range(k - 8, k)):
            return None
        return T[k - 8]

    recs = [json.loads(l) for l in open(profile) if l.strip()]
    M = lambda r, key: r["metrics"].get(key, {}).get("value")
    prof = [r for r in recs if r["metadata"]["benchmark_phase"] == "profiling" and M(r, "time_to_first_token") is not None]
    rows = []
    for r in prof:
        send = r["metadata"]["request_start_ns"] / 1e9
        ttft = M(r, "time_to_first_token") / 1e3
        L = M(r, "input_sequence_length")
        k_lo, k_hi = bisect.bisect_left(T, send), bisect.bisect_right(T, send + ttft + 0.5)
        mine = [(k, p) for k, p in by_end.get(L, ()) if k_lo <= k < k_hi]
        done = [k for k, p in mine if p == L]
        if not done:
            continue
        k_last = done[0]
        lines = {k_last}
        chain = [(k, p) for k, p in mine if p < L and k < k_last]
        lines.update(k for k, p in chain)
        if chain:                                 # earlier chunks: follow the prefix back, one line per state
            k_cur, p_cur = min(chain)
            while True:
                before = [(k, p) for k, p in by_end.get(p_cur, ()) if k_lo <= k < k_cur and p < p_cur]
                if not before:
                    break
                k_cur, p_cur = max(before)
                lines.add(k_cur)
        k_first = min(lines)
        est = launch_estimate(k_first)
        rows.append(dict(send=send, first=T[k_first], done=T[k_last], batches=len(lines), ttft=ttft,
                         new=L - (M(r, "usage_prompt_cache_read_tokens") or 0),
                         wait=None if est is None else max(0.0, est - send)))
    n = len(rows)
    mean = lambda v: st.mean(v) if v else float("nan")
    one = [r for r in rows if r["batches"] == 1]
    print(f"== {label}: requests {len(prof)}, matched {n} ({100*n/len(prof):.1f}%), pipeline stages {len(traces)}")
    print(f"batches per request {mean([r['batches'] for r in rows]):.2f}; requests done in one batch {100*len(one)/n:.0f}%; "
          f"prompt tokens not read from cache (client usage) {mean([r['new'] for r in rows]):.0f} per request, {mean([r['new'] for r in one]):.0f} for one-batch requests")
    to_first = [r["first"] - r["send"] for r in rows]
    print("seconds per request, mean:")
    print(f"  send -> first batch done on stage 0        {mean(to_first):6.2f}   (median {st.median(to_first):.2f})")
    print(f"  first batch done -> last batch done        {mean([r['done'] - r['first'] for r in rows]):6.2f}")
    print(f"  last batch done -> first token (client)    {mean([r['ttft'] - (r['done'] - r['send']) for r in rows]):6.2f}")
    print(f"  time to first token                        {mean([r['ttft'] for r in rows]):6.2f}")
    busy = [r for r in rows if r["wait"] is not None]
    print(f"estimate, {100*len(busy)/n:.0f}% of the requests (first batch behind 8 batches without a gap): "
          f"send -> launch of the first batch {mean([r['wait'] for r in busy]):.2f} s (median {st.median([r['wait'] for r in busy]):.2f}), "
          f"launch -> its line {mean([r['first'] - r['send'] - r['wait'] for r in busy]):.2f} s")
    early = sum(1 for r in rows if r["ttft"] < r["done"] - r["send"])
    few = sum(1 for r in rows if r["batches"] < -(-r["new"] // 4096))          # a batch holds at most 4,096 tokens
    print(f"checks: requests with fewer batches than their uncached tokens need {few}; first token before the prefill is complete {early}; "
          f"smallest send -> first batch done {min(to_first):.2f} s")

    w0, w1 = min(r["send"] for r in rows), max(r["send"] for r in rows)
    ks = [k for k, t in enumerate(T) if w0 <= t <= w1]
    gaps = [T[k + 1] - T[k] for k in ks[:-1]]
    idle = sum(g for g in gaps if g > 1.5)
    short = [g for g in gaps if g <= 1.5]
    trip = [T[k] - T[k - 8] for k in ks if k >= 8 and all(T[j + 1] - T[j] <= 1.5 for j in range(k - 8, k))]
    print(f"stage 0 over the timed window ({w1 - w0:.0f} s): {len(ks)} batches ({len(ks)/(w1 - w0):.2f}/s, {len(ks)/n:.2f} per request); "
          f"gaps over 1.5 s between batches {100*idle/(w1 - w0):.0f}% of the time")
    print(f"   interval between batches (gaps excluded): mean {1e3*mean(short):.0f} ms, median {1e3*st.median(short):.0f} ms; "
          f"8 intervals: mean {mean(trip):.2f} s, median {st.median(trip):.2f} s")
    if len(traces) > 1:
        cross = sorted(last[i][0] - first[i][0] for i in its)
        print(f"   the same batch on stage 0 and on the last stage: mean {mean(cross):.2f} s apart, median {cross[len(cross) // 2]:.2f} s")


if __name__ == "__main__":
    main()
