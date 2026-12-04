#!/usr/bin/env python3
"""Where a request spends its time before the first token, from two files a P/D job already writes.

  the bench client's per-request records    .../bench/conc_<N>/aiperf_artifacts/profile_export.jsonl
  the prefill's per-batch trace, one file   .../sglang-server/pftrace/prefill-batches-<pid>.tsv
  per pipeline stage (written when MUSE_PREFILL_BATCH_TRACE is set)

  python3 stagejoin.py <label> <profile_export.jsonl> <trace file> [<trace file> ...]

Both sit under gs://cloud-devkit/jobs/<job>/outputs/ (see ../README.md). They are too large for this repo.

A trace line is "wall ms, iteration, then end:-1:prefix per request in the batch". The stage that logs an
iteration first is stage 0. An entry is one of three things, and this script only trusts the first:

  a new chunk       end > prefix, and the entry was not in the previous iteration
  a repeat          the same entry again in the next iteration
  a zero-length pass   end == prefix: every request gets exactly one, after its last chunk

A request is matched by its prompt length: its last chunk ends there, and earlier chunks are followed back
through the prefix lengths. A request with no chunk of its own is matched to its zero-length pass.
"send" is the client's request_start_ns. "appears" is the first time stage 0 lists the request.
The clocks of the bench pod and the server pod are compared directly; the smallest waits are near zero and
no first token precedes its zero-length pass, so the offset is small.
"""
import bisect, collections, json, statistics as st, sys


def load_trace(path):
    out = {}
    for line in open(path):
        r = line.rstrip("\n").split("\t")
        if len(r) >= 3 and r[2]:
            out[int(r[1])] = (float(r[0]) / 1e3, frozenset(
                (int(e.split(":")[0]), int(e.split(":")[2])) for e in r[2].split()))
    return out


def main():
    label, profile, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
    traces = [load_trace(p) for p in paths]
    its = sorted(set.intersection(*[set(t) for t in traces]))
    mid = its[len(its) // 3: 2 * len(its) // 3]
    traces.sort(key=lambda t: st.median(t[i][0] for i in mid))
    first, last = traces[0], traces[-1]
    T = [first[i][0] for i in its]

    # Stage 0, iteration by iteration: which entries are new chunks, repeats, zero-length passes.
    chunk_at = collections.defaultdict(list)      # end -> [(time, prefix)] for new chunks
    zero_at = collections.defaultdict(list)       # end -> [time] for zero-length passes
    launches, sizes, repeats, repeats_with_launch, prev = [], [], 0, 0, frozenset()
    for i in its:
        t, entries = first[i]
        fresh = entries - prev
        new_chunks = [e for e in fresh if e[0] > e[1]]
        for end, prefix in new_chunks:
            chunk_at[end].append((t, prefix))
        for end, prefix in fresh:
            if end == prefix:
                zero_at[end].append(t)
        repeated = [e for e in entries & prev if e[0] > e[1]]
        repeats += bool(repeated)
        repeats_with_launch += bool(repeated and new_chunks)
        launches.append(bool(new_chunks))
        sizes.append((sum(e[0] - e[1] for e in new_chunks), sum(e[0] - e[1] for e in repeated)))
        prev = entries

    recs = [json.loads(l) for l in open(profile) if l.strip()]
    M = lambda r, k: r["metrics"].get(k, {}).get("value")
    prof = [r for r in recs if r["metadata"]["benchmark_phase"] == "profiling" and M(r, "time_to_first_token") is not None]
    rows = []
    for r in prof:
        send = r["metadata"]["request_start_ns"] / 1e9
        ttft = M(r, "time_to_first_token") / 1e3
        L = M(r, "input_sequence_length")
        lo, hi = send, send + ttft + 0.5
        chunks = [c for c in chunk_at.get(L, ()) if lo <= c[0] <= hi]
        zeros = [t for t in zero_at.get(L, ()) if lo <= t <= hi]
        if chunks:
            t_last, prefix = max(chunks)
            t_first, n = t_last, 1
            while True:
                before = [c for c in chunk_at.get(prefix, ()) if lo <= c[0] < t_first]
                if not before:
                    break
                t_first, prefix = max(before)
                n += 1
            after = [t for t in zeros if t >= t_last]
            rows.append(dict(send=send, appears=t_first, last=t_last, chunks=n, new=L - prefix,
                             zero=min(after) if after else None, ttft=ttft, L=L,
                             read=M(r, "usage_prompt_cache_read_tokens") or 0))
        elif zeros:
            rows.append(dict(send=send, appears=min(zeros), last=min(zeros), chunks=0, new=0, zero=min(zeros),
                             ttft=ttft, L=L, read=M(r, "usage_prompt_cache_read_tokens") or 0))
    n = len(rows)
    real = [r for r in rows if r["chunks"]]
    empty = [r for r in rows if not r["chunks"]]
    mean = lambda v: st.mean(v) if v else float("nan")
    print(f"== {label}: requests {len(prof)}, matched {n} ({100*n/len(prof):.1f}%), pipeline stages {len(traces)}")
    print(f"requests with chunks of their own {len(real)} ({100*len(real)/n:.0f}%), with a zero-length pass only {len(empty)} ({100*len(empty)/n:.0f}%)")
    print(f"new tokens per request by the trace {mean([r['new'] for r in rows]):.0f} (requests with chunks: {mean([r['new'] for r in real]):.0f} in {mean([r['chunks'] for r in real]):.2f} chunks)")
    print(f"prompt minus the usage's cache read {mean([r['L'] - r['read'] for r in rows]):.0f} (requests with chunks {mean([r['L'] - r['read'] for r in real]):.0f}, zero-length pass only {mean([r['L'] - r['read'] for r in empty]):.0f})")
    wait = [r["appears"] - r["send"] for r in rows]
    print("seconds per request, mean:")
    print(f"  send -> appears on stage 0              {mean(wait):6.2f}   (median {st.median(wait):.2f}; with chunks {mean([r['appears'] - r['send'] for r in real]):.2f}; zero-length pass only {mean([r['appears'] - r['send'] for r in empty]):.2f})")
    print(f"  appears -> first token                  {mean([r['ttft'] - (r['appears'] - r['send']) for r in rows]):6.2f}")
    print(f"     with chunks: first chunk -> last chunk {mean([r['last'] - r['appears'] for r in real]):.2f}, last chunk -> zero-length pass {mean([r['zero'] - r['last'] for r in real if r['zero']]):.2f}")
    print(f"     zero-length pass -> first token      {mean([r['ttft'] - (r['zero'] - r['send']) for r in rows if r['zero']]):6.2f}")
    print(f"  time to first token                     {mean([r['ttft'] for r in rows]):6.2f}")
    early = sum(1 for r in rows if r["zero"] and r["ttft"] < r["zero"] - r["send"])
    print(f"checks: first token before the zero-length pass {early} requests; smallest send -> appears {min(wait):.2f} s, 1st percentile {sorted(wait)[n // 100]:.2f} s")

    # What stage 0 was doing while a request waited to appear. An interval belongs to the iteration that starts it.
    step = [b - a for a, b in zip(T, T[1:])] + [0.0]
    acc = {"launching": [0.0], "nothing new": [0.0], "not iterating": [0.0]}
    kind = []
    for k, d in enumerate(step):
        c = "not iterating" if d > 1.5 else ("launching" if launches[k] else "nothing new")
        kind.append(c)
        for name, a in acc.items():
            a.append(a[-1] + (d if name == c else 0.0))
    def during(t_a, t_b):
        a, b = bisect.bisect_left(T, t_a), bisect.bisect_left(T, t_b)
        return {name: v[b] - v[a] for name, v in acc.items()}, b - a
    parts = [during(r["send"], r["appears"]) for r in rows]
    its_between = sorted(p[1] for p in parts)
    print("while a request waits to appear, stage 0 is: " + ", ".join(
        f"{name} {mean([p[0][name] for p in parts]):.2f} s" for name in acc)
          + f"   (stage-0 iterations in between: mean {mean(its_between):.1f}, median {its_between[n // 2]}, 5th percentile {its_between[n // 20]})")
    moving = []
    for r, p in zip(rows, parts):
        k = bisect.bisect_left(T, r["send"])
        if 0 < k < len(T) and r["send"] - T[k - 1] < 0.35 and T[k] - r["send"] < 0.35:
            moving.append(p[1])
    moving.sort()
    print(f"requests sent while stage 0 was iterating (an iteration within 0.35 s before and after): {len(moving)}; "
          f"iterations until they appear: 5th percentile {moving[len(moving) // 20]}, 25th {moving[len(moving) // 4]}, "
          f"median {moving[len(moving) // 2]}; fewer than 8 in {100*sum(1 for x in moving if x < 8)/len(moving):.0f}%")
    w0, w1 = min(r["send"] for r in rows), max(r["send"] for r in rows)
    wall = collections.Counter()
    for margin in (1.0, 2.5):
        late = [r for r in rows if r["appears"] > r["send"] + margin]
        starts = sorted(r["send"] + margin for r in late)
        ends = sorted(r["appears"] for r in late)
        for k, t in enumerate(T):
            if w0 <= t <= w1 and bisect.bisect_right(starts, t) > bisect.bisect_right(ends, t):
                wall[(kind[k], margin)] += step[k]
    for k, t in enumerate(T):
        if w0 <= t <= w1:
            wall[kind[k]] += step[k]
    W = sum(wall[name] for name in acc)
    print(f"stage 0 over the timed window ({W:.0f} s): " + ", ".join(f"{name} {100*wall[name]/W:.0f}%" for name in acc))
    for margin in (1.0, 2.5):
        print(f"   of the window, with a request sent over {margin} s ago that has not appeared: " + ", ".join(
            f"{name} {100*wall[(name, margin)]/W:.0f}%" for name in ("nothing new", "not iterating")))
    print(f"iterations that repeat a chunk {repeats}; of those, iterations that also launch a new chunk {repeats_with_launch}")
    def pace(pick):
        out = []
        for name, lo, hi in (("up to 256 tokens", 1, 256), ("257 to 1024", 257, 1024), ("over 1024", 1025, 1 << 30)):
            v = [step[k] for k in range(len(T)) if 0 < step[k] < 1.5 and lo <= pick(k) <= hi]
            out.append(f"{name} {1e3*st.median(v):.0f} ms ({len(v)})" if v else f"{name} none")
        return ", ".join(out)
    print("median time to the next iteration, by the tokens listed:")
    print("   iterations that launch new chunks: " + pace(lambda k: sizes[k][0]))
    print("   iterations that only repeat a chunk: " + pace(lambda k: sizes[k][1] if not sizes[k][0] else 0))
    if len(traces) > 1:
        cross = sorted(last[i][0] - first[i][0] for i in its)
        gaps = [d for d in step if 0 < d < 1.5]
        print(f"one iteration, stage 0 -> last stage: mean {mean(cross):.2f} s, median {cross[len(cross) // 2]:.2f} s; stage-0 iteration interval (under 1.5 s): mean {1e3*mean(gaps):.0f} ms, median {1e3*st.median(gaps):.0f} ms")


if __name__ == "__main__":
    main()
